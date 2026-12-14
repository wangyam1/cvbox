import ast
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models' / 'package-damage.onnx'
LIMIT = 10 * 1024 * 1024
SIZES = (320, 416, 640)


@dataclass
class PreparedImage:
    rgb: Image.Image
    jpeg: bytes


def prepare(data: bytes) -> PreparedImage:
    if len(data) > LIMIT:
        raise ValueError('图片不能超过 10 MB。')
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in ('JPEG', 'PNG', 'WEBP', 'BMP'):
                raise ValueError('请上传 JPG、PNG、WebP 或 BMP 图片。')
            if min(source.size) < 24 or source.width * source.height > 40_000_000:
                raise ValueError('图片最短边需大于等于 24 像素，总像素不得超过 4000 万。')
            rgb = ImageOps.exif_transpose(source).convert('RGB')
            rgb.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as error:
        raise ValueError('无法读取图片，请检查文件是否完整。') from error
    output = BytesIO()
    rgb.save(output, 'JPEG', quality=92)
    # 后端和浏览器使用相同的 JPEG，便于复现可视化结果。
    with Image.open(BytesIO(output.getvalue())) as stored:
        return PreparedImage(stored.convert('RGB'), output.getvalue())


@lru_cache(maxsize=1)
def load_model():
    if not MODEL.is_file():
        raise RuntimeError('模型文件缺失，请按 README 恢复模型。')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    inference = ort.InferenceSession(str(MODEL), sess_options=options, providers=['CPUExecutionProvider'])
    metadata = ast.literal_eval(inference.get_modelmeta().custom_metadata_map['names'])
    if not isinstance(metadata, dict):
        raise RuntimeError('模型类别格式不正确。')
    names = {int(key): str(value).strip().lower() for key, value in metadata.items()}
    if set(names.values()) != {'damaged', 'normal'}:
        raise RuntimeError('模型类别与包装质检接口不匹配。')
    return inference, names


def suppress(boxes, scores, threshold=0.45):
    order = np.argsort(-scores)[:300]
    areas = np.prod(np.maximum(0, boxes[:, 2:] - boxes[:, :2]), axis=1)
    kept = []
    while order.size and len(kept) < 50:
        first, rest = int(order[0]), order[1:]
        kept.append(first)
        top = np.maximum(boxes[first, :2], boxes[rest, :2])
        bottom = np.minimum(boxes[first, 2:], boxes[rest, 2:])
        overlap = np.prod(np.maximum(0, bottom - top), axis=1)
        union = areas[first] + areas[rest] - overlap
        order = rest[overlap / np.maximum(union, 1e-8) <= threshold]
    return kept


def detect(image: Image.Image, size: int = 416, confidence: float = 0.30):
    model, names = load_model()
    started = perf_counter()
    width, height = image.size
    scale = min(size / width, size / height)
    scaled_width, scaled_height = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (size - scaled_width) // 2, (size - scaled_height) // 2
    canvas = Image.new('RGB', (size, size), (114, 114, 114))
    canvas.paste(image.resize((scaled_width, scaled_height), Image.Resampling.BILINEAR), (left, top))
    tensor = np.ascontiguousarray(np.asarray(canvas).transpose(2, 0, 1)[None], dtype=np.float32) / 255
    model_started = perf_counter()
    raw = model.run(None, {model.get_inputs()[0].name: tensor})[0]
    model_ms = (perf_counter() - model_started) * 1000
    rows = raw[0].T
    scores = rows[:, 4:].max(axis=1)
    rows, scores = rows[scores >= confidence], scores[scores >= confidence]
    classes = rows[:, 4:].argmax(axis=1)
    centers, halves = rows[:, :2], rows[:, 2:4] / 2
    boxes = np.concatenate((centers - halves, centers + halves), axis=1)
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / scaled_width, 0, 1)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / scaled_height, 0, 1)
    valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    boxes, scores, classes = boxes[valid], scores[valid], classes[valid]
    items = [{'xyxy': boxes[i].round(6).tolist(), 'confidence': round(float(scores[i]), 4),
              'label': names[int(classes[i])]} for i in suppress(boxes, scores)]
    if any(item['label'] == 'damaged' for item in items):
        status = 'damaged'
    elif items and min(item['confidence'] for item in items) >= 0.55:
        status = 'normal'
    else:
        status = 'review'
    return {'boxes': items, 'status': status, 'size': size,
            'model_ms': round(model_ms, 1), 'pipeline_ms': round((perf_counter() - started) * 1000, 1)}
