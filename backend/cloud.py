import base64
import json
import os
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ENDPOINT = 'https://open.bigmodel.cn/api/paas/v4/chat/completions'


class CloudError(Exception):
    pass


def configured():
    return bool(os.getenv('ZHIPU_API_KEY', '').strip())


def review(jpeg: bytes):
    api_key = os.getenv('ZHIPU_API_KEY', '').strip()
    model = os.getenv('ZHIPU_MODEL', 'glm-4v-flash')
    if not api_key:
        raise CloudError('请在本地 .env 设置 ZHIPU_API_KEY。')
    payload = {
        'model': model,
        'messages': [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': base64.b64encode(jpeg).decode('ascii')}},
            {'type': 'text', 'text': '你是包装外观复核员。用中文简述照片中可见的包装异常及位置，例如破洞、撕裂、压痕。'
                                     '把有把握的观察与不确定的情况分开。无法判断时建议补拍。'
                                     '至多三句。不要转录地址、姓名、电话、单号或图中文字。'},
        ]}],
        'thinking': {'type': 'disabled'},
        'max_tokens': 400,
    }
    request = Request(ENDPOINT, json.dumps(payload).encode('utf-8'),
                      {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}, method='POST')
    start = perf_counter()
    try:
        with urlopen(request, timeout=45) as response:
            result = json.load(response)
        content = result['choices'][0]['message']['content']
        if not isinstance(content, str) or not content.strip():
            raise ValueError
    except HTTPError as error:
        if error.code in (401, 403):
            raise CloudError('智谱鉴权失败，请检查应用密钥和模型权限。') from error
        if error.code == 429:
            try:
                code = str(json.load(error).get('error', {}).get('code', ''))
            except (OSError, ValueError, AttributeError):
                code = ''
            if code == '1305':
                raise CloudError('智谱模型当前访问量过大（1305），请稍后复核。') from error
            raise CloudError('智谱接口繁忙或额度受限，请稍后复核。') from error
        raise CloudError(f'智谱接口返回 HTTP {error.code}。') from error
    except (URLError, OSError) as error:
        raise CloudError('智谱接口暂时无法连接，可继续使用本地检测。') from error
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise CloudError('智谱接口没有返回有效的复核文本。') from error
    return {'text': content.strip()[:1500], 'model': model,
            'elapsed_ms': round((perf_counter() - start) * 1000)}
