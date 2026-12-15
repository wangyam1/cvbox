# cvbox 数据集来源、目录规范与加载指南（v4 均衡全库）

> 遵循仓库轻量化与隐私/版权合规原则，GitHub 仓库 **不上传任何原始图片、数据集压缩包或第三方图片缓存**，仅保留元数据快照（[docs/dataset-summary-v4.json](dataset-summary-v4.json)、[docs/annotation-audit-v2.json](annotation-audit-v2.json)）、训练/评估构建脚本与两份最优发布 ONNX 权重。本文档完整说明本项目使用的全部数据集来源、筛选/盲审流程、本地目录结构以及各类加载与复训方法。

---

## 一、全部数据集来源明细（全库 3,169 张唯一实拍，8 向去重零泄漏）

`v4` 均衡全库由以下 **7 大渠道** 聚合而成，所有样本均经过 **精确 SHA-256 + 8 向旋转翻转（0°/90°/180°/270° + 水平翻转）`dHash ≤ 8`** 去重与跨集隔离（确保 `train_v4`、`val_v4`、`test_v4`、`Strict-85` 及用户实拍零重合）：

| 渠道 | 来源与获取方式 | 入库数（训练 / 全库） | 重点贡献类别 | 标注与核验方式 |
|---|---|---:|---|---|
| **1. `damaged_pkg v1`** | Roboflow 公开快递破损分割集（实例多边形） | `272 / 272` | 像素级破损多边形（用于 `YOLO11n-seg` 与热图监督） | 保留原多边形 + GLM-5.3-Flash v2 补标 4 级/7 类 + 隔离 10 张冻结集近重复 |
| **2. `benchmark-v2` / 自建实拍** | 本地自建快递实拍 + `packages2-v1` + `Parcel2D Real` + `Parcel3D` + `TAMPAR` | `341 / 503` | 历史冻结基准 `val-77` 与 `Strict-85`（原封不动保留） | 人工标注 + Neon Medium 独立盲审（`QWK = 0.7074`） |
| **3. `chanllon` 瓦楞纸箱开源库** | GitHub: [`chanllon/corrugated-cardboard-boxes-dataset`](https://github.com/chanllon/corrugated-cardboard-boxes-dataset)（`dataset3` + `post_station`） | `768 / 934` | 国内驿站手机实拍：轻度磕碰（281）、表面磨损（163）、真实受潮（16） | 原箱体/破损标注 + GLM-5.3-Flash + Neon 联系表逐图核验 |
| **4. Kaggle 破损包裹主动挖掘** | Kaggle: [`ayesha19765/damaged-package-detection`](https://www.kaggle.com/datasets/ayesha19765/damaged-package-detection)（原始 8,503 张） | `169 / 242` | 去 Roboflow `.rf.` 增广副本与 3D 渲染后，以 `v2.2` 主动挖掘稀有类 | 主动排序 + GLM-5.3-Flash 预标 + 全部受潮候选 Neon 逐图复核 |
| **5. HF & GitHub 13 开源纸箱仓** | 聚合 13 个真实开源快递/仓储纸箱仓库（完整列表见下方） | `334 / 478` | 穿孔、撕裂、开缝、仓储理赔受潮、门廊完好箱 | 去重清洗 + GLM-5.3-Flash 预标 + 受潮与 `test_ext` 100% Neon 盲审 |
| **6. 多语种真实受潮专项** | 跨 6 语种（EN/ZH/JA/KO/FR/DE）公开图源（Openverse / Wikimedia / Flickr / Bing 公开检索） | `519 / 602` | **真实受潮核心库（97 张可见水渍/雨滴/泡水，56% 非塌陷）** + 94 张干破损难负样本 | 160 张联系表初筛 + **Neon Medium 201 图无提示盲审净化**（确认 82 张纯可见水渍、94 张转干箱难负例、剔除 25 张越界图） |
| **7. Flickr / Wikimedia 稀有缺陷专项** | Wikimedia Commons API、Flickr Public Feed、Openverse API 实拍图 | `101 / 138` | 轻度（1 级）、表面磨损（38）、穿孔、开缝 | 85 张联系表 **Neon 100% 逐图视觉核验** |
| **合计（`v4` 零泄漏全库）** | **7 大渠道（去重拦截 272 张 + 冻结隔离 162 张）** | **`2,504 / 3,169`** | **`wet 135 (13.5×)` · `abrasion 381 (6.1×)` · `轻度 458 (10.2×)`** | **`test_v4` (`N=368`) 100% 视觉核验；GLM×Neon 双盲 `QWK = 0.8854`** |

### 附：第 5 渠道聚合的 13 个 HuggingFace & GitHub 开源仓明细

| 子源标识 | 开源仓库地址 | 净保留数 | 主要内容 |
|---|---|---:|---|
| `gh_sarthak_box_damage` | `github.com/SARTHAKSSS-MAKER/warehouse-damage-detection` | 210 | 仓储穿孔、表层剥离磨损、楼道包裹（CC BY 4.0） |
| `gh_deteksicardboard` | `github.com/itsJvmes/Edge-Based-Damaged-Box-Detection` | 110 | 撕裂穿孔（sobek）、压凹（penyok）、完好（CC BY 4.0） |
| `gh_yukhaing_carton_defect` | `github.com/yukhaing/physical-ai-team-project-2team` | 80 | 纸箱缺陷与完好（已剔除玩具盒/马赛克增广，CC BY 4.0） |
| `gh_amandeep_real_packages` | `github.com/Amandeep340/warehouse-damaged-package-detection` (`real_packages`) | 68 | 仓储实拍破损/受潮/完好包裹（CC BY 4.0） |
| `gh_sunamya_cardboard_damage` | `github.com/sunamya/Damage-detection-in-cardboard-boxes` | 54 | VIA 多边形标注破损纸箱（含穿孔、磨损、渗漏） |
| `hf_hilbs_packaging_box` | `huggingface.co/datasets/Hilbs/Packaging`（仅 `box` 类） | 44 | 真实门廊/门口完好快递纸箱 |
| `gh_rohan_claim_evidence` | `github.com/RohanKMuduli/Multi-Modal-Evidence-Review` | 16 | 真实快递理赔凭证（含水渍、雨滴、油渍、压角） |
| `gh_aryan_damaged_box` | `github.com/Aryan-2003/Damaged-Box-Classifier` | 13 | 去重后独立破损与完好实拍 |
| `gh_raksha_packages_5cls` | `github.com/RakshaRajkumar14/IU_Project-Raksha_Rajkumar_Kademani` | 9 | 5 类包裹去增广原图（含受潮、撕裂、压扁） |
| `gh_wnwanne_usps_fedex` | `github.com/wnwanne/damaged_package_detector` | 9 | 真实 USPS Priority Mail / FedEx 轻度磨损与破损 |
| `gh_rvinalv_box_damage` | `github.com/rvinalv/ImageDetection` | 7 | 去重后破损纸箱补充（CC BY 4.0） |
| `gh_chiomaibe_box` | `github.com/ChiomaIbe/Damaged_box_detection` | 4 | 破损与完好补充 |
| `gh_noahhem_damaged_packages` | `github.com/noahHem/box-ia` | 3 | 含大幅渗水纸箱（剔除与 `damaged-pkg-v1` 重合项） |

> **已审计并主动剔除的噪声开源库（0 张入库）**：`quailrobot`（纯 3D 合成渲染）、`armbench_tiny`（机械臂抓取书本/塑料袋，非快递纸箱）、`Gabriel8/cardboard-box-anomaly-detection`（未折箱平面瓦楞纸板）、`Cong2612/cardboard-qc-*`（图像内嵌绿色检测框水印）、`siberspace/carton`（人物肖像误匹配）、`Ovaltinearoimak/carton`（饮料盒）及所有带 Getty/Alamy/123RF 水印或白底矢量图。

---

## 二、本地目录结构规范

默认直接运行 Web 质检台 **不需要下载任何数据集**（仅需仓库自带的 `models/*.onnx`）。如需复现训练、校准或展示真实样例，目录布局如下（`data/` 与 `samples/` 均已配置在 `.gitignore` 中，不会被误提交至 Git）：

```text
cvbox/
├── samples/                                # [可选] Web 端内置快捷样例 & 训练图鉴缩略图（gitignored）
│   ├── index.json                          # 质检台一键样例索引（缺失时自动回退为内置程序化样例）
│   ├── wet_soaked.jpg                      # 样例图文件（自定义任意 JPEG）
│   └── showcase/                           # #/datagen「训练数据全景展示」8 类代表缩略图
│       ├── sc_wet_soaked.jpg
│       ├── sc_wet_patch.jpg
│       ├── sc_mild_corner.jpg
│       ├── sc_abrasion.jpg
│       ├── sc_hole.jpg
│       ├── sc_open_seam.jpg
│       ├── sc_collapse.jpg
│       └── sc_intact.jpg
├── data/                                   # [训练/评测专用，gitignored]
│   ├── benchmark-v1/                       # 历史冻结基准（含 manifest.json 与 segmentation/images|labels）
│   ├── damaged-pkg-v1/                     # 公开实例分割多边形集（含 source-index.json 与 YOLO labels）
│   ├── seg-v2-416/                         # scripts/build_seg_v2_dataset.py 生成的 YOLO11n-seg 训练集
│   │   ├── data.yaml                       # YOLO 分割数据配置（names: [parcel, damage]）
│   │   ├── images/{train,val}/
│   │   └── labels/{train,val}/
│   ├── open-datasets/                      # 多源开源数据目录
│   │   ├── chanllon/                       # chanllon 瓦楞纸箱开源库
│   │   ├── harvest_hf_gh/                  # HF/GitHub 13 仓清洗结果（images/ + manifest.json + glm53_labels.json）
│   │   ├── harvest_kaggle_mine/            # Kaggle/Chanllon 主动挖掘结果（images/ + manifest.json）
│   │   ├── harvest_wet_real/               # 多语种真实受潮专项（images/ + manifest.json）
│   │   ├── harvest_rare_classes/           # Flickr/Wikimedia 轻度与磨损专项（images/ + manifest.json）
│   │   └── open_curated/                   # 初轮 Openverse/Flickr 审核集
│   └── annotations-v2/
│       ├── training-manifest-v3.json       # v2.2 阶段清单
│       ├── training-manifest-v4.json       # v3.0 最终均衡全库清单（train/val_v4/test_v4/val/test）
│       ├── neon-wet-purify/                # 201 图受潮盲审净化结果（mapping.json + purify_batch1..4.json）
│       └── neon-v4-test-blind/             # 134 图 test_ext 盲审结果（mapping.json + neon_test_batch1..2.json）
└── docs/                                   # [随仓库提交，纯 JSON 元数据，0 图片]
    ├── dataset-summary-v4.json             # 驱动 #/datagen 训练数据全景展示面板
    └── annotation-audit-v2.json            # 驱动 #/home 与 #/datagen 盲审质量统计
```

---

## 三、核心数据清单 Schema（`training-manifest-v4.json`）

`BoxInspectNet` 训练脚本与校准脚本统一通过 JSON 清单加载数据，顶层结构与单条样本格式如下：

```json
{
  "schema": "cvbox-training-manifest-v4",
  "train": [ /* 2,504 条训练样本 */ ],
  "val": [ /* 77 条历史冻结验证集 */ ],
  "val_v4": [ /* 297 条均衡验证集（含 val-77） */ ],
  "test": [ /* 85 条历史冻结 Strict-85 */ ],
  "test_v4": [ /* 368 条扩容均衡独立测试集（含 Strict-85，100% 视觉核验） */ ]
}
```

每条样本记录的标准字段（所有路径均为相对于仓库根目录的 POSIX 相对路径）：

```json
{
  "id": "wet2_wet_real_0001",
  "sha256": "c30dd91b083e3263...",
  "split": "train",
  "sources": ["harvest_wet_real:bing_en"],
  "path": "data/open-datasets/harvest_wet_real/images/wet_verified/wet_real_0001.jpg",
  "seg_label_path": null,
  "swap_dp_classes": false,
  "parcel_boxes": [],
  "boxes": [],
  "binary_label": "damaged",
  "grade_level": 2,
  "grade_name": "中度",
  "grade_source": "neon_blind_purified_wet",
  "visual_verified": true,
  "defects": {
    "wet": "present",
    "collapse": "absent",
    "tear": "absent",
    "hole": "absent",
    "corner": "absent",
    "open_seam": "present",
    "abrasion": "absent"
  },
  "present_types": ["wet", "open_seam"]
}
```

- **三态缺陷取值**：`"present"`（阳性）、`"absent"`（阴性）、`"unknown"`（无法确认，训练损失自动通过 `defect_known` 掩码屏蔽，绝不静默当负样本）。
- **四级严重程度**：`0=完好`、`1=轻度`、`2=中度`、`3=重度`、`-1=unknown`（训练时自动屏蔽分级损失）。

---

## 四、数据加载实操指南（四类场景）

### 场景 1：仅部署与体验 Web 质检台（可选挂接本地真实样例）

洁净克隆仓库后直接 `python app.py` 即可运行：
- `#/datagen` 的 **训练数据全景展示** 自动读取随仓库发布的 [docs/dataset-summary-v4.json](dataset-summary-v4.json) 与 [docs/annotation-audit-v2.json](annotation-audit-v2.json)，无需下载任何数据集即可展示完整图表与台账；
- 若希望在 **智能质检台 (`#/inspect`)** 顶栏显示自定义真实快捷样例（取代内置程序化样例），只需在仓库根目录下新建 `samples/` 目录，放入若干 `.jpg` 图片并创建 `samples/index.json`：

```json
{
  "wet_soaked": { "label": "真实受潮 · 雨浸水渍箱", "file": "wet_soaked.jpg" },
  "damaged_crush": { "label": "真实破损 · 撕裂压塌箱", "file": "damaged_crush.jpg" },
  "intact_box": { "label": "真实完好 · 标准快递箱", "file": "intact_box.jpg" }
}
```

- 若希望在 **`#/datagen` 训练样例图鉴** 显示 8 张真实缩略图，将对应 8 张缩略图放入 `samples/showcase/`（文件名与 `docs/dataset-summary-v4.json` 中 `showcase[*].file` 对应）即可，后端 `/api/dataset-curation/showcase/{item_id}` 会自动识别并加载。

---

### 场景 2：在 Python 中直接加载 `BoxInspectNet` 训练/验证数据

安装训练依赖（`pip install -r requirements-train.txt`）后，可直接复用 [scripts/train_box_inspect.py](../scripts/train_box_inspect.py) 内置的 `ParcelInspectDataset` 类加载任意符合上述 Schema 的清单：

```python
import json
from pathlib import Path
from torch.utils.data import DataLoader
from scripts.train_box_inspect import ParcelInspectDataset

manifest = json.loads(Path("data/annotations-v2/training-manifest-v4.json").read_text(encoding="utf-8"))

# 训练集：自动开启 5 模态物理受潮/扁塌/阴影难负样本增强 + 224x224 箱体裁剪 + 4 通道物理光谱先验提取
train_ds = ParcelInspectDataset(manifest["train"], is_train=True, synth_wet_prob=0.03, synth_collapse_prob=0.10)
val_ds = ParcelInspectDataset(manifest["val_v4"], is_train=False)
test_ds = ParcelInspectDataset(manifest["test_v4"], is_train=False)

train_loader = DataLoader(train_ds, batch_size=48, shuffle=True)
batch = next(iter(train_loader))
print(batch["rgb"].shape)          # torch.Size([48, 3, 224, 224])  ImageNet 归一化 RGB
print(batch["prior"].shape)        # torch.Size([48, 4, 224, 224])  4 通道物理-光谱先验图
print(batch["grade"].shape)        # torch.Size([48])               四级标签 0..3 (-1 屏蔽)
print(batch["defect_y"].shape)     # torch.Size([48, 7])            7 类多标签 [wet..abrasion]
print(batch["defect_known"].shape) # torch.Size([48, 7])            三态掩码 (1=已知, 0=unknown)
print(batch["hm_targets"].shape)   # torch.Size([48, 3, 28, 28])    [damage, wet, collapse] 空间热图真值
```

---

### 场景 3：完整复现数据构建、双模型训练与冻结校准

准备好 `data/` 目录下的开源数据后（例如按第一节链接下载 `chanllon`、`kaggle` 及自定义目录），在已激活的 Conda 环境中依次执行：

```bash
conda activate cvbox
pip install -r requirements-train.txt

# 1) 构建 8 向去重零泄漏 v4 训练/验证/测试清单，并同步生成前端纯元数据快照
python scripts/build_manifest_v4.py
python scripts/export_dataset_summary_v4.py

# 2) （可选）构建 YOLO11n-seg v2 分割集（data/seg-v2-416/data.yaml）并训练导出 416 ONNX
PYTHONPATH=. python scripts/build_seg_v2_dataset.py
PYTHONPATH=. python scripts/train_seg_v2.py \
  --data data/seg-v2-416/data.yaml \
  --epochs 55 --imgsz 416 --batch 16 \
  --out-onnx models/cvbox-seg-v2-416.onnx

# 3) 训练 BoxInspectNet v3 及 3 组同骨干可控消融，并导出 224 ONNX
PYTHONPATH=. python scripts/train_box_inspect.py \
  --manifest data/annotations-v2/training-manifest-v4.json \
  --epochs 36 --batch-size 48 --lr 1.2e-3 --seed 42 \
  --out-dir runs/box-inspect-v3 \
  --out-onnx models/cvbox-inspect-v2-224.onnx

# 4) 在 val_v4 上冻结校准 models/manifest.json，并在 Strict-85 与 test_v4 双基准上一次评估
PYTHONPATH=. python scripts/calibrate_and_eval_v2.py \
  --manifest data/annotations-v2/training-manifest-v4.json \
  --ablation-report runs/box-inspect-v3/ablation-report.json \
  --version 3.0.0

# 5) 执行本机 CPU 暖机延迟压测（写入 models/cpu-benchmark.json）
PYTHONPATH=. python -m scripts.benchmark_cpu --warmup 30 --runs 200 --threads 4
```

---

### 场景 4：加载与扩充自定义业务纸箱数据

有 3 种零门槛方式把你新拍的快递纸箱照片纳入训练闭环：

1. **Web 端批量预标（`#/datagen`）**：在 `.env` 配置 `ZHIPU_API_KEY` 后，于「数据与标注」视图一次上传 `1–20` 张照片，系统自动用本地双 ONNX 引擎预检 + `GLM-5.3-Flash` 生成 4 级/7 类预标，并支持一键下载标准 JSON 与多类 YOLO ZIP。
2. **质检台人工复核自动回流（`#/inspect` → `#/datagen`）**：在「智能质检台」修正检出结果并点击「保存复核并自动回流」，样本会自动沉淀至本地 `data/feedback-dataset/`（含 `data.yaml`），并可通过 `/api/feedback-dataset/export.zip` 一键导出。
3. **命令行大批量预标**：将新图片整理后运行 [scripts/relabel_glm53.py](../scripts/relabel_glm53.py)（建议 `--workers 3` 防止 429 限流），再合入自定义 `manifest.json` 传给 `scripts/train_box_inspect.py --manifest <your_manifest.json>` 即可直接加载训练。
