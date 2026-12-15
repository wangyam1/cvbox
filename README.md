# cvbox v2 — 智能快递纸箱破损、受潮与扁塌分级质检平台

面向物流分拣与质检场景的 **纯 CPU 离线深度学习双引擎** 快递纸箱质检系统。项目以 **ONNX Runtime CPU** 为统一推理后端，零 PyTorch / Ultralytics 部署依赖，架构兼容 **Apple Silicon（M 系列）macOS** 与 **Intel Core i5-1240P 级轻薄本 CPU**（Apple M5 已完成 200 次暖机压测；Intel i5-1240P 实机与 Windows 洁净首启待目标硬件复测验证），内置 **Prism 光学琉璃双主题（亮/暗）五视图 Web 质检台** 与零配置 SQLite 持久化。

---

## 核心创新与技术亮点

针对传统规则型视觉检测「无深度学习分级、未覆盖箱子潮湿与扁塌、破损区域浅色覆盖缺失、可解释性弱」四大痛点，cvbox v2 设计并验证了以下核心架构：

1. **双引擎纯 CPU 协同架构（总权重 18.47 MiB，单文件均 < 50,000,000 B）**
   - **分割引擎 `models/cvbox-seg-v2-416.onnx`（11.01 MiB / 11,546,050 B）**：基于 `YOLO11n-seg` 在多源扩充分割集（986 张训练 / 38 张真实多边形验证）上训练，`416×416` 输入，输出 `{0: parcel, 1: damage}` 像素级实例掩码。
   - **多任务分级与专项缺陷引擎 `models/cvbox-inspect-v2-224.onnx`（7.46 MiB / 7,824,437 B，v3.0）**：基于轻量 `MobileNetV3-Small 1.0`（`BoxInspectNet`），集成 **Avg+Max 双空间池化** 与 **多尺度物理先验直通读出（Prior-Readout）**，在由 4 路并行 Neon 数据智能体协同扩充并盲审净化的 **`v4` 多源均衡全库（3,169 张唯一实拍，训练集 2,504 张 / 验证集 `val_v4` 297 张 / 扩容独立测试集 `test_v4` 368 张 + 冻结 `Strict-85` 85 张）** 上训练，同步输出 **4 级有序严重程度概率**、**7 类多标签缺陷概率**、**28×28 空间热图** 与 **代数忠实概念归因**。
   - **验证集冻结校准层 `models/manifest.json`**：仅在独立验证集 `val_v4`（297 张，含 22 张盲审净化真实受潮与 48 张轻度样本）上拟合 3 特征对数几率 L2 逻辑回归 + 温度缩放、单调 3 切点 CORAL 校准与 7 类缺陷阈值，离线评测与在线服务共用同一冻结判定入口（100% 同口径）。

2. **多尺度物理-光谱先验门控融合（Multi-Scale Physics-Spectral Prior Gated Fusion）**
   - 借鉴 CVPR 近期空谱异常检测思路，在 ONNX 图外以与训练完全一致的共享预处理（[backend/vision_priors.py](backend/vision_priors.py)，CPU P50 仅 **3.83 ms**）提取 4 通道物理视觉先验：
     - `多尺度 LAB 亮度衰减`（36 px + 96 px 双尺度闭运算 + 全箱 85 分位干纸面锚点，兼顾小水点与大面积整侧毛细水浸）
     - `暖棕瓦楞色度 × 暗化交互先验`（区分暖饱和湿纸板与冷灰阴影/纯黑破洞）
     - `Sobel 折痕梯度能量`（表征箱体扁塌压痕与折弯棱线）
     - `DoG + Laplacian 空间光谱残差`（突出撕裂瓦楞纤维与不规则破口纹理）
   - 通过轻量通道与空间双门控（`GatedCrossModalFusion`）+ 多尺度先验直通读出与 RGB 语义流融合；`wet`（潮湿）与 `collapse`（扁塌）最终均由深度学习网络端到端判定。

3. **可解释 Concept-Residual 单调 CORAL 四级分级**
   - 借鉴 Concept Bottleneck 残差归因思想，将连续严重程度潜变量严格分解为：
     $$s(x) = \sum_{c=1}^{7} \operatorname{softplus}(w_c)\cdot p_c(x) + r_{\text{struct}}(f(x))$$
   - 7 个缺陷概念（`wet, collapse, tear, hole, corner, open_seam, abrasion`）权重恒非负，配合严格递增阈值 $t_0 < t_1 < t_2$ 保证累积概率严格单调 $P(y \ge 1) \ge P(y \ge 2) \ge P(y \ge 3)$，在前端直接展示可审计的逐项归因条。

4. **两档证据浅色半透明破损覆盖**
   - **第一档「分割区域」**：浅珊瑚 `#FFB9A8`（透明度 `28%`），覆盖 YOLO11n-seg v2 检出的真实破损多边形（采用外轮廓填充实心箱体域防止破洞/缺角掩码被误裁）。
   - **第二档「疑似区域」**：当深度学习专项头触发 `wet` 或 `collapse`（或分割未覆盖破损）且存在**有效箱体掩码**时，叠加经验证集门槛过滤的浅蓝 `#A8D8FF`（潮湿）或浅紫 `#D9C4FF`（扁塌）空间热图（透明度 `22%`），严格裁剪在有效箱体掩码内，形态学平滑后再次强制排除第一档像素，同像素优先分割色、热图重叠取最高响应；无有效箱体掩码或热图未达门槛时显式显示「已判定破损，定位证据不足」。

5. **多源均衡数据扩充与 GLM-5.3-Flash × Neon Medium 盲审净化闭环**
   - **类别均衡大扩容（v2.0 → v4.0）**：聚合 7 大公开与实拍来源（`benchmark-v2`、`damaged-pkg-v2`、`chanllon` 瓦楞纸箱开源库、Kaggle 8.5k 主动挖掘、HF & GitHub 13 个真实纸箱仓、6 语种真实受潮专项与 Flickr/Wikimedia 轻度磨损专项），全库唯一实拍由 `775` 张扩充至 **`3,169` 张（4.1×）**，全面缓解标签偏斜：
     - `箱子潮湿 (wet)`：`10 → 135 张（13.5×）`（经 Neon Medium 201 图无提示盲审净化，确认 82 张纯可见水渍，将 94 张检索词偏置干箱纠偏为高价值 `wet=absent` 难负样本，剔除 25 张越界图）
     - `表面磨损 (abrasion)`：`62 → 381 张（6.1×）`
     - `轻度破损 (1 级)`：`45 → 458 张（10.2×）`
     - `穿孔 (hole)`：`141 → 448 张（3.2×）` · `破损开缝 (open_seam)`：`222 → 572 张（2.6×）` · `箱子扁塌 (collapse)`：`330 → 820 张（2.5×）` · `边角破损 (corner)`：`301 → 981 张（3.3×）` · `撕裂 (tear)`：`408 → 994 张（2.4×）`
   - **防泄漏与同分布分层**：全库执行 **精确 SHA-256 + 8 向旋转翻转 `dHash ≤ 8`** 严格跨集去重，按「数据源 × 缺陷 × 等级」分层 IID 划分（约 70% 训练 / 13% 验证 / 17% 测试），并原封不动保留历史冻结 `val-77` 与 `Strict-85`。`test_v4`（`N=368`）中全部新增 254 张样本均经过 Neon 视觉核验（其中 131 对 GLM × Neon Medium 双盲分级 **`QWK = 0.8854`**，64 图双盲复核 **`QWK = 0.8115`**，均远超 0.75 门槛）。

---

## 从零使用 Conda 搭建环境与启动（macOS / Windows 通用）

### 1. 克隆仓库

```bash
git clone https://github.com/wangyam1/cvbox.git
cd cvbox
```

> 仓库仅随代码附带两份最优发布权重 `models/cvbox-seg-v2-416.onnx`（11.01 MiB）、`models/cvbox-inspect-v2-224.onnx`（7.46 MiB）与冻结校准清单 `models/manifest.json`，克隆后无需重新训练即可直接离线推理。原始图片、数据集与私有凭证均不上传仓库。

### 2. 创建并激活 Conda 环境（Python 3.12）

请先安装 [Miniconda](https://docs.conda.io/en/latest/miniconda.html) 或 Anaconda，然后在终端（macOS Terminal / Windows Anaconda Prompt 或 PowerShell）执行：

```bash
# 1) 创建独立的 Python 3.12 环境
conda create -n cvbox python=3.12 -y

# 2) 激活环境
conda activate cvbox

# 3) 安装纯 CPU 运行依赖（轻量快速，无需 PyTorch / Ultralytics / MySQL）
pip install -r requirements.txt
```

> 若国内网络下载较慢，可附加清华镜像源：
> `pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`
>
> 如需连接外部 MySQL（而非默认 SQLite），再额外安装可选驱动：`pip install "PyMySQL[rsa]>=1.1,<2"`。

### 3. （可选）安装训练、重标与测试依赖

仅当你需要重新训练模型、导出 ONNX、运行校准脚本或执行测试套件时，再安装训练依赖：

```bash
conda activate cvbox
pip install -r requirements-train.txt
```

### 4. 一键启动系统（零 MySQL 配置，自动初始化 SQLite）

- **通用启动（macOS / Windows / Linux，推荐在已激活的 `cvbox` Conda 终端中运行）**：
  ```bash
  conda activate cvbox
  python app.py
  ```
- **macOS / Linux 快捷脚本**：
  ```bash
  conda activate cvbox
  chmod +x start.sh
  ./start.sh
  ```
- **Windows 快捷脚本（请在已执行 `conda activate cvbox` 的终端中运行）**：
  ```powershell
  conda activate cvbox
  # Windows PowerShell
  .\start.cmd
  # 或 Windows Command Prompt (CMD)
  start.cmd
  ```

启动后浏览器访问 **`http://127.0.0.1:5004/login`**：
- 首次从干净目录运行会自动创建 SQLite 数据库（`instance/cvbox.sqlite3`、`instance/inspections.sqlite3`）及初始管理员账号（初始密码写入本地 `instance/admin-login.txt`）。
- 本机默认开启演示模式（`CVBOX_DEMO_MODE=1`），可在登录页点击 **「本机演示模式 · 一键进入质检台」** 直接体验；共享或生产环境请在 `.env` 中设置 `CVBOX_DEMO_MODE=0`。
- 如需切换外部 MySQL，可复制 `.env.example` 为 `.env`，安装 `PyMySQL[rsa]` 并显式配置 `DATABASE_URL=mysql://user:pass@host:3306/dbname`。

### 5. Intel Core i5-1240P CPU 与 Apple Silicon 线程配置

[backend/dual_engine.py](backend/dual_engine.py) 默认将 ONNX Runtime CPU `intra_op_num_threads` 约束为 **4 线程**（`inter_op_num_threads = 1`，贴合 Intel Core i5-1240P 的 4 个性能核 P-Core 与 Apple Silicon 性能核，避免跨 E-Core 争用导致 P95 抖动）。如需手动指定线程数，可通过环境变量 `CVBOX_ORT_THREADS`（亦兼容别名 `CVBOX_CPU_THREADS`）覆盖：

```bash
# macOS / Linux
CVBOX_ORT_THREADS=4 python app.py

# Windows PowerShell
$env:CVBOX_ORT_THREADS="4"; python app.py
```

---

## 实验评测与消融结果（v3.0 冻结模型 · 双基准离线与在线 100% 同口径）

全部评测严格在独立验证集 `val_v4`（297 张）冻结 `models/manifest.json` 后于 **历史冻结 `Strict-85`（N=85）** 与 **扩容均衡独立集 `test_v4`（N=368，100% 视觉核验真值，每级 ≥ 55 张）** 同步执行。详细 JSON 见 [models/eval-v2-report.json](models/eval-v2-report.json)、[docs/dataset-summary-v4.json](docs/dataset-summary-v4.json) 与 [models/cpu-benchmark.json](models/cpu-benchmark.json)。未过线或未在目标实机测试的指标均如实标注「未达标」或「待验证」。

### 1. 双基准验收指标总表

| 评测维度 | 核心指标实测值（v3.0） | 门槛 / 参考基线 | 状态 |
|---|---|---|---|
| **二分类 · Strict-85（历史冻结 N=85，51 阳 / 34 阴）** | **ROC-AUC = 0.9769**（95% CI `[0.9462, 0.9962]`）<br>PR-AUC = 0.9848，破损 **F1 = 0.9412**（P=0.9412, R=0.9412, Acc=0.9294） | 门槛：AUC ≥ 0.910、F1 ≥ 0.80<br>旧域路由基线：AUC 0.8982（v2.2: 0.9452） | **达标**（较旧基线 **+0.0787**） |
| **二分类 · test_v4（扩容多源独立集 N=368，222 阳 / 146 阴）** | **ROC-AUC = 0.8242**（95% CI `[0.7851, 0.8655]`），PR-AUC = 0.8522，**F1 = 0.8009**（P=0.7956, R=0.8063, Acc=0.7582） | 跨 7 大开源与实拍域大样本压力基准 | **F1 达标（≥0.80）** |
| **四级严重程度分级 · test_v4（N=363，每级 ≥ 55 张）** | **QWK = 0.6474**，Acc = 0.5730，Macro-F1 = 0.5378<br>逐级 F1：完好 (n=146) **0.697** · 轻度 (n=55) **0.351**（原 0.00）· 中度 (n=102) **0.505** · 重度 (n=60) **0.598**<br>同期 Strict-85（N=80）：**QWK = 0.8462**，Macro-F1 = 0.5478 | 门槛：QWK ≥ 0.60、Macro-F1 ≥ 0.60（每级≥10）<br>旧面积规则：QWK = -0.081 | **QWK 达标；Macro-F1 待进一步提升** |
| **箱子潮湿 `wet`（test_v4 独立真实集 32 阳 / 335 阴）** | **ROC-AUC = 0.8303**，**F1 = 0.4286**（原 v2.2 为 0.154，提升 `2.8×`），P = 0.3947，R = 0.4688；<br>5 模式物理水渍压力对照（34/34）：单模型高分离，与真实集严格分列 | 门槛：≥20 阳 / ≥40 阴（已达样本量要求），P/R/F1 ≥ 0.75 | **样本量达标（32 阳）；精度未达标** |
| **箱子扁塌 `collapse` 及其他 5 类缺陷（test_v4 N=368）** | `collapse` (114/252)：**AUC 0.8289 / F1 0.6667**（P 0.609, R 0.737）<br>`tear` (93/273)：**AUC 0.8903 / F1 0.6364** · `hole` (37/320)：**AUC 0.8804 / F1 0.4554**<br>`open_seam` (74/290)：**AUC 0.8281 / F1 0.5614** · `corner` (132/234)：**F1 0.6184** · `abrasion` (54/312)：**AUC 0.6672 / F1 0.3250** | 门槛：P/R/F1 均 ≥ 0.75 | **未达标**（全 7 类均已具备大样本独立真实评测） |
| **两档浅色覆盖（Strict-85 43 张含框 / 137 实例，34 完好）** | 全实例覆盖图率 **2/43（4.65%）**，至少 1 实例 **13/43（30.23%）**，按实例 **22/137（16.06%）**；<br>**完好图误覆率降至 2/34（5.88%）**（原 v2.2 为 11.76%） | 门槛：全实例 ≥ 90%、完好误覆 ≤ 5% | **未达标**（完好误覆显著收敛至 5.88%） |
| **纯 CPU 端到端延迟（默认 4 线程，30 预热 + 200 次）** | Apple M5 实测：**P50 = 70.63 ms，P95 = 121.80 ms**（分割 8.85 ms + 先验 3.83 ms + 分类 2.05 ms + 覆盖 27.93 ms）；腾讯云 Xeon 8255C 4 vCPU 暖机实测 ~`101–152 ms` | 门槛：Apple M5 与 Intel i5-1240P 均 P95 ≤ 250 ms | **Apple M5 达标；Intel i5-1240P 与 Windows 首启待验证** |
| **同骨干消融创新验证** | `test_v4 (N=363)` 完整版较同骨干 RGB 基线 **QWK +0.1057**（0.5417 → 0.6474，纯网络 +0.1358）；`Strict-85` **QWK +0.1705**（0.6757 → 0.8462） | 门槛：相对同骨干 RGB 基线 QWK ≥ +0.03 | **达标**（双基准均超 3.5–5.6 倍门槛） |

### 2. 同骨干可控消融实验（MobileNetV3-Small 1.0，2,504 张多源均衡训练，相同划分与随机种子）

| 模型配置 | 物理先验融合 | CORAL 分级 | 两档热图 | `test_v4` QWK（ΔQWK） | `test_v4` Macro-F1 | `test_v4` 受潮 AUC | `Strict-85` QWK | `Strict-85` 二分类 AUC |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `rgb_ce_baseline`（纯 RGB 4 分类 CE） | ✗ | ✗ | ✗ | 0.5417（基准） | 0.5120 | 0.8032 | 0.6757 | 0.9214 |
| `+ prior_ce_ablation`（多尺度物理先验融合） | ✓ | ✗ | ✗ | 0.5947（+0.0530） | 0.5267 | 0.7937 | 0.7809 | 0.9111 |
| `+ box_inspect_v2_full`（Concept-Residual CORAL） | ✓ | ✓ | ✗ | **0.6775（+0.1358）** | 0.5298 | **0.8394** | 0.8353 | 0.9757 |
| **cvbox v3.0 完整双引擎融合 + 两档热图** | ✓ | ✓ | ✓ | **0.6474（+0.1057）** | **0.5378** | 0.8303 | **0.8462** | **0.9769** |

---

## 前端五视图架构与视觉验收

前端采用零构建、零外部 CDN 的原生 HTML/CSS/JS **Prism 光学琉璃双主题** 实现，顶栏固定五个核心视图（系统设置收纳于右上角账号菜单，登录页独立为 `/login`）：

1. **总览 (`#/home`)**：Bento Hero 概览卡、四列核心 KPI 与 v4 全库（3,169 张）原生 SVG 分布图。
2. **智能质检台 (`#/inspect`)**：移动端后置镜头一键拍照压缩、本地上传 / 内置样例、原图与浅色覆盖左右对照画布、透明度滑块与分图层开关、CORAL 四级概率条、潮湿/扁塌专项卡、Concept-Residual 概念归因条及处置方案与人工复核回流。
3. **模型评估 (`#/eval`)**：支持 **扩容均衡集 `test_v4 (N=368)` 与 历史冻结 `Strict-85 (N=85)` 一键切换**，含多曲线 SVG ROC 对比、四级混淆矩阵、同骨干消融表、全 7 类缺陷独立实测表与 CPU 延迟基准。
4. **数据与标注 (`#/datagen`)**：全新 **训练数据全景展示面板**（4 列数据 KPI、Train/Val/Test 四级分层 SVG 柱状图、7 类缺陷 v2.0→v4.0 扩充对比与采样权重、8 类代表性真实训练样例图鉴）、GLM×Neon 盲审质量审计、7 大数据源防泄漏台账与批量预标队列。
5. **质检档案 (`#/archive`)**：多条件检索、浅色覆盖留档详情弹窗、人工复核与 CSV 导出。

经 `gpt-6-luna` 实时浏览器全流程调试与截图，并由 `Gemini 4 Neon Medium` 独立审图出具完整验收报告（最终结论 **PASS**，0 控制台报错、0 HTTP 4xx/5xx），详见 [docs/FRONTEND_VISUAL_REPORT.md](docs/FRONTEND_VISUAL_REPORT.md)。

---

## 数据集来源与加载说明（v4 均衡全库 · 3,169 张唯一实拍）

仓库遵循轻量化与版权规范，**不随 Git 上传任何原始图片**；部署推理仅需仓库自带的两份最优 ONNX 权重，无需下载数据集。若需复现训练、查看完整开源仓链接或加载自定义数据，请同时参考详尽手册 **[docs/DATA_GUIDE.md](docs/DATA_GUIDE.md)** 与元数据快照 **[docs/dataset-summary-v4.json](docs/dataset-summary-v4.json)**。

### 1. 使用的数据集清单（7 大渠道，8 向旋转翻转 `dHash ≤ 8` 零泄漏隔离）

| 数据来源 | 获取渠道 | 纳入数（训练 / 全库） | 主要覆盖与贡献 |
|---|---|---:|---|
| **`damaged_pkg v1`** | Roboflow 公开快递破损分割集 | `272 / 272` | 精确破损实例多边形 + GLM/Neon 4 级 7 类重标 |
| **`benchmark-v2` / 自建实拍** | 自建实拍 + `packages2-v1` + `Parcel2D/3D` + `TAMPAR` | `341 / 503` | 提供历史冻结基准 `val-77` 与 `Strict-85` |
| **`chanllon` 瓦楞纸箱开源库** | [`chanllon/corrugated-cardboard-boxes-dataset`](https://github.com/chanllon/corrugated-cardboard-boxes-dataset) | `768 / 934` | 国内驿站手机俯拍，大幅补齐轻度（281）与磨损（163） |
| **Kaggle 破损包裹主动挖掘** | [`ayesha19765/damaged-package-detection`](https://www.kaggle.com/datasets/ayesha19765/damaged-package-detection)（8.5k 去增广） | `169 / 242` | 剥离 `.rf.` 增广副本与 3D 渲染后主动挖掘稀缺样本 |
| **HF & GitHub 13 开源纸箱仓** | `Hilbs/Packaging` + `warehouse-damage-detection` + `Edge-Based-Damaged-Box-Detection` 等 13 仓（完整链接见 [DATA_GUIDE.md](docs/DATA_GUIDE.md)） | `334 / 478` | 穿孔、撕裂、开缝、仓储理赔受潮、门廊完好箱 |
| **多语种真实受潮专项** | 跨 6 语种（EN/ZH/JA/KO/FR/DE）公开图源（Openverse / Wikimedia / Flickr / Bing 公开源） | `519 / 602` | 经 Neon Medium 201 图无提示盲审净化：**97 张纯可见受潮** + 94 张干箱难负样本 |
| **Flickr / Wikimedia 稀有缺陷专项** | Wikimedia Commons API / Flickr Public Feed / Openverse API | `101 / 138` | 85 联系表 Neon 逐图核验的轻度、表面磨损与穿孔箱 |

> **标签均衡效果（`v2.0 → v4.0`）**：全库 `775 → 3,169` 张（`4.1×`），其中 **箱子潮湿 `10 → 135`（`13.5×`）**、**表面磨损 `62 → 381`（`6.1×`）**、**轻度破损 `45 → 458`（`10.2×`）**、**穿孔 `141 → 448`（`3.2×`）**；按「数据源 × 缺陷 × 等级」三层同分布划分为 `train_v4 (2,504)` / `val_v4 (297)` / `test_v4 (368)`（含 `Strict-85`，`test_v4` 100% 经视觉核验）。

### 2. 如何加载数据（推理样例 / Python 训练 / 复现构建）

- **（1）Web 端部署与自定义样例加载（零数据集可启动）**
  - `#/datagen` 的 **训练数据全景展示** 自动加载随仓发布的 `docs/dataset-summary-v4.json`，洁净克隆即完整展示。
  - 若要替换质检台内置样例，在项目根目录创建 `samples/` 放入 `.jpg` 与 `samples/index.json`（格式 `{"id": {"label": "显示名", "file": "xx.jpg"}}`）；若要在 `#/datagen` 展示 8 张真实训练缩略图，放入 `samples/showcase/sc_*.jpg` 即可自动加载（均已 gitignore）。
- **（2）Python 直接加载 `BoxInspectNet` 多任务数据集**
  ```python
  import json
  from pathlib import Path
  from torch.utils.data import DataLoader
  from scripts.train_box_inspect import ParcelInspectDataset

  mf = json.loads(Path("data/annotations-v2/training-manifest-v4.json").read_text(encoding="utf-8"))
  train_loader = DataLoader(ParcelInspectDataset(mf["train"], is_train=True), batch_size=48, shuffle=True)
  val_loader = DataLoader(ParcelInspectDataset(mf["val_v4"], is_train=False), batch_size=32)
  # 每个 batch 返回: rgb (B,3,224,224), prior (B,4,224,224), grade (B,), defect_y/defect_known (B,7), hm_targets (B,3,28,28)
  ```
- **（3）命令行一键重建清单、训练双模型与冻结校准**
  ```bash
  conda activate cvbox
  pip install -r requirements-train.txt

  # 构建 8 向去重零泄漏 v4 清单与前端元数据快照
  python scripts/build_manifest_v4.py
  python scripts/export_dataset_summary_v4.py

  # 加载 data/seg-v2-416/data.yaml 训练 YOLO11n-seg v2 并导出 ONNX
  PYTHONPATH=. python scripts/build_seg_v2_dataset.py
  PYTHONPATH=. python scripts/train_seg_v2.py --data data/seg-v2-416/data.yaml --epochs 55 --imgsz 416

  # 加载 training-manifest-v4.json 训练 BoxInspectNet v3（含 3 组消融）并冻结校准评估
  PYTHONPATH=. python scripts/train_box_inspect.py --manifest data/annotations-v2/training-manifest-v4.json --epochs 36 --batch-size 48
  PYTHONPATH=. python scripts/calibrate_and_eval_v2.py --manifest data/annotations-v2/training-manifest-v4.json --version 3.0.0
  ```
- **（4）自定义业务图片加载**：可在前端 `#/datagen` 直接上传 `1–20` 张新照片做 GLM-5.3-Flash 预标，或在 `#/inspect` 人工复核保存后自动回流至 `data/feedback-dataset/` 并导出标准 YOLO/JSON 包。

---

## 仓库目录结构

```text
cvbox/
├── app.py                        # 统一启动入口（默认 SQLite + 127.0.0.1:5004）
├── start.sh / start.cmd          # macOS/Linux 与 Windows 一键启动脚本
├── requirements.txt              # 纯 CPU 运行依赖（推荐 conda 装此文件即可部署）
├── requirements-train.txt        # 训练、导出与离线测试完整依赖
├── .env.example                  # 配置模板（无真实密钥）
├── backend/
│   ├── app.py                    # FastAPI 主路由与 SQLite 档案存储
│   ├── dual_engine.py            # 双引擎纯 CPU ONNX 推理与校准融合核心
│   ├── box_inspect_net.py        # BoxInspectNet（物理光谱先验门控 + Concept-Residual CORAL + 热图）
│   ├── vision_priors.py          # 共享训练/推理确定性裁剪与 4 通道物理光谱先验
│   ├── overlay_renderer.py       # 两档证据浅色半透明覆盖渲染（#FFB9A8 / #A8D8FF / #D9C4FF）
│   ├── parcel_store.py / access.py  # SQLite 默认持久化与角色鉴权（兼容 MySQL DATABASE_URL）
│   ├── data_generation.py        # 纯 CPU v2 预检 + GLM-5.3-Flash v2 四级七类自动标注（限流防 429）
│   └── evaluation.py / grading.py / feedback_reflow.py / ...
├── frontend/
│   ├── login.html                # 独立 Prism 光学琉璃登录页
│   ├── index.html                # 五视图主工作台
│   ├── cvbox.css                 # 亮/暗双主题视觉样式表
│   └── cvbox-app.js              # 原生 JS 交互、Canvas 覆盖渲染与 SVG 图表
├── models/
│   ├── cvbox-seg-v2-416.onnx     # 最优发布分割权重（11.01 MiB）
│   ├── cvbox-inspect-v2-224.onnx # 最优发布分级与专项缺陷权重（7.46 MiB，v3.0）
│   ├── manifest.json             # 权重 SHA-256、类别顺序、预处理与冻结校准参数
│   ├── eval-v2-report.json       # 冻结全量评测与消融结果
│   └── cpu-benchmark.json        # 纯 CPU 暖机延迟基准记录
├── scripts/                      # 数据重标、盲审制图、防泄漏集构建、训练、校准与压测脚本
├── docs/                         # 数据集来源与加载指南 (DATA_GUIDE.md)、元数据快照、盲审审计与前端验收报告
└── tests/                        # 自动化回归测试套件（洁净克隆纯 CPU 可全绿运行）
```

---

## 复现测试与跨平台 CPU 基准压测

```bash
conda activate cvbox

# 运行全量自动化单元测试（零 PyTorch / 零 MySQL 依赖，洁净克隆可运行）
python -m unittest discover -s tests -v

# 在本机 CPU（Apple Silicon 或 Windows/Linux Intel Core i5-1240P）执行 30 次预热 + 200 次端到端压测
python -m scripts.benchmark_cpu --warmup 30 --runs 200 --threads 4
```
