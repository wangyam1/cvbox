# cvbox v2 — 智能快递纸箱破损、受潮与扁塌分级质检平台

面向物流分拣与质检场景的 **纯 CPU 离线深度学习双引擎** 快递纸箱质检系统。项目以 **ONNX Runtime CPU** 为统一推理后端，零 PyTorch / Ultralytics 部署依赖，架构兼容 **Apple Silicon（M 系列）macOS** 与 **Intel Core i5-1240P 级轻薄本 CPU**（Apple M5 已完成 200 次暖机压测；Intel i5-1240P 实机与 Windows 洁净首启待目标硬件复测验证），内置 **Prism 光学琉璃双主题（亮/暗）五视图 Web 质检台** 与零配置 SQLite 持久化。

---

## 核心创新与技术亮点

针对传统规则型视觉检测「无深度学习分级、未覆盖箱子潮湿与扁塌、破损区域浅色覆盖缺失、可解释性弱」四大痛点，cvbox v2 设计并验证了以下核心架构：

1. **双引擎纯 CPU 协同架构（总权重 18.47 MiB，单文件均 < 50,000,000 B）**
   - **分割引擎 `models/cvbox-seg-v2-416.onnx`（11.01 MiB / 11,546,050 B）**：基于 `YOLO11n-seg` 在多源扩充分割集（986 张训练 / 38 张真实多边形验证）上训练，`416×416` 输入，输出 `{0: parcel, 1: damage}` 像素级实例掩码。
   - **多任务分级与专项缺陷引擎 `models/cvbox-inspect-v2-224.onnx`（7.46 MiB / 7,824,437 B，v2.2）**：基于轻量 `MobileNetV3-Small 1.0`（`BoxInspectNet`），新增 **Avg+Max 双空间池化** 与 **多尺度物理先验直通读出（Prior-Readout）**，在扩充至 **1,484 张**的多源真实训练集（融合 `benchmark-v2` + `damaged-pkg-v2` + `chanllon/corrugated-cardboard-boxes-dataset` 国内快递站实拍 + Openverse/Flickr/Kaggle 经 GLM×Neon 盲审复核的 **26 张真实受潮箱与 37 张阴影/胶带硬负样本**，配合 5 模式物理受潮合成与投射阴影干扰）上训练，同步输出 **4 级有序严重程度概率**、**7 类多标签缺陷概率**、**28×28 空间热图** 与 **代数忠实概念归因**。
   - **验证集冻结校准层 `models/manifest.json`**：仅在验证集（77 张 + 25 张独立受潮验证切片）上拟合 3 特征对数几率 L2 逻辑回归 + 温度缩放、单调 3 切点 CORAL 校准与专项阈值，离线评测与在线服务共用同一冻结判定入口（100% 同口径）。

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

5. **GLM-5.3-Flash × Gemini 4 Neon Medium 盲审数据闭环与防泄漏核验**
   - 全量 852 张唯一图像由 `GLM-5.3-Flash` 升级四级与七类三态（`present / absent / unknown`）重标；对 240 张高优先/争议/疑似受潮/分层抽样样本生成无标签盲审图卡，由 `Gemini 4 Neon Medium` 独立盲审（实测 231 张唯一盲审样本，194 对有效分级样本 `QWK = 0.7074`），成功发现并纠偏 GLM-5.3-Flash 轻度破损高估偏移（全量仅标 2 张 1 级，Neon 盲审子集即找回 21 张 1 级）。
   - **泄漏核验说明**：全部 162 张冻结验证/测试图（val 77 + strict-85 test 85）与训练集精确 SHA-256 交集为 **0**；在 `damaged-pkg-v1` 中隔离了 10 张与冻结集 `dHash ≤ 8` 的近重复样本；对原冻结 `benchmark-v1` 划分内跨 train/test 命中 `dHash ≤ 8` 的 5 对候选图已逐对核验，确认为不同场景/不同箱体导致的 dHash 低位碰撞（例如 3D 渲染箱与实拍箱、白底横箱与蓝桌竖箱）。
   - **标注口径说明**：当前 80 张有效四级测试样本的标签来源为混合口径（`26` 张人工确认 + `34` 张冻结完好 + `17` 张 Neon Medium 独立盲审 + `3` 张 GLM-5.3-Flash v2，另 5 张 `unknown` 已屏蔽），尚未补齐双人独立人工裁决与 Neon 对人工抽样一致性审计（QWK ≥ 0.75 / 专项阳性一致率 ≥ 85%），因此四级正式验收状态仍标为「待双人人工裁决锁定」。

---

## 从零使用 Conda 搭建环境与启动（macOS / Windows 通用）

### 1. 克隆仓库

```bash
git clone https://github.com/wangyam1/cvbox.git
cd cvbox
```

> 仓库仅随代码附带两份最优发布权重 `models/cvbox-seg-v2-416.onnx`（11.01 MiB）、`models/cvbox-inspect-v2-224.onnx`（6.74 MiB）与冻结校准清单 `models/manifest.json`，克隆后无需重新训练即可直接离线推理。原始图片、数据集与私有凭证均不上传仓库。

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

## 实验评测与消融结果（v2.2 冻结模型 · 离线与在线接口 100% 同口径）

全部评测严格在验证集冻结 `models/manifest.json` 后于独立冻结测试集执行，且离线评测与默认 `POST /api/inspections` 上传接口共用完全一致的 `detector.prepare()` 预处理、冻结分割阈值（`0.15`）及二分类/受潮门控（AUC `0.9452` / QWK `0.8350` / Macro-F1 `0.5516`）。详细 JSON 见 [models/eval-v2-report.json](models/eval-v2-report.json) 与 [models/cpu-benchmark.json](models/cpu-benchmark.json)。未过线、样本不足或未在目标实机测试的指标均如实标注「未达标」或「待验证」。

### 1. 验收指标总表

| 评测维度 | 核心指标实测值 | 门槛 / 参考基线 | 状态 |
|---|---|---|---|
| **二分类（strict-85 独立测试，N=85，51 阳 / 34 阴）** | **ROC-AUC = 0.9452**（95% CI `[0.8980, 0.9798]`）<br>PR-AUC = 0.9626，破损 **F1 = 0.9245**（P=0.8909, R=0.9608, Acc=0.9059） | 门槛：AUC ≥ 0.910、F1 ≥ 0.80<br>旧域路由基线：AUC 0.8982 | **达标**（较旧基线 +0.0470） |
| **四级严重程度分级（独立分级测试，N=80，混合标注口径）** | **QWK = 0.8350**，Acc = 0.7125，Macro-F1 = 0.5516（轻度支持数 N=5 < 10；标签含 26 人工 + 34 完好 + 17 Neon + 3 GLM） | 门槛：QWK ≥ 0.60、Macro-F1 ≥ 0.60（每级≥10 且双人人工裁决）<br>旧面积规则：QWK = -0.081 | **未达标 / 待双人人工裁决锁定**（QWK 远超门槛，Macro-F1 受轻度小样本限制） |
| **箱子扁塌 `collapse`（独立真实测试，34 阳 / 51 阴）** | **ROC-AUC = 0.8310**，**F1 = 0.7595**，Recall = 0.8824，Precision = 0.6667 | 门槛：P/R/F1 均 ≥ 0.75（≥20 阳 / ≥40 阴） | **未达标**（Recall/F1 达标，Precision 0.6667 低于 0.75） |
| **箱子潮湿 `wet`（扩充独立真实集 vs 合成压力对照）** | 独立真实集（8 阳 / 106 阴，其中 5 张开源真实受潮独立子集单模型 `RealWetAUC = 0.8583`，综合含 seg 裁剪 `AUC = 0.6757`）；<br>配对 5 模式物理受潮压力测试（34 阳 / 34 阴）：**AUC = 0.7976，P = 1.0000，R = 0.2941** | 门槛：真实集至少 20 阳 / 40 阴 | **待验证**（真实测试阳性样本 8 < 20） |
| **两档浅色覆盖（43 张含框破损 / 137 实例，34 张完好）** | **决议主指标（全实例覆盖图率）**：两档 **1/43（2.33%）**；<br>辅助口径：至少命中 1 实例 **14/43（32.56%）**，按实例命中 **21/137（15.33%，+7 实例）**；<br>**完好图误覆率**：两档 **4/34（11.76%）** vs 仅分割 **1/34（2.94%）** | 门槛：全实例覆盖图率 ≥ 90%、完好误覆率 ≤ 5% | **未达标**（热图回退有效扩增覆盖，但严格全实例率与两档误覆率未过线） |
| **纯 CPU 端到端延迟（默认 4 线程，30 预热 + 200 次）** | Apple M5 实测：**P50 = 69.16 ms，P95 = 112.21 ms**（分割 8.75 ms + 先验 3.83 ms + 分类 2.08 ms + 覆盖 PNG 28.25 ms）；腾讯云 Xeon 8255C 4 vCPU 暖机实测 ~`93–113 ms` | 门槛：Apple M5 与 Intel i5-1240P 均 P95 ≤ 250 ms | **Apple M5 达标；Intel i5-1240P 实机与 Windows 首启「待验证」** |
| **同骨干消融创新验证** | 完整版相对同骨干 RGB 4 分类基线 **QWK +0.1676**（0.6674 → 0.8350）、**二分类 AUC +0.0334**（0.9118 → 0.9452） | 门槛：相对同骨干 RGB 基线 QWK ≥ +0.03 | **达标**（+0.1676，超 5 倍门槛） |

### 2. 同骨干可控消融实验（MobileNetV3-Small 1.0，1,484 张多源训练，相同划分与随机种子）

| 模型配置 | 物理先验融合 | Concept-Residual CORAL | 两档热图覆盖 | 分级 QWK（ΔQWK） | 4 类 Macro-F1 | 分级 Acc | 二分类 AUC | 独立真实受潮 AUC |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `rgb_ce_baseline`（纯 RGB 4 分类 CE） | ✗ | ✗ | ✗ | 0.6674（基准） | **0.6348** | 0.6625 | 0.9118 | 0.8250 |
| `+ prior_ce_ablation`（多尺度物理先验融合 + 先验直通） | ✓ | ✗ | ✗ | 0.7210（+0.0536） | 0.4411 | 0.6000 | 0.8939 | **0.8917** |
| `+ box_inspect_v2_full`（Concept-Residual CORAL） | ✓ | ✓ | ✗ | 0.8017（+0.1343） | 0.4771 | 0.6250 | 0.9329 | 0.8583 |
| **cvbox v2.2 完整双引擎融合 + 两档热图** | ✓ | ✓ | ✓ | **0.8350（+0.1676）** | 0.5516 | **0.7125** | **0.9452** | 0.8583（端到端 0.6757） |

---

## 前端五视图架构与视觉验收

前端采用零构建、零外部 CDN 的原生 HTML/CSS/JS **Prism 光学琉璃双主题** 实现，顶栏固定五个核心视图（系统设置收纳于右上角账号菜单，登录页独立为 `/login`）：

1. **总览 (`#/home`)**：Bento Hero 概览卡、四列核心 KPI 与原生 SVG 分布图。
2. **智能质检台 (`#/inspect`)**：本地上传 / 内置样例、原图与浅色覆盖左右对照画布、透明度滑块与分图层开关、CORAL 四级概率条、潮湿/扁塌专项卡、Concept-Residual 概念归因条及处置方案与人工复核回流。
3. **模型评估 (`#/eval`)**：strict-85 双引擎 vs 旧基线 SVG ROC 曲线、四级混淆矩阵、同骨干消融表、潮湿/扁塌评测与 CPU 延迟基准。
4. **数据与标注 (`#/datagen`)**：GLM-5.3-Flash × Neon Medium 标注审计摘要与纯 CPU v2 ONNX + 低并发防 429 自动预标队列。
5. **质检档案 (`#/archive`)**：多条件检索、浅色覆盖留档详情弹窗、人工复核与 CSV 导出。

经 `gpt-6-luna` 实时浏览器全流程调试与截图，并由 `Gemini 4 Neon Medium` 独立审图出具完整验收报告（最终结论 **PASS**，0 控制台报错、0 HTTP 4xx/5xx），详见 [docs/FRONTEND_VISUAL_REPORT.md](docs/FRONTEND_VISUAL_REPORT.md)。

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
│   ├── cvbox-inspect-v2-224.onnx # 最优发布分级与专项缺陷权重（6.74 MiB）
│   ├── manifest.json             # 权重 SHA-256、类别顺序、预处理与冻结校准参数
│   ├── eval-v2-report.json       # 冻结全量评测与消融结果
│   └── cpu-benchmark.json        # 纯 CPU 暖机延迟基准记录
├── scripts/                      # 数据重标、盲审制图、防泄漏集构建、训练、校准与压测脚本
├── docs/                         # 标注审计报告、前端视觉验收报告与调研文档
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
