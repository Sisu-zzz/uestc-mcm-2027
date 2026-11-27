# 让 GPT 做的事（英文版论文配套）

本文件只列"论文已经写成、但还缺一件东西"的活。每一条都写清：要什么、放在哪、文件叫什么、验收标准是什么。
**改完直接覆盖 `A题论文/完整论文-EN/figures/` 下的同名文件，再重跑一次编译即可，正文不用改。**

重编译命令（在 `D:\数学建模\A题论文` 下）：

```powershell
$env:PATH = "D:\tools\poppler\poppler-24.08.0\Library\bin;" + $env:PATH
python "C:\Users\lenovo\.dsh\skills\math-modeling\tools\latex\scripts\latex_paper.py" build "D:\数学建模\A题论文\完整论文-EN\main.tex" --engine xelatex --publish "D:\数学建模\A题论文\完整论文-EN.pdf" --overwrite
python "C:\Users\lenovo\.dsh\skills\math-modeling\tools\latex\scripts\latex_paper.py" validate "D:\数学建模\A题论文\完整论文-EN\main.tex" --pdf "D:\数学建模\A题论文\完整论文-EN.pdf" --contest mcm-icm --quality-checks --questions q1 q2 q3 --min-image-dpi 300 --max-pages 25
```

---

## A. 必须做：7 张数据图的英文重绘

> **最重要的一条**：现在论文里的图是按 **0.70 倍正文宽（约 4.6 in）** 插入的，而原始图是在远大于
> 4.6 in 的画布上画的，因此缩到正文里以后**图内文字偏小、几乎不可读**。重绘时请**直接在 4.6 in 宽
> 的画布上排版**（`figsize=(4.6, h)`，`dpi=600`），并把字号设为最终尺寸下的 8–10 pt；不要在大画布
> 上画完再整体缩小。这是本次重绘唯一必须改变的物理量。

**统一要求（全部 7 张都要遵守）**

| 项 | 要求 |
|---|---|
| 语言 | 全部英文；不得残留任何中文字符（含图例、刻度、色标、注释、子图标题） |
| 字体 | Times New Roman 或 Arial；刻度 8–9 pt，轴标题 9–10 pt，图例 8–9 pt，子图标题 9 pt 粗体 |
| 尺寸 | 导出宽度 **4.3 in**（对应论文 `width=0.66\textwidth`），高度按原图长宽比 |
| 分辨率 | PNG，**≥ 300 dpi**（导出时 `dpi=600` 更稳） |
| 配色 | 与现在一致即可（蓝绿 + 砖红 + 灰）；不要用仅靠红绿区分的数据系列 |
| 文件名 | **必须与下面完全一致**，直接覆盖 `完整论文-EN/figures/` 里的同名文件 |
| 数据 | **不得改数值**。只能改文字、字号、图例位置。所有数值以现在图为唯一来源 |

### 1. `fig_q1_calibration.png`（论文图 3，第 4.3 节）

六个子图 2 行 × 3 列。上排标题 `(a) Before equalisation`…，或用总标题也行：

- 行标签：`Before` / `After`
- 列标题：`Time domain (real part)` / `Amplitude spectrum` / `Phase difference`
- y 轴：`Relative peak value`、`Relative amplitude (dB)`、`Phase vs. reference (deg)`
- x 轴：`Time after geometric delay (ns)`、`Radio frequency (GHz)`、`Radio frequency (GHz)`
- 图例：`Reference R4-E5`、`R3-E2`、`R8-E1`
- 阴影带注释：`Working band`
- 子图标题若保留，用 `Calibration before` / `Calibration after`，不要用"校正前/后"

### 2. `fig_q1_suppression.png`（论文图 4，第 4.4 节）

- 左图标题：`Reference channel, 48 cm plate`
- 左图图例：`Before removal`、`After removal`、`Direct window`、`Front-surface window`
- 左图 y 轴：`Relative direct-peak amplitude (dB)`；x 轴：`Time relative to empty-field direct peak (ns)`
- 右图标题：`Energy change, 20 measured groups`
- 右图 y 轴：`After/before (dB)`；x 轴：`Group index (left: wall, right: metal plate)`
- 右图图例：`Direct window`、`Front-surface window`

### 3. `fig_q2_section.png`（论文图 5，第 5.5 节）

四幅同色标剖面图：

- 子图标题依次：`11 held-out positions, no gain`、`11 held-out positions, range gain only`、
  `11 held-out positions, full enhancement`、`33 positions, full enhancement`
- 轴：x `Scan direction x (cm)`，y `Air-equivalent depth y (cm)`
- 色标：`Relative amplitude (dB)`，范围 −35 ~ 0，**四幅共用一个色标**（现在是共用的，保持不变）

### 4. `fig_q2_wall_evidence.png`（论文图 6，第 5.6 节）

- 左图标题：`Wall position vs. survey reference`
- 左图图例：`Front wall A, supported`、`Back wall B, supported`、`Survey, front surface`
- 左图 y 轴：`Depth y (cm)`；x 轴：`Scan direction x (cm)`
- 右图标题：`Coherent amplitude along the scan`
- 右图 y 轴：`Coherent amplitude (dB)`；x 轴：`Transmitter position x (cm)`
- 右图图例：`Front wall A`、`Back wall B`、`Competing reflection near 165 cm`

### 5. `fig_q3_wall3d.png`（论文图 7，第 6.2 节）

- 左：三维散点。轴 `x (cm)`、`y (cm)`、`z (cm)`；标题 `Jointly supported wall patches`
- 右：两张 (x,z) 可见性图，标题 `Front wall A`、`Back wall B`；轴 `Horizontal x (cm)`、`Height z (cm)`
- 图例：`Supported by both halves`（深色）、`Supported by one half`（灰色）
- 总标题可写：`Dark: visible to both splits; grey: visible to one split`

### 6. `fig_q3_metal3d.png`（论文图 8，第 6.3 节）

- 左：三维体（> −12 dB），轴 `x (cm)`、`y (cm)`、`z (cm)`，标题 `All 27 positions (above -12 dB)`
- 中：俯视投影，轴 `Horizontal x (cm)`、`Depth y (cm)`，标题 `Top view, 9 held-out positions`；
  三处标注改为 `Shovel`、`Column`、`Unattributed late response`
- 右：垂向响应，x 轴 `Height z (cm)`，y 轴 `Peak along vertical (dB)`，
  图例 `Shovel`、`Column`、`Late response`、`Ideal point response`

---

## B. 建议补做：能明显加分的图（论文已留位置，只需补图并加两行文字）

### B1. 距测距理论极限有多远（对应第 7.2 节"误差预算"）

- **做什么**：对 20 个留出组，以各组相关峰处的实测信噪比为横轴，实测垂距误差为纵轴作散点；同图叠加
  Cramér–Rao 下界的理论曲线 $\sigma_d=\dfrac{c}{2\cdot 2\pi B\sqrt{2\,\mathrm{SNR}}}$（按本文
  $B=1.4$ GHz、相位细化有效带宽折算）。
- **为什么值得做**：现在第 7.2 节只有一句"噪声不是限制因素"，一张图能把这句话变成证据，并把"0.325 cm
  距理论极限还有 1 个数量级"讲清楚——这是评委最容易认可的"严谨性信号"。
- **数据来源**：`整理版/问题一/结果/held_out_ranges.csv`、`prediction_intervals.csv`、
  `calibration_validation.csv`（信噪比可由相关峰与其邻域噪声估计，若表中没有 SNR 列，请从
  `figures/*.npz` 或 `representative.npz` 里重算）。
- **产出**：`fig_q1_crlb.png`（英文标注，4.3 in 宽）。给我后我在 7.2 节插一段 2 句话的说明。

### B2. 孔径系数与相干权重的二维扫描热图（对应第 5.3、7.3 节）

- **做什么**：用 22 个建模阵位，横轴 8 种孔径宽度 $\alpha$、纵轴 4 种相干权重指数，颜色为后墙
  对比度 $D_{B/R}$；叠加一条"前墙可见列 ≥ 80%"的可行域边界。
- **为什么值得做**：正文现在说"32 组比较后取 $\alpha=0.25$"，但没有把"为什么不是更宽/更窄"可视化。
  热图能直接展示可行域的边界，也是灵敏度分析最标准的呈现方式。
- **数据来源**：`整理版/问题二/结果/beam_selection.csv`（32 项参数对照）、`image_metrics.csv`、
  `二维留出与删段.csv`。
- **产出**：`fig_q2_sweep.png`。

### B3. 三种误差的对照条带（可选，若时间紧可跳过）

- **做什么**：把"一个采样点 3.75 cm / 名义分辨率 10.71 cm / 实测 MAE 0.325 cm / 组间散布 1.05 cm"
  画成横向对数刻度条带图。
- **为什么值得做**：第 3.3、7.2 节反复强调这三个量不是一回事，一张条带图可以一次性讲清，且几乎零成本。
- **产出**：`fig_q1_resolution.png`。

---

## C. 建议补做的实验（不改论文结构，只加数据与一句话）

| 编号 | 实验 | 为什么做 | 需要的输出 | 预期放入 |
|---|---|---|---|---|
| C1 | **多行孔径融合**：把第 2 行的剖面成像扩展为 2–3 行联合反投影，比较后墙对比度 | 现在 9.97 dB 只用了 8 副天线；若多行能再提 1–2 dB，是"方法可扩展"的直接证据 | `csv`：行组合 × 对比度；`fig_q2_multirow.png` | 5.5 节末 + 7.3 节 |
| C2 | **空场模板库的时间稳定性**：按采集时刻排序，逐包给出直达残余 | 支撑假设 A5（背景重复），也是"换批次是否要重标定"的答案 | `csv` + 折线图 | 7.3 节 |
| C3 | **墙厚可估计性**：对前墙做 10.5 cm 已知厚度的正演，检验当前带宽能否分辨前后表面 | 现在只能写"条带宽度不代表墙厚"，用实验把这句话量化会更有说服力 | `csv`：带宽 vs 可分性 | 5.6 节末 |
| C4 | **金属目标尺寸敏感性**：把理想点换成有限尺寸平板，检查 (96.1, 79.3, 45.3) 这类坐标会漂多少 | 支撑"高度是散射中心而非物体尺寸"的结论 | `csv` | 6.3 节"高度的含义" |

---

## D. 待办：代码附录（可选）

题面允许代码附录单独成册且不计页数。若需要，按下面顺序生成一个 `代码附录-EN.pdf`：

1. 从 `整理版/问题一/代码/`、`问题二/代码/`、`问题三/代码/` 取**冻结版**源码（不要用改动过的副本）。
2. 每个文件一页，页眉写文件路径与 SHA-256 前 8 位。
3. 顺序：`capture.py` → `refinement.py` → `estimators.py` → `evaluate.py` → `predict.py` →
   `run_all.py` → `profiles.py` → `scores.py` → `wall_contrast.py` → `volume.py` → `walls.py` →
   `metal.py` → `scene.py` → `late_paths.py`。
4. 附录开头放一页"复现命令"，内容取自 `整理版/先读我.md` 的三条命令。

---

## E. 验收清单（做完 A 节后自查）

- [ ] 7 张图全部为英文，无中文字符（含色标、图例、注释）
- [ ] 文件名与本文档一致，已覆盖 `完整论文-EN/figures/`
- [ ] 编译后 PDF 仍为 25 页（若超出 1 页，把图宽从 0.66 调到 0.62）
- [ ] `validate` 命令返回 `"passed": true`，且 `issues` 为空
- [ ] 每张图的数值与正文一致（抽查：32.62 dB、9.97 dB、205.0 cm、45.3 cm）
