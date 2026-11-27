# A 题交付说明（2027 校赛模拟赛 · 单发多收雷达）

本目录是论文的**全部可复现产物**。原始题目、附件与建模交接稿在上级目录 `D:\数学建模` 中，未做任何改动。

## 一、交付物

| 文件 | 说明 |
|---|---|
| `完整论文-EN.pdf` | 英文正式稿，**25 页**（含承诺书页、摘要页、目录、正文、参考文献） |
| `完整论文-EN/` | 英文 LaTeX 源码工程（`main.tex` + 9 个分节 + `figures/` + `references.bib`） |
| `完整论文-CN.pdf` | 中文对照稿，**22 页**，与英文同结构、同数据、同结论 |
| `完整论文-CN/` | 中文 LaTeX 源码工程 |
| `附录-AI使用报告.pdf` | AI 使用报告 + 图表状态表（中英双语，按赛题不计入 25 页） |
| `让gpt做的事.md` | 需要 GPT 完成的 7 张英文图重绘（含尺寸/字号/文件名字）与 3 项建议实验 |
| `模板-校赛2027/` | 由 `2027年校赛论文模板.docx` 重建的 LaTeX 模板（承诺书页 + MCM 摘要页 + 目录） |

## 二、重新编译

先让 poppler 进入 PATH（`latex_paper.py` 校验 PDF 时需要 `pdftoppm`/`pdfimages`）：

```powershell
$env:PATH = "D:\tools\poppler\poppler-24.08.0\Library\bin;" + $env:PATH
$py = "C:\Users\lenovo\.dsh\skills\math-modeling\tools\latex\scripts\latex_paper.py"

# 英文
python $py build  "D:\数学建模\A题论文\完整论文-EN\main.tex" --engine xelatex --publish "D:\数学建模\A题论文\完整论文-EN.pdf" --overwrite
python $py validate "D:\数学建模\A题论文\完整论文-EN\main.tex" --pdf "D:\数学建模\A题论文\完整论文-EN.pdf" --contest mcm-icm --quality-checks --questions q1 q2 q3 --min-image-dpi 300 --max-pages 25

# 中文
python $py build  "D:\数学建模\A题论文\完整论文-CN\main.tex" --engine xelatex --publish "D:\数学建模\A题论文\完整论文-CN.pdf" --overwrite
python $py validate "D:\数学建模\A题论文\完整论文-CN\main.tex" --pdf "D:\数学建模\A题论文\完整论文-CN.pdf" --contest mcm-icm --quality-checks --questions q1 q2 q3 --min-image-dpi 300 --max-pages 25
```

## 三、当前状态

- 英文稿 25 页、中文稿 22 页，两次 `validate` 均 `"passed": true`、`issues` 为空。
- 8 幅图、7 张表、30 个编号公式、15 篇参考文献（全部经 Crossref 元数据核验并带 DOI）。
- 三个子问题各有专属图表（`fig:q1-*` / `fig:q2-*` / `fig:q3-*`），编号与正文引用连续。
- **已知待办**：7 张数据图目前是小组原始中文标注版本，按 0.70 倍正文宽插入后图内文字偏小；英文
  重绘清单与规格见 `让gpt做的事.md`。正文图注中已注明这一点，重绘后无需改正文。

## 四、正文结构

英文稿依次为：承诺书页 → MCM 摘要页（含 T1–T4 / F1–F4 官方栏目）→ 目录 → 1 问题背景与重述
（含 Our Work、总体流程图、阵列几何图）→ 2 模型假设与符号 → 3 数据与信号模型 → 4 问题一
（通道校准 / 直射波抑制 / 测距）→ 5 问题二（距离增益 / 剖面成像 / 墙线）→ 6 问题三
（墙体三维 / 金属目标 / 晚到响应）→ 7 验证与灵敏度 → 8 优缺点 → 9 结论 → 参考文献。

各部分实际起始页见 PDF 第 2 页的目录（目录含页码，且与页脚「第 n 页 / 共 24 页」一致）。
中文稿结构完全相同，仅语言与图注为中文。
