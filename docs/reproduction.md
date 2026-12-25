# 复现实验

[项目首页](../README.md) · [算法与结果](correlation-fusion.md) · [实验配置](../experiments/correlation-fusion.json)

命令均从仓库根目录执行。只想看算法如何改变排名，执行第一节即可。真实检索需要模型和索引，跑完整评测还需要官方题库与评分脚本。

## 1. 在 CPU 上回放第 42 题

Python 3.12 和 NumPy 即可。建议使用独立虚拟环境。

```bash
python -m pip install -r requirements.txt
python scripts/demo.py
python scripts/demo.py --strength 0.70 --json
python -m unittest discover -s tests -v
```

[样例文件](../examples/nr42.json)包含全库的两项方差与协方差、396 个视觉候选的原始分数和全额校正分数，以及文本前 200 的页名顺序。不含财报正文、模型向量、答案或标注页清单。程序根据统计量重算 ρ，在候选上恢复指定强度的分数，再调用与真实检索相同的名次融合函数。

**为什么 396 页足够？** 对同一页面，校正分数是 λ 的一次函数。导出时把 [0, 1.5] 分成 32 段，每段取中点的前 200 页作为参照。如果一页在区间两端都严格落后于这同一批 200 页，它在整个区间内都不可能进入前 200。保留各段未被排除的页面并集，边界同分保留。统计量始终使用全部 96,549 页。

使用 `--strength` 可在 [0, 1.5] 内指定固定值。默认 ρ 约为 0.5170、λ 约为 0.6762。模型依赖缺失时，测试仅运行核心排序及样例检查。完整依赖装好后同一命令会额外执行编码器、分片、续跑和评测检查，测试本身不需要 GPU 或财报。

## 2. 准备全库环境

全库流程在 Windows x64、CPython 3.12、AMD Radeon RX 7900 XT、PyTorch 2.9.1 + ROCm 7.2.1 上实测。使用 Poppler 26.11.0 的 `pdftoppm`，需要将它加入 PATH。以下完整环境命令使用 PowerShell。硬件依赖文件针对该平台，其他平台没有做过全库数字复现。

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-colqwen2-amd.txt
& $python -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
pdftoppm -v
```

实测视觉索引 17.20 GiB，文本索引 379.28 MiB。还需为语料、权重、渲染文件和得分缓存留出空间。首次建库在上述机器上视觉编码约 6 小时 25 分钟，文本约 1 小时 6 分钟。运行时间会受显卡、文件缓存和磁盘速度影响。

### 数据和模型快照

| 输入 | 固定版本 | 本地目录 |
| --- | --- | --- |
| [FinMRAGBench 题库与评测器](https://github.com/sqyangit/FinMRAGBench/tree/4a474ce46014b03467ae3f9efbfacc4593092967) | `4a474ce` | `references/FinMRAGBench/` |
| [原始财报 PDF](https://huggingface.co/datasets/sqyang/FinMRAGBench-Corpus/tree/8f5c8cf7b972ce271d259e45488a1d208d503cf9) | `8f5c8cf` | `data/raw/finmragbench/pdf/` |
| [ColQwen2 v1.0 HF](https://huggingface.co/vidore/colqwen2-v1.0-hf/tree/ddc07d2317c80f75fc742b7362ee9ad1912908f9) | `ddc07d2` | `models/colqwen2-v1.0-hf/` |
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) | `97b0c61` | `models/Qwen3-Embedding-0.6B/` |

需要 Git 和依赖中的 `hf` 命令。下面的命令适用于空目录。已有相同快照时可跳过对应步骤。题库、财报和权重由各自的来源提供，使用前请查看原项目和模型说明。

```powershell
git clone --no-checkout https://github.com/sqyangit/FinMRAGBench.git references/FinMRAGBench
git -C references/FinMRAGBench -c core.autocrlf=false checkout --detach 4a474ce46014b03467ae3f9efbfacc4593092967

$hf = '.\.venv\Scripts\hf.exe'
& $hf download sqyang/FinMRAGBench-Corpus --repo-type dataset --revision 8f5c8cf7b972ce271d259e45488a1d208d503cf9 --include "pdf/*" --local-dir data/raw/finmragbench
& $hf download vidore/colqwen2-v1.0-hf --revision ddc07d2317c80f75fc742b7362ee9ad1912908f9 --local-dir models/colqwen2-v1.0-hf --include "*.json" "model.safetensors"
& $hf download Qwen/Qwen3-Embedding-0.6B --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --local-dir models/Qwen3-Embedding-0.6B --include "*.json" "merges.txt" "model.safetensors"
```

## 3. 生成页面清单，构建并校验索引

```powershell
& $python -B -u scripts/prepare_pages.py
& $python -B -u scripts/build_colqwen2.py --batch 4
& $python -B scripts/check_colqwen2.py
& $python -B -u scripts/build_text.py
& $python -B scripts/check_text.py
```

- [逐页准备](../scripts/prepare_pages.py)从 PDF 文件名、大小、SHA-256 和实际页数生成本地清单，并核对 723 份报告的快照摘要。按 PDF 物理页从 1 起算。使用 pypdfium2 5.13.0 提取整页文字，保留空文本页的图像入口。
- [视觉索引](../scripts/build_colqwen2.py)按 200 dpi 渲染，每批 4 页，保存每页 128 维 BF16 向量序列。当前索引每页 747 个向量。Windows 上启用适配 AMD 的图像投影计算。
- [文本索引](../scripts/build_text.py)对 96,494 页非空文本编码，取最后一个有效词元，转 FP32 做 L2 归一化，每页一个 1,024 维向量。

索引保存在 `data/indexes/`。如需暂停，在对应索引目录创建空文件 `STOP`，等待当前报告或分片写完。移走 `STOP` 后重复原命令即可校验并续跑。不要在已有分片中混入其他批量、模型版本或处理参数。

## 4. 检索一个原始问题

```powershell
& $python -B -u scripts/search_correlation.py "In which fiscal year did Tesla incur the highest interest expense between 2020 and 2023, and what was that expense?"
```

[单题入口](../scripts/search_correlation.py)重新编码原问，依次加载两路模型以控制显存占用。两路各自全库检索，互不筛页。标准输出为 JSON，另加 `--save data/runs/example.json` 可以保存到一个新文件。`pdf_page` 是 PDF 阅读器的原始页序，某路名次为 `null` 表示没进入该路前 200。

单题检索包含模型载入、分片检查和全库扫描。在上述机器上，本次第 42 题实测约 55 秒，峰值显存分配约 4.22 GiB。前十页序、分数与离线样例一致。这是一次本地运行记录，不能当作线上响应时间。

## 5. 复现 887 题的批量评测

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
& $python -B -u scripts/run_colqwen2.py
& $python -B -u scripts/evaluate_colqwen2.py
& $python -B -u scripts/run_text.py
& $python -B -u scripts/evaluate_fusion.py
& $python -B -u scripts/score_visual_center.py
& $python -B -u scripts/run_correlation_fusion.py
& $python -B -u scripts/evaluate_correlation_fusion.py
```

1. `run_colqwen2.py` 与 `evaluate_colqwen2.py` 生成原始 FP32 MaxSim 全库得分、前 200 和单路基线。
2. `run_text.py` 与 `evaluate_fusion.py` 生成文本全库内积、文本前 200 和未校正的等权 RRF 对照。
3. `score_visual_center.py` 逐报告计算原始与全额校正端点。正式评分只用全部有效词元的两组分数。
4. [批量回放](../scripts/run_correlation_fusion.py)用 FP64 在两个端点之间计算任意 λ 对应的分数。每 32 题保存一片，按来源与参数摘要续跑。先写入预测，再由[评测脚本](../scripts/evaluate_correlation_fusion.py)读取标注，按 `(task, id)` 对齐并调用官方 `eval_search2`。

### 本地输出

结果目录为 `data/runs/correlation-fusion/`。仓库仅收录无逐题标注的[汇总 CSV](results.csv)。

| 输出 | 内容 |
| --- | --- |
| `predictions.jsonl` | 每题的 ρ、λ、两路前 200 和融合前十，不含答案或标注 |
| `catalog.npz`、`parts/` | 每种设置的页序和分数，索引 −1 为填充位 |
| `summary.csv`、`paired.csv` | 25 组设置的任务得分、成对增减与分组区间 |
| `per_query.csv`、`nr_review.csv` | 带标注的逐题诊断，含新增、遗漏和被挤出的证据页 |
| `retrieval.json`、`evaluation.json` | 输入与代码摘要、执行参数、时间及验证结果 |

可选的补充检查如下。第一条固定视觉排名，逐题重新编码文本，核对批量变化。第二条从全库缓存重新导出示例。两条都需要先完成批量回放。

```powershell
& $python -B -u scripts/check_correlation_text.py
& $python -B scripts/demo.py --export data/runs/nr42-rebuilt.json
& $python -B -m unittest discover -s tests -v
```

本次逐题重编码使 28 道 NR 的融合前十集合变化，但 213 题的召回逐题一致。五类等权平均由 58.70% 变为 58.49%。使用不同硬件、编码批量或库版本时，请先检查单路基线和临界名次，再比较算法。
