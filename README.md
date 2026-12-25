# 财报图文检索 · MaxSim 校正与双路融合

跨公司、跨财年的财务问题往往要查几份年报。**如果只能给模型 10 页，能否把计算需要的证据找齐？**

这个项目研究多模态 RAG 的页面检索。用 ColQwen2 检索财报原页图像，按问题调整 MaxSim 分数的校正强度，再与 Qwen3-Embedding-0.6B 的整页文本排名融合。在 [FinMRAGBench](https://aclanthology.org/2026.findings-acl.187/) 的 **723 份年报、96,549 页**上，数值推理 Recall@10 达到 **60.88%**，213 题中有 **75 题**找齐全部标注页。

[核心算法](scripts/correlation_retrieval.py) · [五类任务与消融](docs/correlation-fusion.md) · [全库复现](docs/reproduction.md) · [25 组实验数据](docs/results.csv)

## 先看一道题

> 特斯拉在 2020 至 2023 财年中，哪一年的利息费用最高？金额是多少？

![FinMRAGBench 数值推理第 42 题的四页证据。原始视觉命中 0 页，校正视觉 2 页，文本 1 页，融合后四页分别排第 4、2、1、7。](docs/nr42.png)

2023 年报第 51 页在视觉分支排第 25，在文本分支排第 13。两路单独取前十都会漏掉它。融合后，这一页升到第 7，四年的证据才齐全。

## 快速体验

使用 Python 3.12。在仓库根目录运行以下命令即可回放上面的例子，只需要 NumPy。

```bash
python -m pip install -r requirements.txt
python scripts/demo.py
```

[样例](examples/nr42.json)保存了全库分数统计量、必要的视觉候选分数和文本名次。程序现场计算相关系数、校正强度和前十页序，无需下载模型或财报。默认输出 `rho = 0.5170`、`lambda = 0.6762`，第一名是 `TSLA_10K_2022.pdf` 第 49 页。

```bash
python scripts/demo.py --strength 0       # 关闭校正
python scripts/demo.py --strength 0.70    # 固定强度对照
python scripts/demo.py --json             # 查看报告路径、原始页码及两路名次
python -m unittest discover -s tests      # 未安装模型依赖时跳过编码器测试
```

要检索自己的问题，请按[完整复现指南](docs/reproduction.md)准备本地索引，再运行 [search_correlation.py](scripts/search_correlation.py)。回放示例和真实模型检索共用排序代码。

## 方法

1. **分开看局部峰值与全页响应。** 原始 MaxSim 为每个查询词元取最高相似度，再求和得到 $A_p$。同时把每个词元在页面内的平均相似度相加，得到 $B_p$。
2. **按题校正。** 对同一道题，在全库页面上计算 $A$ 与 $B$ 的 Pearson 相关系数。相关性越高，保留的整体响应越多。每题的所有页面共用一个系数。
3. **融合两路证据。** 视觉校正后取全库前 200 页，文本独立取前 200 页。按两路对数名次等权相加，缺席的一路贡献为零。最后保留 10 个不同的 PDF 原页。

$$
\rho_q=\operatorname{corr}_p(A_p,B_p),\qquad
\lambda_q=\operatorname{clip}\big(1.4(1-\rho_q),0,1.5\big),\qquad
S(q,p)=A_p-\lambda_q B_p
$$

动态变化的是视觉校正强度 $\lambda_q$。图文权重始终各占 50%。

## 全库目标

以数值推理（NR）为主，区分视觉校正和文本检索各自的贡献。下表均使用同一批原始问题、相同的模型及 10 页预算。每行的视觉单路与融合共用该行的视觉候选，文本分支始终固定。

| 视觉评分 | 视觉 Recall@10 | 加文本后 Recall@10 | 融合找齐题数 |
| --- | ---: | ---: | ---: |
| 原始 MaxSim | 35.37% | 54.77% | 69 / 213 |
| 全额扣除，λ = 1 | 44.13% | 60.92% | 77 / 213 |
| 固定强度，λ = 0.70 | 46.71% | **61.97%** | **77 / 213** |
| 按相关系数校正 | **47.10%** | 60.88% | 75 / 213 |

文本单路为 48.08%，找齐 58 题。加入文本后，相关系数方案比视觉单路多找齐 28 题。**固定 0.70 在完整 NR 上得分更高**，两种方案在公司不重叠的 106 道复核题上均为 62.11%。目前的证据支持保留文本分支，动态校正相对固定值的优势仍需独立数据验证。

## 评测口径

- **Recall@10** 衡量每题前十命中的不同标注页占比，再对题目取平均。**找齐**要求全部标注页都进入前十。
- 使用 887 道题的五类任务，覆盖全部 96,549 页。55 个无文本页保留视觉入口。关闭公司和年份过滤、关键词改写及粗到细筛页（C2F）。
- 这些题目参与过前期探索。项目已用[官方评测函数](https://github.com/sqyangit/FinMRAGBench/blob/4a474ce46014b03467ae3f9efbfacc4593092967/FinMRAGAgent/utils/overall_evaluator.py)交叉核对页面检索结果。尚未评测生成答案的准确率。

数据与模型来自 [FinMRAGBench](https://github.com/sqyangit/FinMRAGBench)、[财报语料](https://huggingface.co/datasets/sqyang/FinMRAGBench-Corpus)、[ColQwen2](https://huggingface.co/vidore/colqwen2-v1.0-hf) 和 [Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)。[版本与运行条件](docs/reproduction.md)列出了复现实验所用的快照。
