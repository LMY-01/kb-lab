# kb-lab

**个人知识库**：把散落的 PDF / Word / Markdown 喂进去，用自然语言提问，拿到的每个结论都能点开看原文。

全部本地跑（embedding 用 BGE 中文小模型，向量库用 Chroma），不需要 GPU、不需要付费 API；
只有最后的答案生成调一个 OpenAI 兼容端点（默认走本机 magpie 网关）。

```
文档 → 切片 → 向量化 ─┐
              ↓        ├→ RRF 混排 → top-k 上下文 → 大模型 → 答案 + 逐字引用校验
          BM25 索引 ──┘
```

## 为什么不是"上传给 AI 让它答"

那样你会得到两个看不见的问题：**检索没召回的答案它照样编**，**引用的句子可能根本不在原文里**。
这个项目把两件事都做成可测的：

| 指标 | 测什么 | 低了说明 |
|---|---|---|
| `recall@k` | 参考答案的要点词有没有被检索回来 | 检索的锅，改 prompt 救不了 |
| `mrr` | 第一个真正相关的块排第几 | 排序质量的锅 |
| `cite` | 模型引用的 quote 能否在原文**逐字**找到 | 模型在编引用 |
| `correct` / `partial` / `wrong` | 答案要点覆盖度 | 生成与 prompt 的锅 |
| `refuse_ok` | 文档里没有的题会不会老实说没有 | 幻觉控制 |

## 实测结果

语料：77 篇中文 LLM / RAG / 推理优化面试资料（见 `data/SOURCES.md`），切分 1450 块；题目 22 条（18 条有答案 + 4 条资料里没有），LLM 判分，k=5。

| 检索方式 | recall@5 | MRR | 引用命中 | 答对 | 答错 | 拒答正确 | 检索失败 |
|---|---|---|---|---|---|---|---|
| vector（纯语义） | 0.611 | 0.426 | 0.972 | 0.500 | 0.182 | 1.000 | 6 |
| bm25（纯关键词） | 0.778 | 0.500 | 1.000 | 0.682 | 0.091 | 1.000 | 3 |
| **hybrid（加权 RRF）** | **0.778** | **0.548** | **1.000** | **0.727** | **0.045** | **1.000** | **2** |

复现：

```bash
kb eval --mode vector -k 5 --llm-judge
kb eval --mode bm25   -k 5 --llm-judge
kb eval --mode hybrid -k 5 --llm-judge
kb eval-compare --out RESULTS.md
```

四条结论：

1. **混排赢在排序和纠错，不只是召回。** 召回率跟纯 BM25 打平（都是 0.778），但 MRR 0.500→0.548、答对率 68.2%→72.7%、答错率 9.1%→4.5%。混排不是在「多找到」，是在「把对的排前面」。
2. **检索失败的题从 6 条降到 2 条。** 纯语义检索有 6 道题的正确答案压根没进上下文——这时候改 prompt 一点用都没有。归因列就是为了让人别在错误的地方使劲。
3. **这份语料上 BM25 该比向量重，所以权重设成 1:1.5。** 八股文档术语密集、题目用词和原文高度重合，关键词匹配天然占优。纯 1:1 的 RRF 反而不如加权（recall 0.722 vs 0.778）。权重是超参，换语料就得重调——`KBStore(hybrid_weights=...)` 可改。
4. **拒答 4/4 全对，引用 100% 可回溯。** 这两项跟检索方式基本无关，是 prompt 里「资料里没有就填 null」「quote 必须原文逐字复制」的功劳。

> 样本只有 22 题，绝对值不必当真；同一份 qa 集下的横向对比才有参考价值。要更稳的结论，题目得加到 100+ 条。

## 快速开始

```bash
# 一次性：建虚拟环境（用 uv，不需要 sudo）
uv venv ~/venvs/kb-lab --python 3.12
export VIRTUAL_ENV=~/venvs/kb-lab
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e .

# 建索引（把你的资料放进 data/docs/，支持 pdf/docx/md/txt，可递归）
kb build data/docs

# 命令行提问
kb ask "混合检索为什么比单一检索稳？" --mode hybrid -k 5

# 评测：跑同一批题，比三种检索
kb eval --mode vector -k 5
kb eval --mode bm25   -k 5
kb eval --mode hybrid -k 5
kb eval-compare --out results.md

# Web 界面
kb serve --port 5000
```

## 换语料

把文件丢进 `data/docs/`（可以建子目录，递归读取），改 `data/qa.json` 里的题目与参考答案，然后 `kb build --reset`。

`data/qa.json` 里 `negative: true` 的题是**文档里没有答案**的，专门测拒答——这类题最能暴露 RAG 系统是不是在硬编。

## 切片的两个参数

`--size` 是每块的目标字符数，`--overlap` 是相邻块重叠的字符数。

- `size` 太小：一句话被劈断，embedding 语义残缺，recall 掉；
- `size` 太大：一块里塞进多个主题，检索命中了但答案被稀释；
- `overlap` 保证跨块边界的句子不至于两边都看不全。

中文按字符数近似估算（400 字 ≈ 300 token）。改参数后重跑 `kb build --reset` + `kb eval`，指标会告诉你该取多少。

## Additive 设计：为什么有三套检索

- **vector**：BGE 中文向量，语义匹配。「苹果手机多贵」能命中「iPhone 售价」；
- **bm25**：jieba 分词 + Okapi BM25，关键词精确匹配。专有名词、错误码、型号这类向量容易糊的词，它更准；
- **hybrid**：两路各取 20 个候选，用 RRF（倒数排名融合）合并。只吃名次不吃分数，避开两路分数量纲不可比的问题。

## 项目结构

```
src/kb_lab/
├── ingest.py    多格式读取 + 句子边界切片（保留页码，可回溯）
├── store.py     Chroma 向量库 + 手写 BM25 + RRF 融合
├── generate.py  结构化 prompt（answer + evidence）+ 引用原文校验
├── evaluate.py  recall@k / MRR / cite / 判分 + 多次 run 对比表
├── web.py       Flask 单页界面，出处可展开
└── cli.py       build / ask / eval / eval-compare / serve
tests/test_offline.py   离线用例：切片、BM25、JSON 解析、假引用捕获、判分
```

## 已知限制

- 单机单进程，几万块以内够用；再大要换 HNSW 持久化调参或上专用向量服务。
- 判分用要点词覆盖做启发式，遇到同义改写会偏严；需要更准就接 LLM 判分。
- PDF 依赖文本层，扫描件要先 OCR。
- 表格、公式抽取质量一般（pypdf 的限制）。