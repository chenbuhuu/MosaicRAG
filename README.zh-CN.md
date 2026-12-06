# MosaicRAG

[English](README.md) · **简体中文**

*面向检索增强生成的多感知推理，在不完善的多源证据下构建答案*

**本文已被 AAAI 2027 录用。**

MosaicRAG 根据一组已检索文档回答问题。即使证据不完整、存在歧义或相互冲突，它也会追踪候选答案的来源，再判断应返回一个答案、多个答案，还是在证据不足时拒答。

![MosaicRAG 的证据准备、原文验证和跨来源推理流程](assets/mosaicrag-overview.png)

*方法总览，取自论文正文图 2。*

## 方法

1. **Mosaic Preparing（证据准备）**识别查询目标、实体和关系。局部路径抽取句子级三元组，从实体、关系、目标和原问题四个视角召回证据，再构建 claim。全局路径从整篇文档抽取与查询相关的三元组。两路分别生成带来源的候选答案。
2. **Mosaic Filter（候选验证）**在同一文档内对候选去重，并对照原文和查询目标验证候选答案。
3. **MosaicMind Reasoning（答案推理）**比较通过验证的候选及其跨来源证据，结合原文生成最终答案。候选集为空时，使用面向原文的专用提示生成答案。

## 快速开始

需要 Python 3.10–3.12 和 OpenAI-compatible 模型服务。在仓库根目录执行以下命令。

```bash
python -m pip install -e .
python -m spacy download en_core_web_lg
cp -n config/experiment.env.example .env
```

下载 [RAMDocs_test.jsonl](https://huggingface.co/datasets/HanNight/RAMDocs/blob/main/RAMDocs_test.jsonl) 到 `data/RAMDocs_test.jsonl`。在 `.env` 中配置 `API_BASE_URL`、`API_MODEL_NAME`，并填写 `API_KEY` 或 `API_KEY_FILE`。模型服务可以部署在本地或远端。向量计算在本地执行，默认使用 `BAAI/bge-base-en-v1.5`，也可以通过 `EMBEDDING_MODEL` 指定本地模型目录。

先运行 5 条样本检查配置。省略 `--case_num` 时，使用 `.env` 中设定的样本数，默认处理全部输入。

```bash
python -m mosaicrag --env_file .env --case_num 5
```

## 数据集

论文使用的三个数据集共包含 1,958 条查询。

| 数据集 | `--dataset_name` | 查询数 | 每题平均文档数 | 每题文档数范围 | 数据文件 |
| --- | --- | ---: | ---: | ---: | --- |
| RAMDocs | `ramdocs` | 500 | 5.532 | 1–12 | [RAMDocs_test.jsonl](https://huggingface.co/datasets/HanNight/RAMDocs/blob/main/RAMDocs_test.jsonl) |
| Conflicts | `conflicts` | 458 | 9.197 | 5–20 | [conflicts.jsonl](https://github.com/google-research-datasets/rag_conflicts/blob/main/conflicts.jsonl) |
| AmbigDocs | `ambigdocs` | 1,000 | 2.461 | 2–8 | [完整 test.json](https://huggingface.co/datasets/yoonsanglee/AmbigDocs/blob/main/test.json) |

三个数据集的问句字段均为 `question`。

| 数据集 | 证据正文 |
| --- | --- |
| RAMDocs | `documents[*].text` |
| Conflicts | `search_results[*].short_text`，为空时读取 `snippet` |
| AmbigDocs | `documents[*].text` |

### 运行其他数据集

运行 Conflicts 时，使用已下载的数据文件，并指定 `--dataset_name conflicts --data_path data/conflicts.jsonl --output_dir outputs/conflicts`。

运行 AmbigDocs 时，先将完整测试集保存为 `data/ambigdocs_test.json`。准备脚本提取实验所用的 1,000 条记录，具体样本见[随机采样 ID 清单](data/AmbigDocs_sample_ids.txt)。

```bash
python scripts/prepare_ambigdocs.py \
  --data_path data/ambigdocs_test.json \
  --output_path data/ambigdocs_1000.jsonl

python -m mosaicrag --env_file .env \
  --dataset_name ambigdocs \
  --data_path data/ambigdocs_1000.jsonl \
  --output_dir outputs/ambigdocs
```

## 运行与输出

包括 section 和 document 三元组抽取在内，所有 LLM 阶段均使用 `API_BASE_URL` 上的 `API_MODEL_NAME`。[配置模板](config/experiment.env.example)将每题的候选生成和验证设为最多并发 8 个请求。

首次运行会在 `cache/<模型名>-<指纹>/` 下写入 `<数据集>_triple.json` 和 `<数据集>_doc_triple.json`。指纹由完整模型名和 API 端点计算。模型、端点与输入文档相同时，可以复用这些缓存。设置 `--cache_read_only true` 可在推理前检查当前模型和端点的缓存是否完整覆盖输入。

| 输出 | 内容 |
| --- | --- |
| `artifacts.jsonl` | 查询分析、三元组、claim、候选、验证结果和最终答案 |
| `predictions.jsonl` | 每条已完成查询的预测记录 |
| `config.json` | 本次运行实际使用的配置 |

## 论文结果

下表列出论文正文表 1 中 MosaicRAG 的结果。各单元格为严格准确率 / 宽松准确率（%），平均值按同一模型下的三个数据集计算。

| 基座模型 | RAMDocs | Conflicts | AmbigDocs | 平均值 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 31.4 / 61.8 | 38.4 / 38.4 | 37.6 / 73.3 | 35.8 / 57.8 |
| Qwen3.5-9B | 35.0 / 63.0 | 39.7 / 39.7 | 40.2 / 75.2 | 38.3 / 59.3 |
| Qwen3.5-27B | 38.4 / 68.8 | 40.6 / 40.6 | 42.7 / 74.2 | 40.6 / 61.2 |

## 其他基座模型的结果

各单元格为严格准确率 / 宽松准确率（%）。平均值为三个数据集的算术平均。

### GPT-4o-mini

| 方法 | RAMDocs | Conflicts | AmbigDocs | 平均值 |
| --- | ---: | ---: | ---: | ---: |
| **MosaicRAG** | 29.4 / 63.0 | 36.2 / 36.2 | 38.8 / 74.1 | 34.8 / 57.8 |
| ASTUTE-RAG | 23.2 / 52.6 | 32.5 / 32.5 | 22.9 / 53.8 | 26.2 / 46.3 |
| MADAM-RAG | 25.8 / 62.6 | 30.8 / 30.8 | 34.0 / 74.2 | 30.2 / 55.9 |
| Self-Refine | 25.0 / 66.2 | 31.4 / 31.4 | 26.6 / 67.8 | 27.7 / 55.1 |

### DeepSeek V4.1 Flash

| 方法 | RAMDocs | Conflicts | AmbigDocs | 平均值 |
| --- | ---: | ---: | ---: | ---: |
| **MosaicRAG** | 38.0 / 66.0 | 42.8 / 42.8 | 45.7 / 75.6 | 42.2 / 61.5 |
| ASTUTE-RAG | 35.0 / 59.0 | 34.5 / 34.5 | 37.2 / 70.2 | 35.6 / 54.6 |
| MADAM-RAG | 32.8 / 51.8 | 38.4 / 38.4 | 43.0 / 77.2 | 38.1 / 55.8 |
| Self-Refine | 34.2 / 67.0 | 36.9 / 36.9 | 36.9 / 72.4 | 36.0 / 58.8 |

### Llama 3.3 70B Instruct

| 方法 | RAMDocs | Conflicts | AmbigDocs | 平均值 |
| --- | ---: | ---: | ---: | ---: |
| **MosaicRAG** | 36.4 / 68.0 | 36.7 / 36.7 | 40.5 / 73.4 | 37.9 / 59.4 |
| ASTUTE-RAG | 29.4 / 57.4 | 38.0 / 38.0 | 29.4 / 59.8 | 32.3 / 51.7 |
| MADAM-RAG | 36.4 / 57.8 | 34.5 / 34.5 | 37.6 / 72.5 | 36.2 / 54.9 |
| Self-Refine | 30.4 / 58.4 | 36.5 / 36.5 | 29.1 / 62.6 | 32.0 / 52.5 |

## 测试

```bash
python -m unittest discover -s tests
```
