# MosaicRAG

**English** · [简体中文](README.zh-CN.md)

*Multi-Aware Reasoning over Imperfect Multi-Source Evidence for Retrieval-Augmented Generation*

**Accepted to AAAI 2027.**

MosaicRAG answers a question from a set of retrieved documents that may contain incomplete, ambiguous, or conflicting evidence. It traces candidate answers to their sources and determines whether the evidence supports one answer, multiple answers, or abstention.

![MosaicRAG pipeline showing evidence preparation, source-based verification, and cross-source reasoning](assets/mosaicrag-overview.png)

*Method overview from Figure 2 of the paper.*

## Method

1. **Mosaic Preparing** identifies the query target, entities, and relations. The local pathway extracts sentence-level triples and retrieves them using the entities, relations, target, and original query before building claims. The global pathway extracts query-aware triples from whole documents. Both pathways generate source-linked candidate answers.
2. **Mosaic Filter** deduplicates candidates within each source and verifies them against that document and the query target.
3. **MosaicMind Reasoning** compares the remaining candidates and their evidence across documents. It composes the final answer from the original documents and the candidates that passed verification. When no candidate passes, it uses the original documents with a dedicated prompt.

## Quickstart

Use Python 3.10–3.12 and an OpenAI-compatible model endpoint. Run these commands from the repository root.

```bash
python -m pip install -e .
python -m spacy download en_core_web_lg
cp -n config/experiment.env.example .env
```

Download [RAMDocs_test.jsonl](https://huggingface.co/datasets/HanNight/RAMDocs/blob/main/RAMDocs_test.jsonl) to `data/RAMDocs_test.jsonl`. In `.env`, set `API_BASE_URL`, `API_MODEL_NAME`, and either `API_KEY` or `API_KEY_FILE`. The endpoint can be hosted remotely or served locally. Embeddings run locally with `BAAI/bge-base-en-v1.5` by default. Set `EMBEDDING_MODEL` to use a local model directory.

Run a five-query check. Omit `--case_num` to use the sample limit configured in `.env`, which defaults to the full input.

```bash
python -m mosaicrag --env_file .env --case_num 5
```

## Datasets

The three datasets described in the paper include 1,958 queries.

| Dataset | `--dataset_name` | Queries | Mean docs/query | Docs/query range | Source file |
| --- | --- | ---: | ---: | ---: | --- |
| RAMDocs | `ramdocs` | 500 | 5.532 | 1–12 | [RAMDocs_test.jsonl](https://huggingface.co/datasets/HanNight/RAMDocs/blob/main/RAMDocs_test.jsonl) |
| Conflicts | `conflicts` | 458 | 9.197 | 5–20 | [conflicts.jsonl](https://github.com/google-research-datasets/rag_conflicts/blob/main/conflicts.jsonl) |
| AmbigDocs | `ambigdocs` | 1,000 | 2.461 | 2–8 | [Full test.json](https://huggingface.co/datasets/yoonsanglee/AmbigDocs/blob/main/test.json) |

All three adapters read the question from `question`.

| Dataset | Evidence text |
| --- | --- |
| RAMDocs | `documents[*].text` |
| Conflicts | `search_results[*].short_text`, or `snippet` when empty |
| AmbigDocs | `documents[*].text` |

### Run another dataset

For Conflicts, set `--dataset_name conflicts --data_path data/conflicts.jsonl --output_dir outputs/conflicts` with your downloaded file.

For AmbigDocs, save the full test file as `data/ambigdocs_test.json`. The preparation script selects the 1,000 records used in our experiments according to the [random sample ID list](data/AmbigDocs_sample_ids.txt).

```bash
python scripts/prepare_ambigdocs.py \
  --data_path data/ambigdocs_test.json \
  --output_path data/ambigdocs_1000.jsonl

python -m mosaicrag --env_file .env \
  --dataset_name ambigdocs \
  --data_path data/ambigdocs_1000.jsonl \
  --output_dir outputs/ambigdocs
```

## Runtime and outputs

All LLM stages, including section and document triple extraction, use `API_MODEL_NAME` at `API_BASE_URL`. The [configuration template](config/experiment.env.example) allows eight concurrent answer-generation and verification requests per query.

The first run writes `<dataset>_triple.json` and `<dataset>_doc_triple.json` under `cache/<model>-<fingerprint>/`. The fingerprint is derived from the full model name and API endpoint. Reuse these caches with the same model, endpoint, and input documents. Set `--cache_read_only true` to require complete coverage for the selected model and endpoint before inference.

| Output | Contents |
| --- | --- |
| `artifacts.jsonl` | Query analysis, triples, claims, candidates, verification, and final answers |
| `predictions.jsonl` | One prediction record per completed query |
| `config.json` | Effective configuration |

## Results reported in the paper

MosaicRAG results from Table 1 of the paper. Values are Strict Accuracy / Loose Accuracy (%). The average column gives the mean across the three datasets for each backbone.

| Backbone | RAMDocs | Conflicts | AmbigDocs | Average |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 31.4 / 61.8 | 38.4 / 38.4 | 37.6 / 73.3 | 35.8 / 57.8 |
| Qwen3.5-9B | 35.0 / 63.0 | 39.7 / 39.7 | 40.2 / 75.2 | 38.3 / 59.3 |
| Qwen3.5-27B | 38.4 / 68.8 | 40.6 / 40.6 | 42.7 / 74.2 | 40.6 / 61.2 |

## Additional backbone results

Values are Strict Accuracy / Loose Accuracy (%). The average is the arithmetic mean across the three datasets.

### GPT-4o-mini

| Method | RAMDocs | Conflicts | AmbigDocs | Average |
| --- | ---: | ---: | ---: | ---: |
| **MosaicRAG** | 29.4 / 63.0 | 36.2 / 36.2 | 38.8 / 74.1 | 34.8 / 57.8 |
| ASTUTE-RAG | 23.2 / 52.6 | 32.5 / 32.5 | 22.9 / 53.8 | 26.2 / 46.3 |
| MADAM-RAG | 25.8 / 62.6 | 30.8 / 30.8 | 34.0 / 74.2 | 30.2 / 55.9 |
| Self-Refine | 25.0 / 66.2 | 31.4 / 31.4 | 26.6 / 67.8 | 27.7 / 55.1 |

### DeepSeek V4.1 Flash

| Method | RAMDocs | Conflicts | AmbigDocs | Average |
| --- | ---: | ---: | ---: | ---: |
| **MosaicRAG** | 38.0 / 66.0 | 42.8 / 42.8 | 45.7 / 75.6 | 42.2 / 61.5 |
| ASTUTE-RAG | 35.0 / 59.0 | 34.5 / 34.5 | 37.2 / 70.2 | 35.6 / 54.6 |
| MADAM-RAG | 32.8 / 51.8 | 38.4 / 38.4 | 43.0 / 77.2 | 38.1 / 55.8 |
| Self-Refine | 34.2 / 67.0 | 36.9 / 36.9 | 36.9 / 72.4 | 36.0 / 58.8 |

### Llama 3.3 70B Instruct

| Method | RAMDocs | Conflicts | AmbigDocs | Average |
| --- | ---: | ---: | ---: | ---: |
| **MosaicRAG** | 36.4 / 68.0 | 36.7 / 36.7 | 40.5 / 73.4 | 37.9 / 59.4 |
| ASTUTE-RAG | 29.4 / 57.4 | 38.0 / 38.0 | 29.4 / 59.8 | 32.3 / 51.7 |
| MADAM-RAG | 36.4 / 57.8 | 34.5 / 34.5 | 37.6 / 72.5 | 36.2 / 54.9 |
| Self-Refine | 30.4 / 58.4 | 36.5 / 36.5 | 29.1 / 62.6 | 32.0 / 52.5 |

## Tests

```bash
python -m unittest discover -s tests
```
