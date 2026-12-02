# gsapere — Entity and Relation Extraction for Scientific Text

A fork of [HGERE](https://github.com/yanzhh/HGERE) adapted for scientific text, with a two-stage pipeline for **joint entity and relation extraction (ERE)**.

> **Paper under review.**
> Configs used for our experiments are in [`configs/`](configs/).

The pipeline consists of:

1. **Rule-based pre-filter** *(optional)* — removes deterministically non-entity spans (punctuation, function-word sequences, etc.) before the neural pruner sees training data, reducing trivial negatives and speeding up training
2. **Span Pruner** — a binary classifier that scores remaining candidate n-grams and filters them to a manageable set (target: ≥ 98 % entity recall)
3. **HGERE** — a Hypergraph GNN that jointly predicts entity types and relations on the pruned candidates

Supported datasets: **GSAP-ERE**, **SciER**, **SciNLP**, **SciERC**

---

## Inference

### Default model: GSAP-ERE from the HuggingFace Hub

The default model is the built-in **`gsap-ere`** preset. It is **loaded from the HuggingFace Hub**
on first use and cached locally, so you don't need any local checkpoints or config files:

| Component | HuggingFace repo |
|---|---|
| Rule-based pre-filter | [`gesis/gsap-ere-prune-rules`](https://huggingface.co/gesis/gsap-ere-prune-rules) |
| Span pruner | [`gesis/gsap-ere-pruner`](https://huggingface.co/gesis/gsap-ere-pruner) |
| HGERE | [`gesis/gsap-ere-hgere`](https://huggingface.co/gesis/gsap-ere-hgere) |
| Base encoder | [`allenai/scibert_scivocab_uncased`](https://huggingface.co/allenai/scibert_scivocab_uncased) |

The model is trained on GSAP-ERE: fine-grained entities and relations in machine-learning papers
(10 entity types, 18 relation types).

### Python API

#### 1. Install from PyPI

Requires **Python 3.10** (`>=3.10,<3.11`). Install PyTorch for your CUDA version first, then
`gsapere`:

```bash
pip install "torch>=2.8.0" --index-url https://download.pytorch.org/whl/cu128
pip install gsapere
```

- Install torch first: a plain `pip install gsapere` pulls the newest torch from PyPI, which
  is currently built for **CUDA 13** and fails on older drivers. For another CUDA version,
  change `cu128` (see [pytorch.org](https://pytorch.org/get-started/locally/)).
- A GPU is used automatically if available. CPU works too, but is much slower.

#### 2. Load the pipeline

```python
from gsapere.pipeline.pipeline import Pipeline

pipeline = Pipeline.from_preset("gsap-ere")
```

The first call downloads the default models from the HuggingFace Hub (see the table above) and
caches them in `~/.cache/huggingface`. Later calls load from the cache. Load the pipeline
**once** and reuse it: both models stay in memory between calls.

#### 3. Prepare the input and predict

The pipeline accepts two input formats. Use whichever is closer to your data.

**Option A: pre-tokenized documents** (PLMarker format) with `process_document` /
`process_documents`. Each document is a dict with:

| Key | Required | Description |
|---|---|---|
| `doc_key` *or* `doc_id` | yes, exactly one | Document identifier (string) |
| `sentences` | yes | List of sentences, each a list of tokens |
| `ner`, `relations` | no | Gold annotations. Not needed for prediction |

```python
doc = {
    "doc_key": "paper1",
    "sentences": [
        ["We", "fine-tune", "BERT", "on", "the", "SQuAD", "dataset", "."],
        ["It", "reaches", "an", "F1", "score", "of", "90.2", "."],
    ],
}

result = pipeline.process_document(doc)       # one document
results = pipeline.process_documents(docs)    # a list of documents (batched)
```

The returned document is the input plus these prediction fields, each a **list per sentence**:

| Key | Entry format |
|---|---|
| `predicted_ner` | `[start, end, label]` |
| `predicted_rel` | `[subj_start, subj_end, obj_start, obj_end, label]` |
| `predicted_ner_proba` | `[start, end, score, label]` |
| `predicted_rel_proba` | `[subj_start, subj_end, obj_start, obj_end, label, score]` |
| `ner_candidates_proba` | All span candidates scored by the pruner |

Token indices count across the **whole document**, not per sentence, and `end` is
**inclusive**. In the example above, the second sentence starts at index 8. Real output for the
first sentence:

```python
result["predicted_ner"][0]
# [[1, 1, "Method"], [1, 2, "MLModelGeneric"], [1, 6, "Method"], [2, 2, "MLModel"],
#  [2, 6, "ModelArchitecture"], [4, 5, "DatasetGeneric"], [4, 6, "DatasetGeneric"],
#  [5, 5, "Dataset"], [6, 6, "DatasetGeneric"]]
# e.g. [2, 2, "MLModel"] = "BERT", [5, 5, "Dataset"] = "SQuAD",
#      [4, 6, "DatasetGeneric"] = "the SQuAD dataset"

result["predicted_rel"][0]
# [[1, 2, 4, 6, "trainedOn"], [2, 2, 4, 6, "trainedOn"],
#  [4, 6, 4, 5, "transformedFrom"], [4, 6, 5, 5, "transformedFrom"]]
# e.g. [2, 2, 4, 6, "trainedOn"] = "BERT" trainedOn "the SQuAD dataset"
```

Predicted spans may **overlap or nest**. `BERT`, `fine-tune BERT` and
`BERT on the SQuAD dataset` can all be predicted together. Use the scores in the `_proba`
fields to filter if you need fewer predictions.

**Option B: raw text in gsap's text-unit format** with `process_text_units`. You don't need to
tokenize. Each text unit is **one sentence** (or other text segment) of a document:

| Key | Description |
|---|---|
| `doc_id` | Document identifier |
| `text` | The sentence text |
| `begin` | Character offset of `text` within its document |
| `url_inception` | Source URL or `None` |
| `annotations`, `relations` | Gold annotations. Use `[]` for prediction |

Text units of the same `doc_id` must be **contiguous and in document order**. Otherwise a
document would be split in two and `process_text_units` raises an `AssertionError`.

```python
s1 = "We fine-tune BERT on the SQuAD dataset."
s2 = "It reaches an F1 score of 90.2."

text_units = [
    {"doc_id": "paper1", "text": s1, "begin": 0, "url_inception": None,
     "annotations": [], "relations": []},
    {"doc_id": "paper1", "text": s2, "begin": len(s1) + 1, "url_inception": None,
     "annotations": [], "relations": []},
]

spans, rels = pipeline.process_text_units(text_units)
```

The result is a flat `(spans, rels)` tuple across all documents, **not** grouped per document.
Every entry carries its own `doc_id`. Shortened real output:

```python
spans[0]
# {"doc_id": "paper1", "id": 0, "label": "Method", "text": "fine - tune",
#  "begin": 3, "end": 12,                 # character offsets in the document
#  "begin_token": 1, "end_token": 3,
#  "score_ner": 0.998, "annotator": "gsap-ere", ...}

rels[1]
# {"doc_id": "paper1", "id": 1, "subject_id": 4, "object_id": 8,
#  "relation_label": "trainedOn", "score": 0.896, "annotator": "gsap-ere", ...}
```

`subject_id`/`object_id` refer to the `id` of a span **in the same document**. Ids restart at 0
for every document, so key on `(doc_id, id)` to look up a relation's spans:

```python
span_by_key = {(s["doc_id"], s["id"]): s for s in spans}
for r in rels:
    subj = span_by_key[(r["doc_id"], r["subject_id"])]
    obj = span_by_key[(r["doc_id"], r["object_id"])]
    print(subj["text"], r["relation_label"], obj["text"])
```

Internally, `process_text_units` tokenizes the text with a blank spaCy English pipeline
(`pipeline.nlp`), converts it to Option A's format via `gsaphub.load.text_units.plmarker`,
runs `process_documents`, and converts the predictions back via
`gsaphub.extract.annotations.plmarker_doc`. Pass `annotator="my-model"` to change the
`"gsap-ere"` tag on the output. If a text unit fails tokenization alignment, a warning is
logged and processing continues.

### Command line

The package also installs the `gsapere-pipeline` command. To run the default model on files:

```bash
CUDA_VISIBLE_DEVICES=0 gsapere-pipeline \
    --model gsap-ere \
    --input docs.jsonl \
    --output predictions.jsonl
```

(From a source checkout, prefix the command with `uv run`.)

- The input files contain one Option A document per line (`.jsonl`) and get the same
  prediction fields added.
- `--input` can be a `.json`/`.jsonl` file or a directory of such files. For a directory, every
  file is processed and written under the same name to the `--output` directory (default:
  `<input>_predictions/`).
- You must pass either `--model <preset>` or `--config <yaml>`. There is no implicit default.

### Custom models and configs

To use your own checkpoints, pass a pipeline config instead of the preset:

```bash
CUDA_VISIBLE_DEVICES=0 uv run gsapere-pipeline \
    --config configs/inference/gsap-pipeline-best.yaml \
    --input input/ \
    --output output/
```

In Python, use `Pipeline.from_yaml("config.yaml")`. Ready-to-use configs for all supported
datasets are in [`configs/inference/`](configs/inference/). A `model_dir` can be either a local
path or a HuggingFace repo id.

The pipeline config combines pruner and HGERE settings in a single YAML file:

```yaml
label_set: gsap

pruner:
  model_dir: saves/pruner/gsap/best
  base_model_name_or_path: pretrained_models/scibert_scivocab_uncased
  model_type: bertspanmarkerpruner
  max_seq_length: 256
  per_gpu_eval_batch_size: 32
  final_pruning:
    method: threshold
    threshold: 0.0005

hgere:
  model_dir: saves/hgere/gsap/best
  base_model_name_or_path: pretrained_models/scibert_scivocab_uncased
  model_type: hyper
  max_seq_length: 512
  per_gpu_eval_batch_size: 32
  n_iter: 3
  layernorm: true
  attn_self: true
  pre_filter_params:
    method: threshold
    value: 0.0125
```

### Docker API

The pipeline can be served as a REST API. Build and run with Docker (requires `--gpus all`):

```bash
docker build -t gsapere-api .

# Default model (gsap-ere, loaded from HuggingFace)
docker run --gpus all -p 8000:8000 gsapere-api

# Custom config and local models
docker run --gpus all \
    -v /path/to/models:/app/models \
    -v /path/to/config.yaml:/app/config.yaml \
    -e PIPELINE_CONFIG=/app/config.yaml \
    -p 8000:8000 \
    gsapere-api
```

If `PIPELINE_CONFIG` is unset, the server uses the `gsap-ere` preset and downloads the models
from the HuggingFace Hub at startup. The image itself contains only the code.

**Endpoints:**

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/predict` | Run the pipeline on a batch of documents |

**Example request:**

```bash
curl -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"documents": [{"doc_key": "doc1", "sentences": [["We", "train", "BERT", "."]]}]}'
```

---

## Changes from the original

- Large-scale code restructuring: Pydantic-first configs, typed signatures throughout, proper package layout under `src/`
- All dependencies updated to current versions
- The transformer package is **no longer hardcoded** — any compatible HuggingFace `transformers` version works
- Added rule-based pre-filter, span pruner stage, multi-dataset joint training, and full CLI entry points
- Tests for all major components

---

## Requirements

- **Python 3.10** (`>=3.10,<3.11` required)
- CUDA 12.8 (adjust `pyproject.toml` for other CUDA versions)
- A GPU with at least ~24 GB VRAM for default batch sizes (tested on A40 / 40 GB)

---

## Installation

Install [uv](https://github.com/astral-sh/uv):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone the repository and install:

```bash
git clone https://github.com/ottowg/gsapere.git
cd gsapere
uv sync
```

### Datasets

Datasets are loaded from their original sources via the download command:

```bash
uv run gsapere-download-dataset --list          # list available datasets
uv run gsapere-download-dataset gsap-ere
uv run gsapere-download-dataset scier
uv run gsapere-download-dataset scinlp
uv run gsapere-download-dataset scierc
uv run gsapere-download-dataset --all           # download everything
```

See [documentation/download-dataset.md](documentation/download-dataset.md) for split details and manual download fallbacks.

#### GSAP-ERE

Fine-grained entity and relation extraction focused on machine learning — 100 annotated full-text ML publications, 63K entities, 35K relations, 10 entity types, 18 relation types.
DOI: <https://doi.org/10.60914/c4c1d-s0587>

> Otto et al., "GSAP-ERE: Fine-Grained Scholarly Entity and Relation Extraction Focused on Machine Learning", AAAI 2026.
> <https://ojs.aaai.org/index.php/AAAI/article/view/40537>

#### SciER

Entity and relation extraction dataset for datasets, methods, and tasks in scientific documents — 106 annotated full-text papers, 24k entities, 12k relations.

> Dziadek et al., "SciER: An Entity and Relation Extraction Dataset for Datasets, Methods, and Tasks in Scientific Documents", EMNLP 2024.
> <https://aclanthology.org/2024.emnlp-main.726/>

#### SciNLP

Full-text entity and relation extraction benchmark for the NLP domain — 60 annotated ACL papers, 6,409 entities, 1,648 relations.

> "SciNLP: A Domain-Specific Benchmark for Full-Text Scientific Entity and Relation Extraction in NLP", EMNLP 2025.
> <https://aclanthology.org/2025.emnlp-main.732/>

#### SciERC

Scientific information extraction benchmark — 500 annotated AI abstracts,
6 entity types, 7 relation types.

> Luan et al., "Multi-Task Identification of Entities, Relations, and Coreference for Scientific Knowledge Graph Construction", EMNLP 2018.
> <https://aclanthology.org/D18-1360/>

---

## Training

Training is a two-step process: first train the pruner, then train HGERE on the pruner's output.

### Step 1 — Fit the rule-based pre-filter (optional)

```bash
uv run gsapere-fit-rulebased-pruner configs/train/gsap/fit_rulebased_pruner.yaml
```

This fits token n-gram patterns from the training data that deterministically exclude non-entity spans. The saved JSON file is referenced in the pruner training config to speed up training.

### Step 2 — Train the span pruner

```bash
uv run gsapere-train-pruner configs/train/gsap/train_gsap_pruner.yaml
```

After training, run pruner inference on train/dev/test to produce the enriched input files for HGERE (see `scripts/pruner/`).

### Step 3 — Train HGERE (single dataset)

```bash
uv run gsapere-train-hgere configs/train/gsap/train_gsap_hgere.yaml
```

Example config:

```yaml
schema_version: "1.0"
label_set: gsap
model_dir: saves/hgere/gsap
base_model_name_or_path: pretrained_models/scibert_scivocab_uncased
ner_prediction_dir: saves/pruner/gsap/output
max_seq_length: 512
n_iter: 3
layernorm: true
attn_self: true

train_params:
  learning_rate: 1e-5
  num_train_epochs: 8
  per_gpu_train_batch_size: 21
  fp16: true
  evaluate_during_training: true
  eval_epochs: 1
  loss_re_weight_alpha: 0.9
  log_wandb: true
```

### Step 3 (alt) — Train HGERE on multiple datasets jointly

Multi-dataset mode trains a shared encoder with per-dataset NER and relation heads. Each dataset must have its own pruner output directory.

```bash
uv run gsapere-train-hgere configs/multi-sciere-scinlp-gsap-ere/train/hgere/train_multi.yaml
```

Example config:

```yaml
schema_version: "1.0"
model_dir: saves/multi/hgere/run1
base_model_name_or_path: pretrained_models/scibert_scivocab_uncased
max_seq_length: 512
n_iter: 3
layernorm: true
attn_self: true
sampling_temperature: 0.8   # 0 = always largest dataset, 1 = proportional to size
seeds: [42, 43, 44]          # run once per seed; _seed<n> appended to model_dir

datasets:
  - label_set: scier
    ner_prediction_dir: saves/pruner/scier/output
    train_file: ent_pred_train.json
    dev_file: ent_pred_dev.json
    test_file: ent_pred_test.json
  - label_set: scinlp
    ner_prediction_dir: saves/pruner/scinlp/output
    train_file: ent_pred_train.json
    dev_file: ent_pred_dev.json   # omit (null) to skip dev evaluation for this dataset
  - label_set: gsap
    ner_prediction_dir: saves/pruner/gsap/output
    train_file: ent_pred_train.json

train_params:
  learning_rate: 1e-5
  num_train_epochs: 8
  per_gpu_train_batch_size: 21
  fp16: true
  evaluate_during_training: true
  log_wandb: true
```

---

## CLI reference

| Command | Description |
|---|---|
| `gsapere-train-pruner` | Train the span pruner |
| `gsapere-train-hgere` | Train the HGERE ERE model |
| `gsapere-pipeline` | Run the full two-stage pipeline on new documents |
| `gsapere-download-dataset` | Download supported datasets |
| `gsapere-tune-pruner` | Threshold sweep and optimisation for the pruner |
| `gsapere-fit-rulebased-pruner` | Fit a rule-based pruner baseline |
| `infer-fixed-spans` | Run HGERE on fixed (gold) spans |
| `infer-pruner-augmented` | Run HGERE on pruner-predicted spans |
| `gsap-ere-benchmark-pipeline` | Benchmark pipeline throughput |
| `gsapere-fix-gold-annos` | Add gold annotations to prediction files |
| `gsapere-analysis-ner-length-distribution` | Analyse entity length distributions |
| `gsapere-generate-pruner-docs` | Regenerate parameter docs in `documentation/api/` |

---

## Development

```bash
uv run pytest                          # run tests
uv run ruff format src/ tests/         # format
uv run ruff check src/ tests/          # lint
```

---

## Building and publishing

```bash
bash publish.sh --dry-run              # build + checks only, no upload
bash publish.sh                        # build + upload to PyPI (requires .pypi token file)
```

`publish.sh` builds from a clean checkout of the committed `HEAD`, so uncommitted or untracked
files never end up in the package. It refuses to run with uncommitted changes to tracked files,
or when the version in `pyproject.toml` is already on PyPI. The token file `.pypi` must be
gitignored.

---

## Citation

Please cite this work and the original HGERE:

```bibtex
@article{Otto2026GSAP-ERE,
  title   = {{GSAP-ERE}: Fine-Grained Scholarly Entity and Relation Extraction Focused on Machine Learning},
  author  = {Otto, Wolfgang and Gan, Lu and Upadhyaya, Sharmila and Karmakar, Saurav and Dietze, Stefan},
  journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume  = {40},
  number  = {38},
  pages   = {32600--32609},
  year    = {2026},
  month   = {Mar.},
  doi     = {10.1609/aaai.v40i38.40537},
  url     = {https://ojs.aaai.org/index.php/AAAI/article/view/40537},
}

@misc{yan2023joint,
  title         = {Joint Entity and Relation Extraction with Span Pruning and Hypergraph Neural Networks},
  author        = {Zhaohui Yan and Songlin Yang and Wei Liu and Kewei Tu},
  year          = {2023},
  eprint        = {2310.17238},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```

---

## License

MIT — see [LICENSE](LICENSE).
