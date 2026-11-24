# ReliefWeb title classifier

Lightweight text classifier that predicts which of the **11 ReliefWeb content formats** a report belongs to, using the report **title** and three metadata fields (whether a file is attached, page count, and publishing organization).

Trained weights are exported to a small NumPy file and served by `ocha_ai_helper` at `POST /text/title/classify`, allowing ReliefWeb to auto-classify incoming reports without calling a large LLM.

```
Report title ──► Text encoder (Model2Vec, fixed) ──► 256 numbers ─┐
                                                                  ├──► Small neural network (MLP) ──► 1 of 11 formats
Metadata (file? / page bucket / organization ID) ──► 24 numbers ──┘
```

An archived title + body/PDF experiment is documented separately in [`src/rw_content_classifier/README.md`](src/rw_content_classifier/README.md). Adding report body and PDF text scored slightly lower than titles alone, so it is kept for reference only and is not used in production.

---

## Key terms and files

- **Catalog (`data/catalog.csv`)** — Complete list of published reports downloaded from the ReliefWeb API (titles, formats, and basic metadata). See [Train from scratch](#train-from-scratch-first-time-setup).
- **Manifest (`data/manifest.csv`, `data/intake_manifest.csv`)** — Cleaned CSV table of reports selected for training. Each row is assigned to `train` (80%, used to fit the model), `val` (10%, used to monitor training), or `test` (10%, held out for final evaluation). See [Train from scratch](#train-from-scratch-first-time-setup) and [Build the combined training manifest](#2-build-the-combined-training-manifest).
- **Embeddings (`data/embeddings/`)** — 256-number vectors representing the meaning of each title, produced by a pre-trained multilingual encoder ([Model2Vec](https://github.com/MinishLab/model2vec) `potion-multilingual-128M`). The encoder stays **frozen** (not retrained) and its outputs are cached on disk so training runs in seconds. See [Embed, train, and compare](#3-embed-train-and-compare-against-production).
- **MLP (Multi-Layer Perceptron)** — Small neural network trained on top of the title embeddings and metadata side features.
- **Side features** — Three non-title signals concatenated with the title embedding: whether a file is attached, a coarse page-count bucket, and the publishing organization ID. See [Formats and side features](#formats-and-side-features).
- **Intake corpus (`data/report-final-classify-corpus-*.jsonl`)** — Site export of reports capturing their state when auto-classification ran (`classify_*` fields) paired with the final format published by editors (`final_*` fields). Retraining on this corpus aligns the model with editorial decisions in production. See [Export the editorial corpus](#1-export-the-editorial-corpus-from-the-site).
- **`.joblib` vs `model.npz`** — Training saves a scikit-learn `.joblib` file for local scoring and model comparison. Exporting strips out scikit-learn and writes plain NumPy arrays (`model.npz` + `meta.json`) so `ocha_ai_helper` can run inference with minimal dependencies. See [Export and deploy](#4-export-and-deploy-to-ocha_ai_helper).
- **Macro-F1 vs accuracy** — Accuracy is the overall share of correct predictions. Macro-F1 averages the score equally across all 11 formats so rare formats (such as *Appeal* or *Evaluation*) are not masked by common ones (such as *News and Press Release*).

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"

# Optional, only required for the reference content experiment:
# pip install -e ".[content]"
```

For fresh ReliefWeb API catalog downloads, copy [`.env.example`](.env.example) to `.env` and configure:

- `RELIEFWEB_API_APPNAME` — ReliefWeb API app name
- `RELIEFWEB_API_URL` — defaults to `https://api.reliefweb.int/v2`

**Git-ignored vs committed files:** everything under `data/` (catalog, manifests, cached embeddings, site JSONL exports) is gitignored. Under `artifacts/`, only small production outputs are tracked: `labels.json`, the active intake `.joblib`, `metrics/`, and the exported inference bundles (`infer/title` and `infer/title_intake`). Experimental models remain local.

---

## Workflows

- **Periodic retrain (every 3–6 months):** update an existing production model from a fresh site JSONL export of editorial decisions.
- **Train from scratch:** bootstrap a starting model and `data/manifest.csv` purely from the ReliefWeb API when no local dataset exists.

---

## Periodic retrain (every 3–6 months)

The live classifier runs when a report is submitted—**before** editors edit the title. Retraining on the site editorial export aligns predictions with published editorial formats while keeping training inputs identical to what the live classifier receives.

### 1. Export the editorial corpus from the site

Run [`scripts/drupal/export-report-final-classify-corpus.php`](scripts/drupal/export-report-final-classify-corpus.php) against the ReliefWeb Drupal site via Drush:

```bash
# Run from the ReliefWeb Drupal site root
drush php:script /path/to/rw-title-classifier/scripts/drupal/export-report-final-classify-corpus.php \
  -- --since=2025-05-01
```

The script selects **published** and **to-review** reports whose first revision is on or after `--since` (UTC, default `2025-05-01`) and writes a JSONL file under `public://exports/report-final-classify-corpus-YYYYMMDD-HHMMSS.jsonl` (supports `--output=`, `--limit=`, `--batch=`, `--file-batch=`). Copy or download the generated file locally to `data/report-final-classify-corpus-YYYYMMDD.jsonl`.

Schema written by the export script and expected by `build_intake_manifest.py`:

| Field | Meaning |
|-------|---------|
| `classified` | `1` if auto-classification ran on the report, `0` otherwise |
| `final_nid` | ReliefWeb report node ID |
| `final_title`, `final_has_file`, `final_file_page_count`, `final_source_id` | Report fields on the latest revision |
| `final_content_format_name` | **Target label** — final format assigned by editors |
| `final_moderation_status` | Moderation status, e.g. `published` |
| `final_revision_timestamp` | Optional timestamp (stored as `date_created`) |
| `classify_title`, `classify_has_file`, `classify_file_page_count`, `classify_source_id`, `classify_revision_timestamp` | Required when `classified=1` — report fields **at the time auto-classification ran** |
| Optional extras | `classify_updated_fields`, `final_is_editor`, file URL, language, body |

Unclassified rows (`classified=0`) may leave `classify_*` fields empty. The target label must be the final editorial format, not an importer default.

### 2. Build the combined training manifest

```bash
python scripts/build_intake_manifest.py \
  --jsonl data/report-final-classify-corpus-YYYYMMDD.jsonl
```

Writes `data/intake_manifest.csv` and `data/intake_manifest_summary.json`. The script combines three groups (**strata**) of reports with separate sample weights:

| Group | Inputs used | Target label | Weight | Purpose |
|-------|-------------|--------------|--------|---------|
| `classified` | `classify_*` (pre-edit title & metadata) | Final editorial format | **1.0** | Matches live serving inputs |
| `unclassified` | `final_*` (published title & metadata) | Final editorial format | **0.5** | Adds recent editorial labels (post-edit titles) |
| `catalog` | Existing `data/manifest.csv` (reports absent from the JSONL) | API catalog format | **0.4** | Preserves coverage of rare formats |

Each group is split 80/10/10 into `train`/`val`/`test` with fixed seed `42`.

> This step requires `data/manifest.csv` for the `catalog` group. If missing, run step 1 of [Train from scratch](#train-from-scratch-first-time-setup) first.

### 3. Embed, train, and compare against production

Save a copy of the currently deployed `.joblib` before training so the baseline is not overwritten prior to comparison:

```bash
# 1) Compute and cache embeddings for all intake titles (safe to interrupt and resume)
python scripts/embed.py \
  --manifest data/intake_manifest.csv \
  --embeddings-dir data/embeddings/intake

# 2) Copy the current production model aside as the baseline
cp artifacts/model_side_features_intake.joblib artifacts/model_side_features_prev.joblib
# (For an initial intake retrain, compare against artifacts/model_side_features_last10y.joblib instead.)

# 3) Optional: score the baseline on the new classified test split
python scripts/eval_intake_baseline.py \
  --model artifacts/model_side_features_prev.joblib

# 4) Train the new weighted MLP
python scripts/train_side_features.py \
  --manifest data/intake_manifest.csv \
  --embeddings-dir data/embeddings/intake \
  --model-path artifacts/model_side_features_intake.joblib \
  --metrics-suffix _intake

# 5) Compare baseline vs candidate on the same test reports
python scripts/eval_intake_compare.py \
  --baseline-model artifacts/model_side_features_prev.joblib \
  --intake-model artifacts/model_side_features_intake.joblib
```

**Release criterion:** inspect the **`classified_test`** section of `artifacts/metrics/intake_vs_baseline.json`. This slice evaluates predicting `final_content_format_name` from pre-edit (`classify_*`) inputs. Deploy only if accuracy and macro-F1 improve and per-class F1 shows no regression on rare formats.

### 4. Export and deploy to `ocha_ai_helper`

```bash
# Export model.npz + meta.json and copy into the inference service
python scripts/export_side_features_infer.py \
  --model artifacts/model_side_features_intake.joblib \
  --out-dir artifacts/infer/title_intake \
  --copy-to ../ocha_ai_helper/html/models/title
```

Keep a backup of the previous `../ocha_ai_helper/html/models/title` directory (for example `title_previous`) for rollback. Rebuild/restart `ocha_ai_helper` so the container loads the new weights into `/opt/title`, then smoke-test `POST /text/title/classify`.

### Retrain checklist

1. Export a fresh JSONL corpus from the site.
2. Run `build_intake_manifest.py --jsonl <new-file>`.
3. Run `embed.py` into `data/embeddings/intake` (computes missing report IDs only).
4. Copy the currently deployed `.joblib` aside as `model_side_features_prev.joblib`.
5. Train the new `model_side_features_intake.joblib`.
6. Run `eval_intake_compare.py` and verify improvement on **`classified_test`**.
7. Back up the existing bundle in `ocha_ai_helper`, export and copy the new bundle, restart the service, and smoke-test `POST /text/title/classify`.

---

## Train from scratch (first-time setup)

Builds a starting model purely from ReliefWeb API labels and produces the `data/manifest.csv` file required as the catalog stratum in periodic retrains.

```bash
# 1) Fetch the ReliefWeb report catalog and build a balanced train/val/test manifest
python scripts/build_dataset.py
# Fast smoke test (500 reports per format):
# python scripts/build_dataset.py --limit-per-class 500
# Refresh metadata on an existing manifest without resampling:
# python scripts/build_dataset.py --enrich-manifest

# 2) Compute and cache title embeddings → data/embeddings/{train,val,test}_*.npy
python scripts/embed.py

# 3) Train the title + side-features MLP
python scripts/train_side_features.py
# Or restrict training to the last 10 years (recommended catalog baseline):
# python scripts/train_side_features.py --last-years 10

# 4) Export the lightweight NumPy bundle for ocha_ai_helper
python scripts/export_side_features_infer.py \
  --model artifacts/model_side_features_last10y.joblib \
  --out-dir artifacts/infer/title \
  --copy-to ../ocha_ai_helper/html/models/title
```

Test metrics are written to `artifacts/metrics/side_features_test_metrics.json` (or `…_last10y.json`).

**Export directories under `artifacts/infer/`:** `artifacts/infer/title` stores the catalog-only baseline export (last 10 years of ReliefWeb API data), while `artifacts/infer/title_intake` stores the production export retrained on editorial intake data. Both share the same serving format (`model.npz` + `meta.json`).

---

## Formats and side features

### The 11 content formats

News and Press Release, Situation Report, Map, Infographic, Analysis, Other, Assessment, Manual and Guideline, Appeal, UN Document, Evaluation and Lessons Learned.

### Side-feature encoding

Alongside the 256 title embedding values, each report adds 24 metadata values:

| Feature | Encoding |
|---------|----------|
| `has_file` | `1` if a file is attached, `0` otherwise (1 value) |
| Page count | One-hot indicator over 7 buckets: `none` (no file), `unknown` (file with no page count), `1`, `short` (2–8), `medium` (9–24), `long` (25–64), `vlong` (65+) (7 values) |
| `source_id` | Primary publishing organization ID, hashed into 16 fixed slots via scikit-learn `FeatureHasher` (MurmurHash). Fixed-width hashing allows unseen organizations at inference time without retraining a vocabulary (16 values) |

Missing values at inference time fall back to training defaults (no file → `none` page bucket; missing organization → all zeros).

---

## Pitfalls and operational notes

- **Never train `classified` rows on `final_title`.** Roughly half of report titles are edited after auto-classification runs; training on post-edit titles inflates offline metrics while degrading live performance.
- **Do not add a second-stage body-text classifier for "News without attachment".** Routing no-file News predictions through a separate body classifier reduced agreement with editors and was removed.
- **Monitor macro-F1 and per-class F1, not only accuracy.** Overall accuracy is dominated by *News and Press Release* and can mask regressions on rarer formats.
- **Maps and Infographics are weak from titles alone.** When a document preview image exists, the visual classifier in `ocha_ai_helper` provides a stronger signal for those formats.
- **API rate limit:** the ReliefWeb API allows roughly 10,000 requests/day; a full catalog download requires around 1,200 paged requests (`limit=1000`).
- **Legacy scripts:** `scripts/train.py` (plain title without side features) remains from earlier experiments; `train_side_features.py` with the intake retrain workflow is the supported path.

---

## Reference experiment: title + body/PDF content

An archived experiment under [`src/rw_content_classifier/`](src/rw_content_classifier/) evaluated adding the report body or the first 3 pages of its PDF alongside the title. It scored lower than titles alone and is not wired into `ocha_ai_helper`. See [`src/rw_content_classifier/README.md`](src/rw_content_classifier/README.md) for setup and reproduction steps.
