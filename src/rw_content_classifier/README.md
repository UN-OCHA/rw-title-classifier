# Title + content classifier experiment (reference only)

**Not used in production.** This package is an archived experiment evaluating whether providing a report's **text content** (HTML body or the first 3 pages of its PDF) alongside its **title** improves classification across the 11 ReliefWeb formats.

In a side-by-side evaluation on the same test reports, adding body/PDF text scored **~2.6 percentage points lower on macro-F1** than the title-only model. The code is kept for reproducibility.

Production format classification uses the **title + side-features** MLP described in the root [`README.md`](../../README.md) and served by `ocha_ai_helper` at `POST /text/title/classify`.

## Design

- **Sample:** up to 3,000 reports per format from the last 10 years, stored in a fixed queue (`data/content_queue.csv`) so interrupted runs keep the same sample.
- **Content source:** reports without an attachment use the HTML/markdown body; reports with a PDF attachment download the PDF and extract the first 3 pages.
- **Text limit:** the content encoder reads the first **1,024 words** (`prefix_1024`) of extracted text, plus a coarse word-count bucket appended to the standard title side features.
- **Separate stages:** downloading files and extracting PDF text are split into separate commands so failed downloads or slow PDFs can be retried independently.

## Setup

Install the optional `pypdf` extra:

```bash
pip install -e ".[content]"
```

## Pipeline

```bash
# 1) Build the fixed list of report IDs to fetch (reused on re-runs unless --refresh-queue is passed)
python scripts/build_content_queue.py --limit-per-class 3000 --last-years 10

# 2) Download HTML bodies and PDFs (without parsing PDFs yet)
python scripts/fetch_content.py
# Inspect download progress without fetching:
python scripts/fetch_content.py --progress-only

# 3) Extract text from the first 3 pages of each PDF into data/pdf_text/,
#    then unify bodies and PDF text into data/content/
python scripts/extract_pdf_text.py

# 4) Build the train/val/test manifest (retains reports with non-empty content only)
python scripts/build_content_dataset.py

# 5) Compute and cache embeddings for each title and its first 1,024 words of content
python scripts/embed_content.py

# 6) Train the combined title + content + side-features MLP
python scripts/train_content.py

# 7) Compare side-by-side against the title-only model on the same test reports
python scripts/eval_content_vs_title.py
```

Outputs are written to `artifacts/content/title_content/`: `model.joblib`, `metrics.json`, and `vs_title.json`.

## Resume behavior

All fetch and extraction steps are safe to interrupt and re-run:

| File | Behavior on re-run |
|------|--------------------|
| `data/bodies/{id}.txt` | Skipped if non-empty |
| `data/pdfs/{id}.pdf` | Skipped if present; incomplete `.partial` files are deleted and retried |
| `data/pdfs/{id}.nourl` | Empty marker indicating the API had no downloadable file URL (avoids re-querying) |
| `data/pdf_text/{id}.txt` | Skipped if present; pass `--retry-failed` to retry empty extractions |
| `data/content/{id}.txt` | Skipped if non-empty |

## Decision rule (go / no-go)

In `vs_title.json`, a viable multimodal replacement should show `delta_macro_f1` of at least **+0.02** (+2 percentage points over title-only) with clear gains on text-heavy formats (*Analysis*, *Situation Report*, *Manual and Guideline*). Smaller gains do not justify the operational cost of fetching and parsing report bodies and PDFs in production.
