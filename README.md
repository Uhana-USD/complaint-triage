# Automated Consumer Complaint Triage & Explainability

An end-to-end NLP classification and explainability pipeline that routes CFPB consumer financial narratives into **6 product queues**, paired with an interactive **Streamlit** web application and **LIME** word-level attributions.

- **Live Demo:** [Streamlit Web App](https://complaint-triage-68d4wxv9n4hdu673uvcvdg.streamlit.app/)
- **Model Weights:** [Hugging Face Hub (`Uhana/complaint-distilbert`)](https://huggingface.co/Uhana/complaint-distilbert)
- **Final Report:** [APA 7th Edition Report (`docs/final_report.md`)](docs/final_report.md) 

---

## 1. Problem & Dataset
Financial institutions receive thousands of unstructured consumer complaints daily across overlapping product lines. Manual triage delays resolution and risks regulatory SLA breaches.

- **Source:** Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database (narratives with non-empty consumer text).
- **Classes (6):** `Bank account`, `Credit or prepaid card`, `Credit reporting`, `Debt collection`, `Money transfer`, `Mortgage`.
- **Stratified Split (30,000 complaints):** 21,000 train (70%) / 4,500 validation (15%) / 4,500 test (15%), balanced across all 6 classes (3,500 train / 750 val / 750 test per class).

---

## 2. Experimental Results

All models were selected strictly on **validation macro-F1** before evaluating on the held-out test set:

| Run Name | Architecture | Max Length | LR | Epochs | Val Macro-F1 | Test Macro-F1 | Test Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_tfidf_logreg` | TF-IDF (1–2 n-grams) + LogReg (`C=4.0`) | — | — | — | 0.8357 | 0.8419 | 0.8418 |
| `distilbert_main` | `distilbert-base-uncased` | 256 | 3e-5 | 3 | 0.8421 | 0.8474 | 0.8473 |
| **`distilbert_len384` (Selected)** | **`distilbert-base-uncased`** | **384** | **3e-5** | **3** | **0.8475** | **0.8470** | **0.8469** |
| `distilbert_lr2e5_ep4` | `distilbert-base-uncased` | 384 | 2e-5 | 4 | 0.8412 | 0.8437 | 0.8436 |

**Key Findings:**
- Extending sequence length from `256` to `384` tokens reduced narrative truncation from `33.6%` to `19.4%` and improved validation macro-F1 by `+0.0054` over `distilbert_main` (`+0.0118` over the TF-IDF baseline).
- LIME local explanations confirm that domain-specific terms (`escrow`, `foreclosure`, `equifax`, `zelle`, `overdraft`, `collector`) drive high-confidence predictions, while cross-product disputes (e.g., mortgage debt collection or checking-linked Zelle fraud) account for the primary off-diagonal errors.

---

## 3. Repository Structure

```text
complaint-triage/
├── app.py                      # Streamlit web app (DistilBERT + Baseline + LIME)
├── src/
│   ├── train_baseline.py       # TF-IDF + Logistic Regression baseline training
│   ├── train_transformer.py    # DistilBERT fine-tuning & evaluation CLI
│   ├── evaluate.py             # Per-class metrics, confusion matrices, top error extraction
│   └── explain.py              # LIME text explainer & batch attribution plots
├── notebooks/
│   └── 02_kaggle_training.ipynb # Cleaned Kaggle T4 GPU training notebook
├── tests/
│   └── test_pipeline.py        # Pytest suite for splits, inference, metrics, and LIME
├── reports/
│   ├── experiments.csv         # Logged validation & test metrics across all runs
│   └── figures/                # EDA plots, confusion matrices, and 8 LIME attribution figures
├── docs/
│   └── decisions.md            # Chronological engineering decision log
└── requirements.txt
