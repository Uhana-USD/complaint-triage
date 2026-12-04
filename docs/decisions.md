# Project decisions

## Data

- Source: CFPB Consumer Complaint Database Narratives Archive, export
  May 2021 through October 2022 (accessed Nov 2026). The live database no
  longer includes narratives, so the archive is the source.
- 977,426 complaints in the export, 408,046 with a narrative.
- Merged near-duplicate product labels: credit card and prepaid card,
  checking or savings and bank account, money transfer variants, payday and
  personal loan variants, and the two credit reporting labels.
- Kept the 6 largest classes after merging: Credit reporting, Debt collection,
  Credit or prepaid card, Bank account, Mortgage, Money transfer. Dropped
  Vehicle loan, Student loan and Payday or personal loan (too small).
- Removed exact duplicate narratives (Credit reporting dropped from 260,873 to
  167,387) to prevent train/test leakage.
- Cleaning: removed XXXX redaction markers, normalised whitespace, dropped
  narratives of 30 characters or fewer.
- Sampled 5,000 per class (30,000 total), stratified 70/15/15 split,
  seed 42.
- Final split sizes: 21,000 train / 4,500 validation / 4,500 test.

## Limitations noted so far

- Credit reporting is the majority class in the real data. The balanced
  sample does not reflect the natural distribution, so macro-F1 on the
  balanced test set will not match real-world performance.
- One export window only (May 2021 to October 2022); wording and product
  labels change over time.

## Step 4: TF-IDF + Logistic Regression Baseline

- **Choice:** Trained a 1–2 n-gram TF-IDF vectorizer (`max_features=50000`, `sublinear_tf=True`) with Logistic Regression, tuning regularization `C` over `[1.0, 4.0, 10.0]` on the validation set.
- **Result:** `C=4.0` achieved the highest validation macro-F1 (`0.8357`) and a test macro-F1 of `0.8419` (`0.8418` accuracy) in 0.8 minutes.
- **Observation:** `Mortgage` performed strongest (`0.94` F1), whereas `Bank account` (`0.79` F1) and `Credit or prepaid card` (`0.81` F1) had the lowest F1 scores, likely due to overlapping terminology around fees, balances, and account disputes.

## Step 5: Fine-Tuned DistilBERT (`distilbert_main`)

- **Token Truncation Analysis:** On a 3,000-complaint training sample (median length `175.5` tokens, mean `262.8`, max `3,999`), `33.6%` exceeded `256` tokens and `19.4%` exceeded `384` tokens.
- **Choice:** Fine-tuned `distilbert-base-uncased` on a T4 GPU (`max_length=256`, `lr=3e-5`, `epochs=3`, `batch_size=16`, `warmup_steps=0.06`) and pushed the checkpoint to Hugging Face Hub.
- **Result:** Trained in `14.3` minutes, improving validation macro-F1 to `0.8421` (`+0.0064` over TF-IDF baseline) and test macro-F1 to `0.8474` (`0.8473` accuracy).

## Step 6: Evaluation and Error Analysis

- **Choice:** Evaluated `distilbert_main` against the TF-IDF baseline on the 4,500-complaint test set, generating normalized confusion matrices (`reports/figures/confusion_matrices.png`), per-class F1 deltas (`reports/per_class_comparison.csv`), and top misclassifications (`reports/top_errors.csv`).
- **Result:** DistilBERT improved F1 across 5 of 6 classes, led by `Bank account` (`+0.0127`, `0.7930 -> 0.8057`), while `Credit reporting` dipped slightly (`-0.0030`).
- **Error Patterns:** Total test errors dropped to 687 (out of 4,500). Confusions cluster heavily into two domain-overlapping pairs: `Bank account` vs. `Money transfer` (173 errors, e.g., ACH/Zelle disputes) and `Credit reporting` vs. `Debt collection` (131 errors, e.g., disputed collection tradelines).

## Step 7: Hyperparameter Tuning & Final Model Selection

- **Experiments Logged:** Evaluated 4 configurations in `reports/experiments.csv`: TF-IDF + Logistic Regression baseline (`val_macro_f1 = 0.8357`), DistilBERT at `max_length=256, lr=3e-5, epochs=3` (`0.8421`), DistilBERT at `max_length=384, lr=3e-5, epochs=3` (`0.8475`), and DistilBERT at `max_length=384, lr=2e-5, epochs=4` (`0.8412`).
- **Choice:** Selected `distilbert_len384` (`max_length=384`, `lr=3e-5`, `epochs=3`) as the final production model based strictly on highest validation macro-F1 (`0.8475`, `+0.0054` over `max_length=256`) and pushed it to Hugging Face Hub.
- **Result:** Extending context from `256` to `384` tokens reduced narrative truncation from `33.6%` to `19.4%` and yielded the strongest validation performance without overfitting (whereas 4 epochs at `2e-5` began overfitting validation loss).

## Step 8: Explainability with LIME

- **Choice:** Built `ComplaintExplainer` in `src/explain.py` using `LimeTextExplainer` (`num_samples=150`, `max_length=384`) over the fine-tuned Hugging Face DistilBERT checkpoint, generating 6 high-confidence correct attribution plots (one per product category) and 2 high-confidence misclassification plots in `reports/figures/`.
- **Result:** Domain-specific keywords (e.g., `mortgage`, `escrow`, `zelle`, `equifax`, `collector`, `overdraft`) drive strong positive attribution weights, while overlapping cross-product terms explain why multi-product disputes (such as a debit card or Zelle transfer linked to a checking account) trigger high-confidence errors.
