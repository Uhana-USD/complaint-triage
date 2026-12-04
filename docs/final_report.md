# Automated Consumer Complaint Triage & Explainability

**Author:** Uhana Jyothi Chitti  
**Repository:** [github.com/Uhana-USD/complaint-triage](https://github.com/Uhana-USD/complaint-triage)  
**Model Checkpoint:** `distilbert-base-uncased` (Fine-Tuned, `max_length=384`)  
**Live Application:** Streamlit Community Cloud Deployment

---

## 1. Executive Summary

Financial institutions process high volumes of unstructured consumer complaints daily across overlapping product lines. Manual routing slows resolution timelines and increases regulatory compliance risk. This project presents an end-to-end Natural Language Processing (NLP) triage pipeline trained on 30,000 Consumer Financial Protection Bureau (CFPB) narratives across six product categories, paired with local post-hoc explainability via LIME and an interactive Streamlit web application.

- **Best Model:** Fine-tuned `distilbert-base-uncased` with a 384-token context window (`distilbert_len384`), selected strictly on validation macro-F1 (**0.8475**).
- **Test Generalization:** Achieved **0.8470 test macro-F1** and **84.69% test accuracy**, outperforming a tuned TF-IDF + Logistic Regression baseline (**0.8357** validation / **0.8419** test macro-F1).
- **Operational Interpretability:** Integrated `LimeTextExplainer` to expose token-level feature weights for every routing decision, enabling compliance and operations analysts to audit model behavior and flag multi-product disputes.

---

## 2. Dataset & Exploratory Data Analysis

### 2.1 Cohort Construction & Stratified Splitting

The dataset was curated from the public CFPB Consumer Complaint Database by filtering for records with non-empty consumer complaint narratives (`Consumer complaint narrative`) and mapping product labels into six standardized routing queues:

1. `Bank account`
2. `Credit or prepaid card`
3. `Credit reporting`
4. `Debt collection`
5. `Money transfer`
6. `Mortgage`

To eliminate class-imbalance bias during training and evaluation, 5,000 narratives were sampled per class (**30,000 total**) and partitioned using a stratified 70% / 15% / 15% split (`random_state=42`):

- **Training set:** 21,000 complaints (3,500 per class)
- **Validation set:** 4,500 complaints (750 per class)
- **Held-out test set:** 4,500 complaints (750 per class)

_(See `reports/figures/class_balance.png` for the class distribution verification.)_

### 2.2 Narrative Length Analysis & Truncation Impact

Word-count profiling (`reports/figures/length_hist.png`) revealed a strongly right-skewed distribution: while median narratives fall near ~130 words, a substantial long tail extends past 400–800 words, often containing crucial product details or escalation demands near the end of the narrative.

- Truncating inputs at `256` subword tokens clipped **33.6%** of validation narratives.
- Expanding the transformer sequence window to `384` tokens reduced truncation to **19.4%**, directly motivating our primary architectural tuning experiment.

---

## 3. Methodology & Experimental Progression

### 3.1 Baseline Architecture

As a fast, interpretable benchmark, we trained a TF-IDF (`ngram_range=(1, 2)`, sublinear term frequency) + L2-regularized Logistic Regression pipeline (`C=4.0`, `max_iter=1000`) via `src/train_baseline.py`.

### 3.2 Transformer Fine-Tuning & Hyperparameter Selection

We fine-tuned `distilbert-base-uncased` on an NVIDIA T4 GPU (`fp16` mixed precision, AdamW optimizer, linear warmup/decay, batch size 16) via `src/train_transformer.py`. All model selection decisions were governed strictly by **validation macro-F1** prior to inspecting held-out test metrics:

| Run Name                           | Architecture                            | Max Length | Learning Rate | Epochs | Val Macro-F1 | Test Macro-F1 | Test Accuracy |
| :--------------------------------- | :-------------------------------------- | :--------: | :-----------: | :----: | :----------: | :-----------: | :-----------: |
| `baseline_tfidf_logreg`            | TF-IDF (1–2 n-grams) + LogReg (`C=4.0`) |     —      |       —       |   —    |    0.8357    |    0.8419     |    0.8418     |
| `distilbert_main`                  | `distilbert-base-uncased`               |    256     |    `3e-5`     |   3    |    0.8421    |    0.8474     |    0.8473     |
| **`distilbert_len384` (Selected)** | **`distilbert-base-uncased`**           |  **384**   |  **`3e-5`**   | **3**  |  **0.8475**  |  **0.8470**   |  **0.8469**   |
| `distilbert_lr2e5_ep4`             | `distilbert-base-uncased`               |    384     |    `2e-5`     |   4    |    0.8412    |    0.8437     |    0.8436     |

**Key Experimental Takeaways:**

1. **Context Window Gain (`+0.0054` Val Macro-F1):** Increasing `max_length` from `256` to `384` raised validation macro-F1 from `0.8421` to `0.8475` (`+0.0118` over the TF-IDF baseline), confirming that preserving narrative context beyond 256 tokens yields measurable routing gains.
2. **Epoch & Learning Rate Trade-off:** Extending training to 4 epochs at `lr=2e-5` (`distilbert_lr2e5_ep4`) degraded validation macro-F1 to `0.8412`, indicating mild overfitting past epoch 3. Consequently, `distilbert_len384` was selected and published to Hugging Face Hub.

---

## 4. Quantitative & Qualitative Error Analysis

Side-by-side normalized confusion matrices (`reports/figures/confusion_matrices.png`) show strong diagonal concentration (>82–90% recall across all six queues) for `distilbert_len384`, with sharper separation than the TF-IDF baseline on context-dependent narratives.

Residual off-diagonal confusions cluster around genuine cross-product boundaries:

- **Mortgage vs. Debt collection:** Complaints involving third-party collection notices on delinquent home loans or post-forbearance servicing disputes contain overlapping terminology (`escrow`, `foreclosure`, `payments`, `collector`).
- **Bank account vs. Money transfer / Credit or prepaid card:** Unauthorized peer-to-peer transfers (e.g., Zelle) initiated from a checking account, or disputed debit/credit card charges posted to a deposit account, share transactional vocabulary across queues.

---

## 5. Explainability Analysis with LIME

To ensure routing predictions are auditable by human triage specialists, we implemented `ComplaintExplainer` (`src/explain.py`) using `LimeTextExplainer` (`num_samples=150`, `max_length=384`) and evaluated eight test-set case studies (`reports/figures/lime_*.png`):

- **High-Confidence Correct Predictions (`lime_correct_0` – `lime_correct_5`):** LIME isolates domain-specific anchor tokens with strong positive weights—such as `checking` and `overdraft` (`Bank account`), `card` and `credit` (`Credit or prepaid card`), `equifax` and `fcra` (`Credit reporting`), `collections` and `demand` (`Debt collection`), `coinbase` and `transfer` (`Money transfer`), and `escrow` and `mortgage` (`Mortgage`).
- **High-Confidence Misclassifications (`lime_error_1`, `lime_error_2`):** Inspecting the two highest-confidence test errors revealed that both were ground-truth `Debt collection` complaints predicted as `Mortgage` (`conf = 0.99`). LIME showed that mortgage-servicing tokens (`foreclosure`, `forbearance`, `escrow`, `mortgage`) strongly outweighed generic collection terms, demonstrating how LIME alerts human reviewers when a single-label prediction masks a multi-product dispute.

---

## 6. Deployment, Engineering Quality & Limitations

- **System Architecture:** Trained model artifacts are hosted on Hugging Face Hub and served via a public **Streamlit** application (`app.py`) supporting interactive model comparison (DistilBERT vs. TF-IDF baseline), class probability distributions, and live LIME token highlighting.
- **Software Verification:** Automated unit and smoke tests (`tests/test_pipeline.py`) verify label schemas, experiment logs, probability normalization, and LIME explainer execution via `pytest`.
- **Limitations & Ethical Considerations:**
  1. **De-identified PII Tokens (`XXXX`):** CFPB redactions strip dates, dollar amounts, and institution names, occasionally removing temporal cues needed to distinguish original creditor servicing from third-party debt collection.
  2. **Single-Label Formulation:** Real-world consumer complaints frequently span multiple financial products; future iterations could formulate routing as multi-label classification or add a confidence-threshold human escalation queue.
  3. **Decision-Support Scope:** The system is designed strictly as an operational triage aid with human-in-the-loop oversight rather than an autonomous compliance or legal adjudication tool.
