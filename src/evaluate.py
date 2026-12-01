import json
import pathlib
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

D = pathlib.Path('data/processed')
R = pathlib.Path('reports')
F = R / 'figures'
F.mkdir(parents=True, exist_ok=True)

test = pd.read_csv(D / 'test.csv')
labels = json.loads((D / 'labels.json').read_text())
y_true = test['y'].to_numpy()

# 1. Load Baseline & DistilBERT test predictions
baseline = joblib.load('models/baseline.joblib')
base_pred = baseline.predict(test['text'])

bert_proba = np.load(R / 'distilbert_main_test_proba.npy')
bert_pred = bert_proba.argmax(axis=1)
bert_conf = bert_proba.max(axis=1)

# 2. Per-class comparison table
base_rep = classification_report(y_true, base_pred, target_names=labels, output_dict=True)
bert_rep = classification_report(y_true, bert_pred, target_names=labels, output_dict=True)

rows = []
for lbl in labels:
    rows.append({
        'class': lbl,
        'baseline_f1': round(base_rep[lbl]['f1-score'], 4),
        'distilbert_precision': round(bert_rep[lbl]['precision'], 4),
        'distilbert_recall': round(bert_rep[lbl]['recall'], 4),
        'distilbert_f1': round(bert_rep[lbl]['f1-score'], 4),
        'f1_delta': round(bert_rep[lbl]['f1-score'] - base_rep[lbl]['f1-score'], 4),
        'support': int(bert_rep[lbl]['support']),
    })

comp_df = pd.DataFrame(rows)
comp_df.to_csv(R / 'per_class_comparison.csv', index=False)
print('\n=== Per-Class Test Comparison ===')
print(comp_df.to_string(index=False))

# 3. Side-by-side Confusion Matrices (Normalized by True Class)
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, preds, title in [
    (axes[0], base_pred, 'TF-IDF + LogReg Baseline'),
    (axes[1], bert_pred, 'DistilBERT (max_length=256)'),
]:
    cm = confusion_matrix(y_true, preds, normalize='true')
    disp = ConfusionMatrixDisplay(cm, display_labels=labels)
    disp.plot(ax=ax, cmap='Blues', values_format='.2f', colorbar=False, xticks_rotation=30)
    ax.set_title(title)

plt.tight_layout()
plt.savefig(F / 'confusion_matrices.png', dpi=200)
plt.close()

# 4. Top Confused Pairs & High-Confidence Errors
cm_raw = confusion_matrix(y_true, bert_pred)
np.fill_diagonal(cm_raw, 0)
pairs = []
for i in range(len(labels)):
    for j in range(len(labels)):
        if cm_raw[i, j] > 0:
            pairs.append({
                'true_label': labels[i],
                'predicted_label': labels[j],
                'count': int(cm_raw[i, j]),
            })
pairs_df = pd.DataFrame(pairs).sort_values('count', ascending=False)
pairs_df.to_csv(R / 'confused_pairs.csv', index=False)
print('\n=== Top 8 Confused Class Pairs (DistilBERT) ===')
print(pairs_df.head(8).to_string(index=False))

errors = test.copy()
errors['true_label'] = [labels[i] for i in y_true]
errors['pred_label'] = [labels[i] for i in bert_pred]
errors['confidence'] = bert_conf.round(4)
errors['text_len_words'] = errors['text'].str.split().str.len()
errors = errors[errors['y'] != bert_pred].sort_values('confidence', ascending=False)
errors[['true_label', 'pred_label', 'confidence', 'text_len_words', 'text']].head(30).to_csv(
    R / 'top_errors.csv', index=False
)
print(f'\nSaved {len(errors)} total DistilBERT test errors to reports/top_errors.csv')
