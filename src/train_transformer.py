import argparse
import json
import pathlib
import time
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)
from utils import log_run

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='distilbert-base-uncased')
ap.add_argument('--run_name', default='distilbert_main')
ap.add_argument('--max_length', type=int, default=256)
ap.add_argument('--lr', type=float, default=3e-5)
ap.add_argument('--epochs', type=int, default=3)
ap.add_argument('--batch_size', type=int, default=16)
ap.add_argument('--max_train', type=int, default=0, help='smoke test: use only N training rows')
cli = ap.parse_args()

D = pathlib.Path('data/processed')
labels = json.loads((D / 'labels.json').read_text())
id2label = {i: l for i, l in enumerate(labels)}
label2id = {l: i for i, l in id2label.items()}
tok = AutoTokenizer.from_pretrained(cli.model)


def to_ds(name, n=0):
    df = pd.read_csv(D / f'{name}.csv')[['text', 'y']].rename(columns={'y': 'labels'})
    if n:
        df = df.sample(n, random_state=42)
    ds = Dataset.from_pandas(df, preserve_index=False)
    return ds.map(lambda b: tok(b['text'], truncation=True, max_length=cli.max_length),
                  batched=True)


train_ds = to_ds('train', cli.max_train)
val_ds, test_ds = to_ds('val'), to_ds('test')

model = AutoModelForSequenceClassification.from_pretrained(
    cli.model, num_labels=len(labels), id2label=id2label, label2id=label2id)


def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    return {'accuracy': accuracy_score(p.label_ids, preds),
            'macro_f1': f1_score(p.label_ids, preds, average='macro')}


args = TrainingArguments(
    output_dir=f'runs/{cli.run_name}', num_train_epochs=cli.epochs,
    learning_rate=cli.lr, per_device_train_batch_size=cli.batch_size,
    per_device_eval_batch_size=64, weight_decay=0.01, warmup_ratio=0.06,
    eval_strategy='epoch', save_strategy='epoch', save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model='macro_f1',
    fp16=torch.cuda.is_available(), seed=42, report_to='none')

trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                  data_collator=DataCollatorWithPadding(tok),
                  processing_class=tok, compute_metrics=compute_metrics)

start = time.time()
trainer.train()
minutes = (time.time() - start) / 60

val_m = trainer.evaluate(val_ds, metric_key_prefix='val')
out = trainer.predict(test_ds)
proba = softmax(out.predictions, axis=1)
test_pred = proba.argmax(axis=1)
test_acc = accuracy_score(out.label_ids, test_pred)
test_f1 = f1_score(out.label_ids, test_pred, average='macro')
print('validation:', val_m)
print(f'test accuracy {test_acc:.4f}, test macro-F1 {test_f1:.4f}')

model_dir = pathlib.Path('models') / cli.run_name
trainer.save_model(str(model_dir))
tok.save_pretrained(str(model_dir))
pathlib.Path('reports').mkdir(exist_ok=True)
np.save(f'reports/{cli.run_name}_test_proba.npy', proba)

if not cli.max_train:
    log_run({'run': cli.run_name, 'model': cli.model, 'max_length': cli.max_length,
             'lr': cli.lr, 'epochs': cli.epochs, 'C': '',
             'val_macro_f1': round(float(val_m['val_macro_f1']), 4),
             'test_macro_f1': round(float(test_f1), 4),
             'test_accuracy': round(float(test_acc), 4),
             'train_minutes': round(minutes, 1)})