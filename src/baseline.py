import json
import pathlib
import time
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline
from utils import log_run

D = pathlib.Path('data/processed')
train, val, test = (pd.read_csv(D / f'{n}.csv') for n in ['train', 'val', 'test'])
labels = json.loads((D / 'labels.json').read_text())

start = time.time()
best = None
for C in [1.0, 4.0, 10.0]:
    pipe = make_pipeline(
        TfidfVectorizer(max_features=50000, ngram_range=(1, 2),
                        stop_words='english', sublinear_tf=True),
        LogisticRegression(max_iter=1000, C=C),
    )
    pipe.fit(train['text'], train['y'])
    f1 = f1_score(val['y'], pipe.predict(val['text']), average='macro')
    print(f'C={C}: validation macro-F1 = {f1:.4f}')
    if best is None or f1 > best[0]:
        best = (f1, C, pipe)
minutes = (time.time() - start) / 60

val_f1, best_C, pipe = best
print(f'Best C = {best_C}')
pred = pipe.predict(test['text'])
print(classification_report(test['y'], pred, target_names=labels))

pathlib.Path('models').mkdir(exist_ok=True)
joblib.dump(pipe, 'models/baseline.joblib')

row = {'run': 'baseline_tfidf_logreg', 'model': 'tfidf+logreg', 'max_length': '',
       'lr': '', 'epochs': '', 'C': best_C,
       'val_macro_f1': round(float(val_f1), 4),
       'test_macro_f1': round(float(f1_score(test['y'], pred, average='macro')), 4),
       'test_accuracy': round(float(accuracy_score(test['y'], pred)), 4),
       'train_minutes': round(minutes, 1)}
log_run(row)
print(row)