import json
import pathlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from lime.lime_text import LimeTextExplainer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HF_MODEL_ID = "Uhana/complaint-distilbert"
MAX_LENGTH = 384

D = pathlib.Path("data/processed")
F = pathlib.Path("reports/figures")
F.mkdir(parents=True, exist_ok=True)


class ComplaintExplainer:
    def __init__(self, model_id: str = HF_MODEL_ID, max_length: int = MAX_LENGTH):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.max_length = max_length
        self.labels = json.loads((D / "labels.json").read_text())
        self.explainer = LimeTextExplainer(class_names=self.labels)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        all_probs = []
        batch_size = 16
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            enc = self.tokenizer(
                batch,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
        return np.vstack(all_probs)

    def explain_text(self, text: str, num_features: int = 8, num_samples: int = 120):
        probs = self.predict_proba([text])[0]
        pred_idx = int(probs.argmax())
        exp = self.explainer.explain_instance(
            text,
            self.predict_proba,
            num_features=num_features,
            num_samples=num_samples,
            labels=(pred_idx,),
        )
        weights = exp.as_list(label=pred_idx)
        return {
            "pred_idx": pred_idx,
            "pred_label": self.labels[pred_idx],
            "probabilities": {self.labels[i]: float(probs[i]) for i in range(len(self.labels))},
            "weights": weights,
            "explanation": exp,
        }


def save_lime_plot(weights: list[tuple[str, float]], title: str, out_path: pathlib.Path):
    tokens = [w[0] for w in weights][::-1]
    scores = [w[1] for w in weights][::-1]
    colors = ["#2b7bba" if s >= 0 else "#d95f02" for s in scores]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(tokens, scores, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("LIME Local Feature Weight")
    ax.set_title(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


if __name__ == "__main__":
    test = pd.read_csv(D / "test.csv")
    proba = np.load("reports/distilbert_len384_test_proba.npy")
    preds = proba.argmax(axis=1)
    confs = proba.max(axis=1)

    ce = ComplaintExplainer()

    # 1. Six high-confidence correct examples (one per class)
    for cls_idx, cls_name in enumerate(ce.labels):
        mask = (test["y"] == cls_idx) & (preds == cls_idx) & (test["text"].str.len() < 900)
        subset = test[mask].assign(conf=confs[mask]).sort_values("conf", ascending=False)
        sample_text = subset.iloc[0]["text"]
        res = ce.explain_text(sample_text, num_features=8, num_samples=150)
        safe_name = cls_name.lower().replace(" ", "_")
        out = F / f"lime_correct_{cls_idx}_{safe_name}.png"
        save_lime_plot(
            res["weights"],
            f"Correct: {cls_name} (conf={res['probabilities'][cls_name]:.2f})",
            out,
        )
        print(f"Saved {out} -> top tokens: {res['weights'][:3]}")

    # 2. Two high-confidence misclassified examples
    err_mask = (test["y"] != preds) & (test["text"].str.len() < 900)
    err_subset = (
        test[err_mask]
        .assign(pred=preds[err_mask], conf=confs[err_mask])
        .sort_values("conf", ascending=False)
    )
    for k in range(2):
        row = err_subset.iloc[k]
        true_lbl = ce.labels[int(row["y"])]
        pred_lbl = ce.labels[int(row["pred"])]
        res = ce.explain_text(row["text"], num_features=8, num_samples=150)
        out = F / f"lime_error_{k+1}.png"
        save_lime_plot(
            res["weights"],
            f"Error #{k+1}: Pred={pred_lbl} ({res['probabilities'][pred_lbl]:.2f}) | True={true_lbl}",
            out,
        )
        print(f"Saved {out} -> top tokens: {res['weights'][:3]}")
