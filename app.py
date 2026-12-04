import html
import json
import pathlib
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from src.explain import ComplaintExplainer

HF_MODEL_ID = "Uhana/complaint-distilbert"
LABELS_PATH = pathlib.Path("data/processed/labels.json")
BASELINE_PATH = pathlib.Path("models/baseline.joblib")

st.set_page_config(
    page_title="Consumer Complaint Triage",
    page_icon="📨",
    layout="wide",
)

SAMPLE_COMPLAINTS = {
    "Select a sample complaint...": "",
    "Credit reporting (inaccurate late payment)": (
        "I have disputed an inaccurate 30-day late payment reported on my Equifax and TransUnion "
        "credit reports multiple times. I sent proof of on-time bank statements, yet the bureau "
        "verified the false entry without conducting a reasonable investigation under the FCRA."
    ),
    "Debt collection (unverified medical debt)": (
        "A third-party debt collector keeps calling my workplace demanding payment for an old "
        "hospital bill I never owed. When I requested written debt validation within 30 days, "
        "they refused to send itemized documentation and threatened to garnish my wages."
    ),
    "Mortgage (escrow & forbearance error)": (
        "My mortgage servicer miscalculated my annual property tax escrow analysis and doubled my "
        "monthly payment without notice. After exiting COVID forbearance, they failed to apply my "
        "trial modification payments properly and sent a pre-foreclosure default letter."
    ),
    "Money transfer (unauthorized Zelle transfer)": (
        "Someone gained access to my mobile banking profile and initiated two unauthorized Zelle "
        "transfers totaling $1,450 to an unknown recipient. I reported the fraud immediately, but "
        "the bank denied my Regulation E claim."
    ),
    "Bank account (unexpected overdraft fees)": (
        "My checking account was charged four consecutive $35 overdraft fees in a single day "
        "because the bank reordered pending debit card transactions from highest to lowest instead "
        "of chronological order."
    ),
    "Credit or prepaid card (billing dispute)": (
        "I was billed $620 on my credit card for airline tickets canceled by the carrier. I filed "
        "a timely billing dispute with supporting cancellation emails, but the card issuer closed "
        "the investigation in the merchant's favor."
    ),
}


@st.cache_resource
def load_distilbert_explainer():
    return ComplaintExplainer(model_id=HF_MODEL_ID, max_length=384)


@st.cache_resource
def load_baseline_model():
    labels = json.loads(LABELS_PATH.read_text())
    model = joblib.load(BASELINE_PATH) if BASELINE_PATH.exists() else None
    return model, labels


def render_highlighted_text(text: str, weights: list[tuple[str, float]]) -> str:
    weight_map = {tok.lower(): w for tok, w in weights}
    max_abs = max((abs(w) for w in weight_map.values()), default=1.0) or 1.0
    parts = []
    for raw_word in text.split():
        clean = "".join(ch for ch in raw_word.lower() if ch.isalnum())
        escaped = html.escape(raw_word)
        if clean in weight_map:
            w = weight_map[clean]
            alpha = min(0.55, 0.15 + 0.40 * (abs(w) / max_abs))
            bg = f"rgba(43, 123, 186, {alpha:.2f})" if w >= 0 else f"rgba(217, 95, 2, {alpha:.2f})"
            parts.append(
                f'<span style="background-color:{bg}; padding:2px 4px; border-radius:4px;" '
                f'title="LIME weight: {w:+.3f}">{escaped}</span>'
            )
        else:
            parts.append(escaped)
    return " ".join(parts)


st.title("📨 Consumer Complaint Automated Triage & Explainability")
st.markdown(
    "Classify consumer financial narratives into **6 routing queues** and inspect word-level "
    "**LIME attributions** behind each routing decision."
)

with st.sidebar:
    st.header("Settings")
    model_choice = st.radio(
        "Model Backend",
        ["DistilBERT (Fine-Tuned, max_length=384)", "TF-IDF + Logistic Regression (Baseline)"],
    )
    run_lime = st.checkbox("Generate LIME explanation (DistilBERT)", value=True)
    num_features = st.slider("Top LIME tokens", min_value=4, max_value=12, value=8)
    lime_samples = st.slider("LIME perturbation samples", min_value=50, max_value=200, value=100, step=25)
    st.divider()
    st.caption("Validation Macro-F1: DistilBERT **0.8475** vs. Baseline **0.8357**")

selected_sample = st.selectbox("Load an example complaint:", list(SAMPLE_COMPLAINTS.keys()))
default_text = SAMPLE_COMPLAINTS[selected_sample]
complaint_text = st.text_area(
    "Consumer Complaint Narrative",
    value=default_text,
    height=170,
    placeholder="Paste a consumer complaint narrative here...",
)

if st.button("Classify & Explain", type="primary"):
    if not complaint_text.strip():
        st.warning("Please enter or select a complaint narrative first.")
    else:
        if model_choice.startswith("DistilBERT"):
            with st.spinner("Running DistilBERT inference..."):
                explainer = load_distilbert_explainer()
                probs = explainer.predict_proba([complaint_text])[0]
                labels = explainer.labels
        else:
            baseline_model, labels = load_baseline_model()
            if baseline_model is None:
                st.error("Baseline model file `models/baseline.joblib` not found.")
                st.stop()
            probs = baseline_model.predict_proba([complaint_text])[0]

        pred_idx = int(np.argmax(probs))
        pred_label = labels[pred_idx]
        pred_conf = float(probs[pred_idx])

        col1, col2 = st.columns([1.1, 1.2])
        with col1:
            st.subheader("Routing Decision")
            st.metric(label="Predicted Department", value=pred_label, delta=f"{pred_conf:.1%} confidence")

            prob_df = pd.DataFrame({"Category": labels, "Probability": probs}).sort_values(
                "Probability", ascending=True
            )
            fig, ax = plt.subplots(figsize=(6.5, 3.6))
            bars = ax.barh(prob_df["Category"], prob_df["Probability"], color="#2b7bba")
            bars[-1].set_color("#1b4f72")
            ax.set_xlim(0, 1.05)
            ax.set_xlabel("Predicted Probability")
            ax.set_title("Class Probability Distribution")
            for bar, val in zip(bars, prob_df["Probability"]):
                ax.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.1%}", va="center", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col2:
            st.subheader("LIME Word-Level Explanation")
            if model_choice.startswith("DistilBERT") and run_lime:
                with st.spinner("Computing LIME attributions..."):
                    res = explainer.explain_text(
                        complaint_text, num_features=num_features, num_samples=lime_samples
                    )
                weights = res["weights"]
                tokens = [w[0] for w in weights][::-1]
                scores = [w[1] for w in weights][::-1]
                colors = ["#2b7bba" if s >= 0 else "#d95f02" for s in scores]

                fig2, ax2 = plt.subplots(figsize=(6.5, 3.6))
                ax2.barh(tokens, scores, color=colors)
                ax2.axvline(0, color="black", linewidth=0.8)
                ax2.set_xlabel("LIME Feature Weight (+ supports predicted class)")
                ax2.set_title(f"Top {num_features} Influential Words for '{pred_label}'")
                plt.tight_layout()
                st.pyplot(fig2)
                plt.close(fig2)

                st.markdown("**Highlighted Narrative** *(blue = supports prediction, orange = opposes)*:")
                st.markdown(
                    f'<div style="line-height:1.8; padding:12px; border:1px solid #ddd; border-radius:8px;">'
                    f'{render_highlighted_text(complaint_text, weights)}</div>',
                    unsafe_allow_html=True,
                )
            elif not model_choice.startswith("DistilBERT"):
                st.info("Switch to **DistilBERT** in the sidebar to view LIME token attributions.")
            else:
                st.info("Enable **Generate LIME explanation** in the sidebar to inspect word weights.")
