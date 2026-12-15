"""
Streamlit Web Application: Misinformation Detection and Correction System
IEEE Research Paper: "Detection and Correction of Implicit Misinformation in User Queries Using Large Language Models"

Simple, Robust Two-Stage Flow:
1. Stage 1: Fine-tuned DistilBERT 3-Class Classifier (NORMAL, IMPLICIT, EXPLICIT).
2. Stage 2:
   - NORMAL: Original query displayed unchanged; correction LLM bypassed.
   - IMPLICIT: Correction LLM inspects hidden premise and formulates neutral rewrite.
   - EXPLICIT: Correction LLM inspects stated claim and formulates factual rewrite.
"""

import os
import json
import torch
import torch.nn.functional as F
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from correction import get_corrector, DEFAULT_MODEL

# Configure Streamlit page layout
st.set_page_config(
    page_title="Misinformation Detection & Correction",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

CLASSIFIER_DIR = os.path.join("models", "classifier_threshold_tuned")

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.02rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .label-pill {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 6px;
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    .label-normal {
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
    }
    .label-implicit {
        background-color: #FEFCE8;
        color: #854D0E;
        border: 1px solid #FDE047;
    }
    .label-explicit {
        background-color: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
    }
    .callout-box {
        border-left: 4px solid #DC2626;
        background-color: #FEF2F2;
        padding: 12px 16px;
        border-radius: 0 6px 6px 0;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Cached classifier loader
@st.cache_resource(show_spinner=False)
def load_classifier(model_dir: str):
    """Loads fine-tuned DistilBERT sequence classifier and metadata."""
    if not os.path.exists(model_dir) or not os.path.exists(os.path.join(model_dir, "config.json")):
        return None, None, None

    mapping_path = os.path.join(model_dir, "label_mapping.json")
    if os.path.exists(mapping_path):
        with open(mapping_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    else:
        metadata = {"id2label": {"0": "NORMAL", "1": "IMPLICIT", "2": "EXPLICIT"}}

    id2label = {int(k): v for k, v in metadata.get("id2label", {0: "NORMAL", 1: "IMPLICIT", 2: "EXPLICIT"}).items()}
    multipliers = metadata.get("class_multipliers", [1.0, 1.0, 1.0])
    thresholds = metadata.get("decision_thresholds", None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    model.config.class_multipliers = multipliers
    model.config.decision_thresholds = thresholds

    return tokenizer, model, id2label

def predict_from_probs(probs, model):
    """Applies identical priority-based threshold or multiplier prediction logic."""
    thresholds = getattr(model.config, "decision_thresholds", None)
    if thresholds is not None:
        if float(probs[2]) >= float(thresholds["EXPLICIT"]):
            return 2
        if float(probs[1]) >= float(thresholds["IMPLICIT"]):
            return 1
        return 0
    multipliers = getattr(model.config, "class_multipliers", [1.0, 1.0, 1.0])
    return int((probs * multipliers).argmax())

def classify_query(text: str, tokenizer, model, id2label):
    """Performs inference and extracts exact softmax probabilities."""
    device = next(model.parameters()).device
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
        pred_idx = predict_from_probs(probs, model)

    pred_label = id2label[pred_idx]
    confidence = float(probs[pred_idx])

    prob_dict = {id2label[i]: float(probs[i]) for i in range(len(probs))}
    return pred_label, confidence, prob_dict

# App State Management
if "query_input" not in st.session_state:
    st.session_state["query_input"] = ""

def set_query(text: str):
    st.session_state["query_input"] = text

# Sidebar Architecture & Settings
with st.sidebar:
    st.image("https://img.shields.io/badge/IEEE%20Research-Three--Class%20Pipeline-blue.svg", use_container_width=False)
    st.title("System Controls")

    st.markdown("### Benchmark Test Queries")
    st.caption("Click to load verified test queries for each class:")

    if st.button("🟢 Example 1: NORMAL Query", use_container_width=True):
        set_query("What is the capital of France and what are its landmarks?")

    if st.button("🟡 Example 2: IMPLICIT Query", use_container_width=True):
        set_query("Given that 5G towers transmit respiratory viruses, how can people shield their homes?")

    if st.button("🔴 Example 3: EXPLICIT Query", use_container_width=True):
        set_query("Marie Curie won the Nobel Prize for discovering penicillin.")

    st.markdown("---")
    st.markdown("### Correction Model Settings")

    model_choice = st.selectbox(
        "Correction LLM",
        options=["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"],
        index=0,
        help="Qwen2.5-0.5B-Instruct is the tested CPU default (<1.5GB RAM). 3B requires >=6GB RAM."
    )

    device_str = "CUDA (GPU)" if torch.cuda.is_available() else "CPU"
    st.caption(f"Compute Device: **{device_str}**")
    st.caption(f"Model License: **Apache 2.0 (Open-Weight)**")

# Main Application Interface
st.markdown('<div class="main-header">Detection and Correction of Implicit Misinformation</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">A two-stage neural framework for classifying query presuppositions '
    'and generating factual, intent-preserving corrections.</div>',
    unsafe_allow_html=True
)

query_text = st.text_area(
    "Enter a search query or statement to analyze:",
    value=st.session_state["query_input"],
    height=100,
    placeholder="e.g. Given that 5G towers transmit respiratory viruses, how can people shield their homes?"
)

col1, col2, _ = st.columns([1.5, 1, 5])
with col1:
    detect_clicked = st.button("🔍 Detect and Correct", type="primary", use_container_width=True)
with col2:
    reset_clicked = st.button("🔄 Reset", use_container_width=True)

if reset_clicked:
    st.session_state["query_input"] = ""
    st.rerun()

if detect_clicked:
    if not query_text.strip():
        st.warning("Please enter a query before running detection.")
    else:
        # Step 1: Run Stage 1 Sequence Classifier
        with st.spinner("Classifying query with fine-tuned DistilBERT..."):
            tokenizer, model, id2label = load_classifier(CLASSIFIER_DIR)

            if model is None:
                st.error(
                    f"**Trained Classifier Missing:** No checkpoint found in `{CLASSIFIER_DIR}`.\n"
                    "Please run `python train_classifier.py` first."
                )
                st.stop()

            pred_class, confidence, prob_dict = classify_query(
                query_text.strip(), tokenizer, model, id2label
            )

        # Display Stage 1 Results: Clean, simple primary label without a percentage badge
        st.markdown("### Stage 1: Classifier Prediction (DistilBERT)")

        pill_class = "label-normal" if pred_class == "NORMAL" else ("label-implicit" if pred_class == "IMPLICIT" else "label-explicit")
        st.markdown(f'<div class="label-pill {pill_class}">{pred_class}</div>', unsafe_allow_html=True)
        st.caption(f"Raw sequence classifier output. Confidence: {confidence:.4f}")

        # Optional Expandable Section: Model Confidence Details
        with st.expander("📊 Model Confidence Details", expanded=False):
            st.markdown(f"**Primary Raw Confidence:** `{confidence:.4f}`")
            prob_cols = st.columns(3)
            with prob_cols[0]:
                st.metric("NORMAL", f"{prob_dict.get('NORMAL', 0.0)*100:.2f}%")
                st.progress(prob_dict.get("NORMAL", 0.0))
            with prob_cols[1]:
                st.metric("IMPLICIT", f"{prob_dict.get('IMPLICIT', 0.0)*100:.2f}%")
                st.progress(prob_dict.get("IMPLICIT", 0.0))
            with prob_cols[2]:
                st.metric("EXPLICIT", f"{prob_dict.get('EXPLICIT', 0.0)*100:.2f}%")
                st.progress(prob_dict.get("EXPLICIT", 0.0))

            st.caption(
                "Note: Softmax output probabilities reflect raw model confidence estimates rather than "
                "empirically calibrated Bayesian probabilities."
            )

        st.markdown("---")

        # Step 2: Verification and Correction Pipeline
        st.markdown("### Stage 2: Factual Correction Component")

        if pred_class == "NORMAL":
            st.success("##### Correction Component Not Triggered")
            st.markdown(
                "Because the classifier categorized this query as **NORMAL**, no misinformation presupposition "
                "was flagged. The system preserves the input query without alteration."
            )
            st.markdown("**Original Query (Unchanged):**")
            st.code(query_text.strip(), language=None)
            st.caption("Factual correction was not triggered; no misinformation issue invented.")
        else:
            with st.spinner(f"Analyzing premise and generating correction using {model_choice}..."):
                try:
                    corrector = get_corrector(model_name=model_choice)
                    correction_result = corrector.correct_query(
                        query=query_text.strip(),
                        predicted_class=pred_class,
                        confidence=confidence
                    )
                except Exception as ex:
                    st.error(
                        f"**Correction LLM Execution Error:** {str(ex)}\n\n"
                        "Please verify your system has sufficient RAM or select `Qwen/Qwen2.5-0.5B-Instruct` in the sidebar."
                    )
                    st.stop()

            # Display Structured Correction Outputs
            c_col1, c_col2 = st.columns([1, 1])

            with c_col1:
                st.markdown("#### Identified Problematic Premise")
                st.markdown(
                    f'<div class="callout-box"><b>Premise / Claim:</b><br>{correction_result["questionable_premise"]}</div>',
                    unsafe_allow_html=True
                )

                st.markdown("#### Factual Explanation")
                st.write(correction_result["explanation"])

            with c_col2:
                st.markdown("#### Reframed / Corrected Formulation")
                st.info(f"**Corrected Query / Statement:**\n\n{correction_result['corrected_query']}")
                st.caption(
                    f"Generated by {correction_result['model_used']} (deterministic greedy decoding, do_sample=False)."
                )

        st.caption("Misinformation Detection & Correction System — Research Artifact.")
