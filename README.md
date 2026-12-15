# Detection and Correction of Implicit Misinformation in User Queries Using Large Language Models

[![IEEE Research Project](https://img.shields.io/badge/IEEE%20Research-Reproducible-00629B.svg)](https://ieee.org)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-DistilBERT-yellow.svg)](https://huggingface.co/)
[![License: Apache 2.0](https://img.shields.io/badge/LLM%20License-Apache%202.0-green.svg)](https://www.apache.org/licenses/LICENSE-2.0)

This repository contains the complete, reproducible research implementation for the academic paper:  
**“Detection and Correction of Implicit Misinformation in User Queries Using Large Language Models.”**

---

## 1. System Overview and Research Architecture

User queries submitted to modern conversational search engines often embed subtle, unverified, or counterfactual assumptions (presuppositions). This system introduces a modular, two-stage neural framework:

```
[ User Query Input ]
         │
         ▼
[ Stage 1: DistilBERT 3-Class Classifier ] 
         │ (Trained with class-weighted cross-entropy)
         │
   ┌─────┴─────────────────────────┐
   ▼                               ▼
[ NORMAL ]                [ IMPLICIT / EXPLICIT ]
   │                               │
   │ (Bypass correction;           │ (Trigger LLM Corrector)
   │  preserve original query)     ▼
   │                      [ Stage 2: Qwen2.5 Open-Weight LLM ]
   │                               │ (Fixed scientific instruction prompt)
   │                               ▼
   │                      - Identified Problematic Premise
   │                      - Factually Corrected Formulation
   │                      - Intent-Preserving Factual Explanation
   └───────────────────────────────┬─► [ Web Interface / Report ]
```

### Core Pipeline Flow:
1. **NORMAL Queries:** The original query is displayed unchanged. The correction LLM is completely bypassed with zero hallucinated issues.
2. **IMPLICIT Queries:** The correction LLM is triggered to inspect the questionable presupposition, provide a grounded factual explanation, and generate an intent-preserving neutral rewrite.
3. **EXPLICIT Queries:** The correction LLM is triggered to inspect the overt false assertion, provide a factual counter-explanation, and generate a corrected statement.

---

## 2. Dataset Profile & Distribution

The study utilizes `dataset_final.csv` (9,066 total queries).

### Class Distribution Across Official Splits

| Split | NORMAL | IMPLICIT | EXPLICIT | Total | Percentage |
|---|---|---|---|---|---|
| **Train** | 2,450 | 2,245 | 1,633 | 6,328 | 69.80% |
| **Validation** | 525 | 483 | 351 | 1,359 | 14.99% |
| **Test (Held-out)** | 525 | 497 | 357 | 1,379 | 15.21% |
| **Total** | **3,500** | **3,225** | **2,341** | **9,066** | **100.0%** |

- **Missing Values:** 0 across all columns.
- **Duplicate Queries:** 0 duplicates.
- **Computed Training Class Weights (Balanced):**
  - `NORMAL`: `0.8610`
  - `IMPLICIT`: `0.9396`
  - `EXPLICIT`: `1.2917`

---

## 3. Classification Model Performance (Stage 1)

Model: Fine-tuned `distilbert-base-uncased` (66M parameters).  
Loss: Class-Weighted Cross-Entropy.  
Optimizer: AdamW ($\text{LR}=2\times 10^{-5}$, $\text{weight decay}=0.01$, linear warmup).  
Checkpoint Selection: Best Validation Macro-F1 (Epoch 3: `0.8221`).

### Evaluation on Held-out Test Split ($N=1,379$)

- **Overall Accuracy:** **79.70%** (1,099 / 1,379 correct)
- **Macro-Averaged F1:** **0.8131**
- **Weighted-Averaged F1:** **0.7959**

#### Per-Class Breakdown

| Class | Precision | Recall | F1-Score | Test Support |
|---|---|---|---|---|
| **NORMAL** | **0.7289** | **0.7886** | **0.7575** | 525 |
| **IMPLICIT** | **0.7407** | **0.6781** | **0.7080** | 497 |
| **EXPLICIT** | **0.9667** | **0.9748** | **0.9707** | 357 |

#### Confusion Matrix (Counts)

| True \ Predicted | NORMAL | IMPLICIT | EXPLICIT |
|---|---|---|---|
| **NORMAL** | **414** | 109 | 2 |
| **IMPLICIT** | 150 | **337** | 10 |
| **EXPLICIT** | 4 | 5 | **348** |

---

## 4. Correction Model (Stage 2)

- **Architecture:** Open-weight instruction-following LLM from the `Qwen/Qwen2.5` family (`Qwen/Qwen2.5-0.5B-Instruct` default).
- **License:** Apache 2.0 (Permissive, unrestricted academic & commercial use).
- **Memory Footprint:** Requires ~1.2 GB RAM in float32. Runs reliably on CPU environments.
- **Configurability:** Fully configurable to `Qwen/Qwen2.5-1.5B-Instruct` or `Qwen/Qwen2.5-3B-Instruct` when sufficient RAM (>= 6-8 GB) or CUDA GPU acceleration is available.
- **Fixed Scientific Correction Prompt:** Formulates neutral, intent-preserving corrections while strictly bypassing NORMAL queries.

---

## 5. Execution Instructions (Windows PowerShell)

Follow these step-by-step commands to run the project.

### Step 1: Install Dependencies
```powershell
pip install -r requirements.txt
```

### Step 2: Run Automated Tests
```powershell
python test_pipeline.py
```

### Step 3: Launch the Streamlit Web Application
```powershell
streamlit run app.py
```
The application will open automatically in your browser at **`http://localhost:8501`**.

---

## 6. Project File Structure

```
misinformation-project/
├── final_three_class_dataset.csv      # Benchmark dataset (train/val/test)
├── requirements.txt                   # Pinned project dependencies
├── profile_dataset.py                 # Dataset audit & profiling script
├── train_classifier.py                # DistilBERT sequence classifier trainer
├── evaluate_classifier.py             # Unseen test split evaluation & plot generator
├── correction.py                      # LLM correction engine (Qwen2.5 Apache 2.0)
├── evaluate_correction.py             # Correction evaluation test suite
├── test_pipeline.py                   # Automated unit test suite (NORMAL, IMPLICIT, EXPLICIT)
├── app.py                             # Clean Streamlit research web interface
├── README.md                          # Documentation and replication guide
├── models/
│   └── classifier/                    # Saved checkpoint, tokenizer & label_mapping.json
└── reports/
    ├── dataset_profile.json           # Missing values, splits, class weights
    ├── training_history.json          # Epoch loss and validation macro-F1 logs
    ├── test_metrics.json              # Final test evaluation metrics
    ├── test_classification_report.txt # Formatted IEEE classification report
    ├── test_confusion_matrix.png      # High-resolution confusion matrix heatmap
    ├── test_predictions.csv           # Itemized test predictions with softmax probabilities
    ├── correction_evaluation.json     # Itemized correction benchmark results
    └── correction_evaluation.md       # In-depth correction academic analysis
```
