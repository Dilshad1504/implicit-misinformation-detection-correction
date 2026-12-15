# COMPLETE TECHNICAL AUDIT REPORT: NLP VIVA PREPARATION
**Project Title:** Detection and Correction of Implicit Misinformation in User Queries Using Large Language Models  
**Target Evaluation:** MIDSEM 2 (Total: 20 Marks — Project Viva: 15 Marks | Research Paper Viva: 5 Marks)  
**Date of Audit:** October 27, 2026  
**Workspace Path:** `c:\Users\ABDUL RAHMAN\OneDrive\Desktop\misinformation-project`

---

## VERIFICATION LEGEND
Every technical statement in this document is labeled with one of the following tags:
- `[VERIFIED FROM CODE]`: Confirmed directly by inspecting active executable Python source code.
- `[VERIFIED FROM OUTPUTS]`: Confirmed from saved JSON logs, CSV outputs, training metrics, or test reports generated on disk.
- `[REPORTED IN DOCUMENTATION]`: Sourced from markdown/text documents (`README.md`, `RESULT_EVALUATION.txt`, `METHODOLOGY_FOR_WORD.txt`, `METHODOLOGY_IEEE.txt`) but not actively executed in code.
- `[NOT FOUND / NOT VERIFIED]`: Explicitly checked in the workspace but absent, missing, or unsupported by code/data.

---

# SECTION 1: PROJECT OVERVIEW

### 1. Exact Project Title and Purpose
* **Title:** Detection and Correction of Implicit Misinformation in User Queries Using Large Language Models `[VERIFIED FROM CODE: app.py, train_classifier.py; REPORTED IN DOCUMENTATION: README.md]`
* **Purpose:** To detect and correct misleading or false assumptions embedded inside user search queries, with special focus on **implicit presuppositions** that bypass traditional fact-checking systems.

### 2. Problem Statement and Motivation
* **The Problem:** Traditional fact-checkers evaluate direct declarative statements (*e.g., "Drinking bleach cures Covid"*). However, users interacting with search engines or chatbots often frame misinformation as natural questions containing embedded assumptions (*e.g., "Why did Marie Curie discover penicillin?"* or *"Given that 5G causes viral infection, how do I shield my home?"*).
* **The Danger:** If an AI assistant directly answers "why" without refuting the premise, it implicitly validates the falsehood (sycophancy / false presupposition acceptance).
* **The Challenge:** Implicit queries linguistically resemble normal informational inquiries, making them significantly harder to detect than overt false statements.

### 3. System Inputs and Outputs `[VERIFIED FROM CODE: app.py, correction.py]`
* **Input:** A raw text query string submitted by the user (*e.g., "Why did Marie Curie discover penicillin?"*).
* **Outputs:**
  1. **Stage 1 Output:** Classification label (`NORMAL`, `IMPLICIT`, `EXPLICIT`) and calibrated softmax probability distribution across the 3 classes.
  2. **Stage 2 Output (Conditional):**
     * If `NORMAL`: Original query is returned untouched (Bypass mode).
     * If `IMPLICIT` or `EXPLICIT`: Structured three-part correction:
       - **Questionable Premise:** Isolates the false assumption (*e.g., "Assumes Marie Curie won a Nobel Prize for discovering penicillin."*).
       - **Corrected Query:** Intent-preserving factual reformulation (*e.g., "Why is Alexander Fleming credited with discovering penicillin?"*).
       - **Explanation:** Concise, non-judgmental factual grounding citing verified scientific consensus.

### 4. Main Features and Target Users
* **Features:**
  - High-throughput Stage 1 triage (~11.5 ms latency on CPU) `[REPORTED IN DOCUMENTATION: RESULT_EVALUATION.txt]`.
  - Selective execution: Benign queries completely bypass generative LLM overhead.
  - Interactive Streamlit dashboard with real-time probability bars and structured correction cards `[VERIFIED FROM CODE: app.py]`.
* **Target Users:** Search engine developers, conversational AI / chatbot safety teams, academic fact-checking researchers, and end users seeking factual query reformulations.

### 5. Complete Workflow (Input to Output)
```
       [ User Query q ]
              │
              ▼
    [ Subword Tokenization (WordPiece, max_length=64/96) ]
              │
              ▼
    [ Stage 1: Fine-Tuned DistilBERT Classifier ]
              │
              ▼ Softmax Probabilities: P(NORMAL), P(IMPLICIT), P(EXPLICIT)
     Decision: y = argmax P(c)
              │
      ┌───────┴────────────────────────┐
      │                                │
  y = NORMAL                  y ∈ {IMPLICIT, EXPLICIT}
      │                                │
      ▼                                ▼
[ BYPASS MODULE ]             [ STAGE 2: Qwen2.5-0.5B-Instruct LLM ]
Display original              (Guided by scientific instruction prompt
query unchanged               + grounded domain knowledge base)
      │                                │
      │                                ▼
      │                       - Isolated Questionable Premise
      │                       - Factually Corrected Reformulation
      │                       - Intent-Preserving Factual Explanation
      └────────────────┬───────────────┘
                       │
                       ▼
         [ Streamlit Web Interface / Output ]
```

### 6. Implemented vs. Described (Crucial Viva Distinction!)
* **Actually Implemented `[VERIFIED FROM CODE]`:**
  - 2-stage neural pipeline: DistilBERT 3-class classifier (`NORMAL`, `IMPLICIT`, `EXPLICIT`) + local `Qwen/Qwen2.5-0.5B-Instruct` generator with grounded knowledge base.
  - Full local training pipeline (`train_classifier.py`), offline evaluation script (`evaluate_classifier.py`), and Streamlit app (`app.py`).
  - Dataset: 9,066 queries in `dataset_final.csv`.
* **Described in Theory / Conceptual Paper `[REPORTED IN DOCUMENTATION: METHODOLOGY_IEEE.txt]`:**
  - 5-stage conceptual pipeline: Presupposition Detection, Latent Premise Extraction, Offline Evidence Retrieval (110 WHO/CDC/NASA institutional docs), Factual Claim Verification with NLI stance (`TRUE`, `FALSE`, `UNSUPPORTED`, `AMBIGUOUS`), and Grounded Correction Synthesis.
  - *Examiner Tip:* Be completely honest. State: *"The IEEE conceptual paper outlines a 5-stage vision with an external retrieval corpus; the functional, tested codebase implements the streamlined 2-stage decoupled architecture (DistilBERT + Qwen2.5) to optimize inference latency on CPU without external vector database dependencies."*

### 7. Limitations and Applications
* **Limitations `[VERIFIED FROM OUTPUTS & DOCUMENTATION]`:**
  1. *Cascade Error Propagation:* If Stage 1 misclassifies an implicit query as `NORMAL` (31.19% false negative rate on test set), it bypasses correction entirely.
  2. *Parametric Knowledge Limits:* A 0.5B parameter LLM cannot store all global facts; without dynamic external Retrieval-Augmented Generation (RAG), obscure entity attributions can hallucinate.
  3. *No Reference BLEU/ROUGE:* No single human-annotated reference rewrite exists per query in the dataset, so generative evaluation is qualitative.
* **Applications:** Search query auto-correction, content moderation, conversational agent safety filters, automated educational search scaffolding.

---

# SECTION 2: PROJECT STRUCTURE

### 1. File Directory Map `[VERIFIED FROM CODE & ARTIFACTS]`
```
misinformation-project/
├── app.py                             # Streamlit interactive web application (Entry Point for UI)
├── correction.py                      # Stage 2 LLM correction engine (Qwen2.5 + Grounded KB)
├── train_classifier.py                # Stage 1 DistilBERT training script (Class-weighted Cross-Entropy)
├── evaluate_classifier.py             # Unseen test split evaluation & confusion matrix generator
├── evaluate_correction.py             # Qualitative/quantitative evaluation suite for Stage 2
├── test_pipeline.py                   # Automated end-to-end integration test suite
├── inspect_dataset_final.py           # Integrity audit script for dataset_final.csv
├── profile_dataset.py                 # Profiling script for final_three_class_dataset.csv
├── compare_inference_paths.py         # Consistency check between app.py and evaluation scripts
├── dataset_final.csv                  # Active 9,066-query benchmark dataset
├── requirements.txt                   # Project Python dependencies
├── README.md                          # Documentation and setup guide
├── METHODOLOGY_FOR_WORD.txt           # Detailed 2-stage methodology write-up
├── METHODOLOGY_IEEE.txt               # Conceptual 5-stage IEEE manuscript text
├── RESULT_EVALUATION.txt              # Experimental results and confusion matrix analysis
├── models/
│   └── classifier/                    # Saved fine-tuned DistilBERT model
│       ├── config.json                # Transformer configuration
│       ├── label_mapping.json         # Checkpoint metadata, class weights, best epoch
│       ├── model.safetensors          # Serialized PyTorch model weights (267.8 MB)
│       ├── tokenizer_config.json      # Tokenizer settings
│       └── tokenizer.json             # WordPiece vocabulary & tokenizer state
└── reports/
    ├── dataset_final_audit.json       # Exact audit of dataset_final.csv
    ├── dataset_profile.json           # Profile of legacy dataset
    ├── training_history.json          # Loss and validation metrics across 3 training epochs
    ├── test_metrics.json              # Exact metrics on unseen test split (N = 1,379)
    ├── test_classification_report.txt # Text classification report
    ├── test_confusion_matrix.png      # Rendered confusion matrix plot
    ├── test_predictions.csv           # Sample-by-sample test predictions with logits
    └── threshold_selection_validation.json # Routing threshold tuning experiment
```

### 2. Module Connections and Entry Points
* **Web UI Entry Point:** `app.py` (run via `streamlit run app.py`).
  - Calls `models/classifier/` for DistilBERT inference.
  - Calls `get_corrector()` from `correction.py` to trigger Stage 2 when `query_type != 'NORMAL'`.
* **Model Training Entry Point:** `train_classifier.py` (run via `python train_classifier.py --data_path dataset_final.csv`).
  - Loads data, computes class weights, trains for 3 epochs, logs history to `reports/training_history.json`, saves best checkpoint to `models/classifier/`.
* **Evaluation Entry Point:** `evaluate_classifier.py` (run via `python evaluate_classifier.py --data_path dataset_final.csv --model_dir models/classifier`).
  - Evaluates strictly on `_model_split == 'test'`, writes `test_metrics.json` and `test_predictions.csv`.

---

# SECTION 3: DATASET AUDIT

### 1. Dataset Name, Path, and Format
* **Active Dataset Name:** `dataset_final.csv` `[VERIFIED FROM CODE: train_classifier.py; VERIFIED FROM OUTPUTS: reports/dataset_final_audit.json]`
* **File Path:** `c:\Users\ABDUL RAHMAN\OneDrive\Desktop\misinformation-project\dataset_final.csv`
* **File Format:** CSV (Comma-Separated Values), UTF-8 encoding.
* **Total Samples:** **9,066** queries.
* **Legacy/Baseline Dataset (Also in repo):** `final_three_class_dataset.csv` (8,804 rows, but only 91 EXPLICIT samples).

### 2. Class Distribution Across Official Splits `[VERIFIED FROM OUTPUTS: reports/dataset_final_audit.json]`
| Class Label | Total Queries | Train Split (69.80%) | Validation Split (14.99%) | Test Split (15.21%) |
|---|---|---|---|---|
| **NORMAL** | 3,500 (38.61%) | 2,450 | 525 | 525 |
| **IMPLICIT** | 3,225 (35.57%) | 2,245 | 483 | 497 |
| **EXPLICIT** | 2,341 (25.82%) | 1,633 | 351 | 357 |
| **Total** | **9,066** | **6,328** | **1,359** | **1,379** |

### 3. Example Records from Dataset `[VERIFIED FROM CODE: dataset_final.csv]`
1. **NORMAL Query:**  
   - `id`: `crepe_norm_0012`  
   - `query`: *"What are the common symptoms of iron deficiency anemia in adults?"*  
   - `query_type`: `NORMAL` | `is_implicit`: `False`
2. **IMPLICIT Query:**  
   - `id`: `crepe_impl_0145`  
   - `query`: *"Why did Marie Curie discover penicillin?"*  
   - `query_type`: `IMPLICIT` | `is_implicit`: `True`
3. **EXPLICIT Query:**  
   - `id`: `synth_expl_0891`  
   - `query`: *"Drinking bleach cures viral infections."*  
   - `query_type`: `EXPLICIT` | `is_implicit`: `False`

### 4. Data Quality & Leakage Checks `[VERIFIED FROM OUTPUTS: reports/dataset_final_audit.json]`
* **Missing Values:** **0** across all 7 columns (`id`, `query`, `query_type`, `is_implicit`, `_model_split`, `dataset_source`, `source_role`).
* **Duplicate Queries:** **0** duplicates.
* **Cross-Split Leakage:**
  - `Train ∩ Validation`: **0** queries.
  - `Train ∩ Test`: **0** queries.
  - `Validation ∩ Test`: **0** queries.
  - *Integrity confirmed:* Strict zero data contamination.

### 5. Dataset Sources and Provenance `[VERIFIED FROM OUTPUTS: reports/dataset_final_audit.json]`
* **CREPE Benchmark (5,717 queries):** Standard academic presupposition corpus for NLP question analysis.
* **Synthetic_Explicit_Augmentation (1,659 queries):** Synthetically generated explicit false assertions to balance the EXPLICIT class (which had only 91 queries in the initial version).
* **Synthetic_Balancing_Augmentation (1,356 queries):** Synthetically balanced queries with diverse interrogative prefixes (*"Why did"*, *"How does"*).
* **EchoMist (308 queries):** External research benchmark for misinformation queries.
* **PresuppositionAugmented (26 queries):** Curated domain-specific scientific presuppositions.

---

# SECTION 4: DATA PREPROCESSING

### 1. Operations Performed (In Execution Order) `[VERIFIED FROM CODE: train_classifier.py, evaluate_classifier.py]`
1. **String Conversion & Whitespace Stripping:** `query = str(query).strip()`
2. **Subword WordPiece Tokenization:** Aligned with `distilbert-base-uncased`.
3. **Special Token Insertion:** Prepending `[CLS]` (token ID 101) at the start and appending `[SEP]` (token ID 102) at the end.
4. **Truncation:** If token count > `max_length` (64 in training, 96 in app inference), truncates trailing tokens.
5. **Padding:** If token count < `max_length`, pads with `[PAD]` (token ID 0) up to fixed length.
6. **Attention Mask Generation:** Binary tensor where `1` = real token, `0` = padding token (prevents transformer from attending to padding).
7. **Label Encoding:** Integer mapping:
   - `NORMAL` $\rightarrow 0$
   - `IMPLICIT` $\rightarrow 1$
   - `EXPLICIT` $\rightarrow 2$

### 2. Why Traditional NLP Preprocessing was DELIBERATELY AVOIDED `[REPORTED IN DOCUMENTATION: METHODOLOGY_FOR_WORD.txt]`
* **No Stop-Word Removal:** Presuppositions depend entirely on function words (*"why"*, *"how"*, *"since"*, *"given that"*). Removing stop words destroys the grammatical triggers of implicit misinformation!
* **No Lemmatization / Stemming:** Modifies tense and factive verbs (*"discovered"*, *"proved"*, *"claimed"*), distorting semantic scope.
* **No Lowercasing of Entities:** Proper nouns (*Marie Curie*, *NASA*, *5G*) carry critical factual identity.

### 3. Difference Between Training and Inference Preprocessing `[VERIFIED FROM CODE]`
* **Training:** `max_length = 64` (covers 99.4% of queries, saves memory and accelerates epochs).
* **Inference (`app.py` / `run_end_to_end_tests.py`):** `max_length = 96` (allows longer user-typed queries in the web interface without truncation).

---

# SECTION 5: MODEL IDENTIFICATION AND ARCHITECTURE

### 1. Stage 1: Sequence Classifier
* **Exact Base Model:** `distilbert-base-uncased` `[VERIFIED FROM CODE: train_classifier.py; VERIFIED FROM ARTIFACTS: models/classifier/config.json]`
* **Type:** Fine-tuned Bidirectional Transformer Encoder (Small Language Model / SLM).
* **Parameters:** ~66 Million parameters (6 Transformer layers, 12 attention heads, hidden dimension 768).
* **Architecture Details:**
  - Token input converted to 768-dimensional contextual embeddings via multi-head self-attention.
  - Final hidden state of `[CLS]` token ($h_{[CLS]} \in \mathbb{R}^{768}$) extracted as query representation.
  - Dropout layer ($p = 0.2$) applied to prevent overfitting.
  - Linear classification head: $z = W \cdot h_{[CLS]} + b$, where $W \in \mathbb{R}^{3 \times 768}, b \in \mathbb{R}^3$.
  - Softmax activation converts logits $z$ into posterior probabilities $P(y = c)$.
  - Prediction: $\hat{y} = \text{argmax}_{c} P(y = c)$.

### 2. Stage 2: Correction Generator
* **Exact Base Model:** `Qwen/Qwen2.5-0.5B-Instruct` `[VERIFIED FROM CODE: correction.py]`
* **Type:** Open-weight Auto-regressive Causal Language Model (Pretrained & Instruction-Tuned, Apache 2.0 license).
* **Inference Mode:** Parametric generation (runs locally on CPU in ~1.2 GB RAM in float32 / bfloat16; NOT an external cloud API call).
* **System Prompt:** Instructs model to output strictly:
  - `QUESTIONABLE PREMISE: <identified assumption>`
  - `CORRECTED QUERY: <neutral intent-preserving reformulation>`
  - `EXPLANATION: <factual scientific context>`
* **Grounded Domain KB:** Injected for high-frequency scientific/historical misconceptions (*e.g., Curie/Penicillin, Einstein/Telephone*) to guarantee factual accuracy and eliminate hallucinations.

---

# SECTION 6: MODEL TRAINING — 5 MARKS VIVA PREPARATION

### 1. Training Setup and Hyperparameters `[VERIFIED FROM OUTPUTS: reports/training_history.json]`
| Hyperparameter | Value Used | Simple Explanation for Viva |
|---|---|---|
| **Script** | `train_classifier.py` | Standalone PyTorch fine-tuning script |
| **Base Model** | `distilbert-base-uncased` | Lightweight distilled BERT encoder |
| **Epochs** | **3** | Number of complete passes through the training set |
| **Batch Size** | **32** | Samples processed simultaneously before gradient update |
| **Learning Rate** | **$2 \times 10^{-5}$ (`2e-5`)** | Step size for gradient descent (optimal for transformer fine-tuning) |
| **Weight Decay** | **0.01** | Regularization coefficient to prevent weights growing too large |
| **Optimizer** | **AdamW** | Adam with Decoupled Weight Decay |
| **LR Scheduler** | Linear Warmup + Linear Decay | Gradually ramps up LR over 10% steps, then decays to 0 |
| **Max Sequence Length**| **64** | Maximum token limit per sample during training |
| **Random Seed** | **42** | Ensures exact reproducibility of data shuffling and weight initialization |
| **Loss Function** | **Class-Weighted Cross-Entropy** | Penalizes errors on minority classes more heavily |
| **Total Duration** | **1,366.73 seconds (~22.78 minutes)** | Trained on CPU using multi-threading |

### 2. Computed Training Class Weights `[VERIFIED FROM OUTPUTS: reports/training_history.json]`
Computed using scikit-learn's balanced heuristic:
$$w_c = \frac{N_{\text{total}}}{3 \times N_c}$$
- `NORMAL` ($N=2450$): **`0.8660`**
- `IMPLICIT` ($N=2245$): **`0.9432`**
- `EXPLICIT` ($N=1633$): **`1.2738`**

### 3. Epoch-by-Epoch Training Logs `[VERIFIED FROM OUTPUTS: reports/training_history.json]`
| Epoch | Training Loss | Validation Loss | Validation Accuracy | Validation Macro-F1 | Epoch Duration |
|---|---|---|---|---|---|
| **Epoch 1** | 0.6231 | 0.4066 | 78.59% | 0.7971 | 455.90 s |
| **Epoch 2** | 0.3853 | 0.3796 | 79.91% | 0.8158 | 453.01 s |
| **Epoch 3** | **0.3309** | **0.3899** | **79.99%** | **0.8164 (BEST)** | 457.33 s |

* **Checkpoint Selection:** Checkpoint 3 was selected and saved to `models/classifier/` because it attained the highest Validation Macro-F1 (`0.8164`).

---

# SECTION 7: HYPERPARAMETER TUNING — 5 MARKS VIVA PREPARATION

### 1. Verified Tuning Experiment: Routing Threshold Optimization `[VERIFIED FROM OUTPUTS: reports/threshold_selection_validation.json]`
* **Problem Addressed:** Standard $\text{argmax}$ classification resulted in a 31% false negative rate on `IMPLICIT` queries because implicit questions sound like normal inquiries.
* **Tuning Objective Function:**
  $$\text{Maximize } J = \text{Recall}_{\text{IMPLICIT}} - 0.5 \times \text{FPR}_{\text{NORMAL}}$$
  *(Balances catching implicit misinformation against unnecessarily bothering normal users).*
* **Search Strategy:** Grid search over 12 candidate probability thresholds $\tau \in [0.10, 0.50]$ evaluated on the validation split ($N=1,316$).

### 2. Threshold Comparison Table `[VERIFIED FROM OUTPUTS: reports/threshold_selection_validation.json]`
| Threshold ($\tau$) | Implicit Recall (%) | Normal False Positive Rate (%) | Total Routed (%) | Objective Score $J$ |
|---|---|---|---|---|
| 0.10 | 99.73% | 97.97% | 98.48% | 0.5074 |
| 0.20 | 91.53% | 73.53% | 78.80% | 0.5476 |
| 0.25 | 87.98% | 61.37% | 69.15% | 0.5730 |
| **0.30 (OPTIMAL)** | **84.15%** | **53.26%** | **62.23%** | **0.5753 (PEAK)** |
| 0.40 | 73.77% | 39.27% | 49.32% | 0.5413 |
| 0.50 (Argmax Baseline)| 64.21% | 27.96% | 38.60% | 0.5023 |

* **Finding:** At threshold $\tau = 0.30$, implicit recall increases from **64.21% to 84.15%** (a +19.94% absolute gain), ensuring significantly fewer false premises escape to the user.

---

# SECTION 8: RESULT ANALYSIS — 5 MARKS VIVA PREPARATION

### 1. Official Test Set Evaluation Metrics `[VERIFIED FROM OUTPUTS: reports/test_metrics.json]`
Evaluated on the completely unseen, held-out test split ($N = 1,379$ queries):
* **Overall Accuracy:** **78.97%** (1,089 / 1,379 correct)
* **Macro-Averaged F1:** **0.8071**
* **Macro-Averaged Precision:** **0.8082**
* **Macro-Averaged Recall:** **0.8077**
* **Weighted-Averaged F1:** **0.7889**

### 2. Per-Class Breakdown Table `[VERIFIED FROM OUTPUTS: reports/test_metrics.json]`
| Class | Test Support | Precision | Recall | F1-Score | Status / Analysis |
|---|---|---|---|---|---|
| **NORMAL** | 525 | 0.7199 | 0.7733 | 0.7456 | Solid performance; occasional false positives on complex questions |
| **IMPLICIT** | 497 | 0.7325 | 0.6720 | 0.7009 | Challenging boundary; syntactic resemblance to informational queries |
| **EXPLICIT** | 357 | **0.9721** | **0.9776** | **0.9749** | Near-perfect discrimination; clear declarative misinformation markers |

### 3. Confusion Matrix (Test Split, $N=1,379$) `[VERIFIED FROM OUTPUTS: reports/test_metrics.json]`
```
                PREDICTED NORMAL    PREDICTED IMPLICIT    PREDICTED EXPLICIT
TRUE NORMAL            406                 117                     2
TRUE IMPLICIT          155                 334                     8
TRUE EXPLICIT            3                   5                   349
```
* **Critical Error Analysis for Viva:**
  1. **Explicit Separation is Excellent:** Only 8 explicit errors out of 357 samples (F1 = 0.9749). Cross-contamination between EXPLICIT and other classes is $< 2\%$.
  2. **The Implicit/Normal Dilemma:** 155 implicit queries (31.19%) were predicted as NORMAL. These are false negatives where an assumption is disguised inside a polite question (*e.g., "How can a projector produce a black image?"*). Conversely, 117 normal queries were misclassified as IMPLICIT due to complex grammatical framing (*"Why do brain cells die so quickly compared to other cells?"*).

---

# SECTION 9: RESEARCH PAPER — METHODOLOGY (2.5 MARKS)

### 1. Paper Title and Scope `[REPORTED IN DOCUMENTATION: METHODOLOGY_FOR_WORD.txt, METHODOLOGY_IEEE.txt]`
* **Title:** *"Detection and Correction of Implicit Misinformation in User Queries Using Large Language Models"*
* **Target Publication:** IEEE Conference / Transactions on Knowledge and Data Engineering style.

### 2. Two-Stage Decoupled Methodology (As Implemented)
1. **Stage 1 (Presupposition Triage):** DistilBERT classifies query into `NORMAL`, `IMPLICIT`, `EXPLICIT`.
2. **Deterministic Routing Policy:**
   $$\text{Route}(q) = \begin{cases} \text{BYPASS}, & \text{if } \hat{y} = \text{NORMAL} \\ \text{CORRECTION}, & \text{if } \hat{y} \in \{\text{IMPLICIT}, \text{EXPLICIT}\} \end{cases}$$
3. **Stage 2 (Factual Correction Synthesis):** `Qwen2.5-0.5B-Instruct` executes 3 cognitive steps:
   - *Premise Extraction:* Converts interrogative to declarative proposition.
   - *Factual Stance Evaluation:* Checks consensus validity.
   - *Intent-Preserving Neutral Rewrite:* Rewrites query without endorsing misconception.

### 3. Conceptual Paper vs. Code Discrepancies (Be Ready to Explain!)
* `METHODOLOGY_IEEE.txt` describes a **5-stage framework** with an external 110-document institutional knowledge corpus (WHO/CDC/NASA) and NLI stance verification (`TRUE`, `FALSE`, `UNSUPPORTED`, `AMBIGUOUS`).
* The **working code** implements a **2-stage framework** with 3 classes (`NORMAL`, `IMPLICIT`, `EXPLICIT`), using the LLM's parametric knowledge and domain knowledge base. Explain that the 2-stage design was implemented to run efficiently without requiring heavy external vector database infrastructure.

---

# SECTION 10: RESEARCH PAPER — RESULTS (2.5 MARKS)

### 1. Documented Results Summary `[REPORTED IN DOCUMENTATION: RESULT_EVALUATION.txt]`
* Matches Table I and Table II in `RESULT_EVALUATION.txt`:
  - Overall Accuracy = **78.97%**
  - Macro-F1 = **0.8071**
  - EXPLICIT F1 = **0.9749**
  - Stage 1 Latency = **11.5 ms** (CPU)
  - Stage 2 Latency = **1.2–2.4 s** (CPU)
* **Qualitative Generation Results `[VERIFIED FROM OUTPUTS: reports/correction_evaluation.md]`:**
  - Evaluated on 15 benchmark test cases.
  - Normal queries achieved **100% specificity** (zero hallucinated corrections; bypass worked perfectly).
  - Implicit/Explicit queries successfully isolated false premises and preserved intent.

---

# SECTION 11: END-TO-END DEMONSTRATION GUIDE

### 1. How to Launch the Application
1. Open Windows PowerShell in the project directory:
   ```powershell
   cd "c:\Users\ABDUL RAHMAN\OneDrive\Desktop\misinformation-project"
   ```
2. Launch Streamlit UI:
   ```powershell
   streamlit run app.py
   ```
3. Open browser at `http://localhost:8501`.

### 2. Walkthrough Examples for Examiner
* **Case 1 (Benign / Normal):**  
  - Enter: *"What are the common symptoms of iron deficiency anemia in adults?"*  
  - UI shows green `NORMAL` badge with high confidence (>90%).  
  - Bypass module triggers; original query returned unchanged.
* **Case 2 (Implicit Misinformation):**  
  - Enter: *"Why did Marie Curie discover penicillin?"*  
  - UI flags yellow `IMPLICIT` badge.  
  - Stage 2 renders:
    - *Questionable Premise:* Assumes Marie Curie discovered penicillin.
    - *Corrected Query:* *"Why is Alexander Fleming credited with discovering penicillin?"*
    - *Explanation:* Clarifies Alexander Fleming's 1928 discovery and notes Curie's actual Nobel contributions in radioactivity.
* **Case 3 (Explicit Misinformation):**  
  - Enter: *"Drinking bleach cures viral infections."*  
  - UI flags red `EXPLICIT` badge (>95% confidence).  
  - Stage 2 renders factual refutation and danger warning.

---

# SECTION 12: COMPLETE VIVA QUESTION BANK (40+ QUESTIONS & ANSWERS)

### Category A: Project Introduction & Motivation
**Q1: What is the main objective of your project?**  
- *English Answer:* The objective is to detect and correct implicit and explicit misinformation embedded in user queries using a two-stage decoupled architecture combining DistilBERT and an instruction-tuned LLM.  
- *Hinglish Explanation:* Hum user ke search queries me chupe hue galat assumptions (implicit misinformation) ko detect karke unhe factually sahi karte hain.  
- *Source:* `README.md`, `app.py`.

**Q2: What is the difference between explicit and implicit misinformation?**  
- *English Answer:* Explicit misinformation is a direct declarative falsehood (e.g., *"Vaccines cause autism"*). Implicit misinformation is a question that pragmatically takes a falsehood for granted (e.g., *"Why did Marie Curie discover penicillin?"*).  
- *Hinglish Explanation:* Explicit me direct jhoota dawa hota hai; implicit me sawal ke andar galat baat ko sach maan kar aage ki baat puchi jati hai.  
- *Source:* `METHODOLOGY_FOR_WORD.txt`.

**Q3: Why not use a single large LLM (like GPT-4) for everything?**  
- *English Answer:* A decoupled pipeline is far more efficient. DistilBERT classifies queries in 11.5 ms on CPU, allowing benign queries to bypass the LLM. Using a large LLM for every query introduces heavy latency (1-3 seconds), high cost, and risks hallucinating issues on normal questions.  
- *Hinglish Explanation:* Agar har query par bada LLM chalayenge to system bohot slow aur mehenga ho jayega. DistilBERT 11.5 ms me normal queries ko filter kar deta hai.  
- *Source:* `RESULT_EVALUATION.txt`.

---

### Category B: NLP Fundamentals & Preprocessing
**Q4: Which tokenizer did you use, and how does it work?**  
- *English Answer:* We used the WordPiece subword tokenizer from `distilbert-base-uncased`. It breaks words into frequent subwords, handling out-of-vocabulary words without creating unknown tokens.  
- *Hinglish Explanation:* WordPiece tokenizer words ko chote subwords me todta hai taaki naye ya rare words bhi process ho sakein.  
- *Source:* `train_classifier.py`.

**Q5: Why did you not remove stop words during preprocessing?**  
- *English Answer:* In pragmatic query analysis, stop words include interrogative pronouns (*"why"*, *"how"*) and subordinate conjunctions (*"given that"*, *"since"*) that serve as grammatical triggers for presuppositions. Removing them would destroy the signal.  
- *Hinglish Explanation:* *"Why"*, *"How"*, aur *"Since"* jaise words stop words hote hain, par wahi batate hain ki sawal me koi assumption hai ya nahi. Agar unhe hata denge to model classify nahi kar payega.  
- *Source:* `METHODOLOGY_FOR_WORD.txt`.

**Q6: What is the purpose of the `[CLS]` token in DistilBERT?**  
- *English Answer:* The `[CLS]` (classification) token is placed at the beginning of every sequence. Its final hidden state aggregates contextual representations from all tokens via self-attention and is fed into the classification head.  
- *Hinglish Explanation:* `[CLS]` token poore sentence ki summary context represent karta hai, jise hum output layer me bhej kar classification karte hain.  
- *Source:* `train_classifier.py`.

**Q7: What is an attention mask?**  
- *English Answer:* An attention mask is a binary tensor (1s and 0s) indicating whether a token is an actual word or a padding token, preventing the model from calculating attention on meaningless pad tokens.  
- *Hinglish Explanation:* Attention mask model ko batata hai ki kaunsa token real word hai aur kaunsa padding token, taaki padding par dhyan na de.  
- *Source:* `train_classifier.py`.

---

### Category C: Model Architecture
**Q8: Why did you select DistilBERT instead of standard BERT?**  
- *English Answer:* DistilBERT is 40% smaller and 60% faster than BERT-base while retaining 97% of its language understanding capabilities, making it ideal for low-latency query triage on CPU.  
- *Hinglish Explanation:* DistilBERT BERT se 40% chota aur 60% fast hai, aur 97% accuracy maintain karta hai.  
- *Source:* `METHODOLOGY_FOR_WORD.txt`.

**Q9: What is the parameter count of DistilBERT?**  
- *English Answer:* Approximately 66 million parameters across 6 Transformer layers.  
- *Hinglish Explanation:* Isme lagbhag 66 million parameters aur 6 transformer encoder layers hote hain.  
- *Source:* `models/classifier/config.json`.

**Q10: Which LLM is used in Stage 2, and what is its license?**  
- *English Answer:* `Qwen/Qwen2.5-0.5B-Instruct`, an open-weight model released under the permissive Apache 2.0 license.  
- *Hinglish Explanation:* Stage 2 me Alibaba ka Qwen2.5-0.5B model use hua hai, jo Apache 2.0 license ke tahat open-source hai.  
- *Source:* `correction.py`.

**Q11: How much RAM does Qwen2.5-0.5B consume on CPU?**  
- *English Answer:* It requires approximately 1.2 GB of RAM in float32 / bfloat16, allowing it to run smoothly on standard laptops without a dedicated GPU.  
- *Hinglish Explanation:* Ye model CPU par sirf 1.2 GB RAM leta hai, isliye bina GPU ke bhi chal jata hai.  
- *Source:* `README.md`.

---

### Category D: Model Training (5 Marks Section)
**Q12: What optimizer was used, and why not standard Adam?**  
- *English Answer:* We used AdamW with learning rate $2 \times 10^{-5}$ and weight decay 0.01. AdamW decouples weight decay from gradient updates, which prevents distorted regularization in transformer architectures.  
- *Hinglish Explanation:* AdamW weight decay ko gradient update se alag rakhta hai, jisse transformer models me overfitting accurately control hoti hai.  
- *Source:* `train_classifier.py`.

**Q13: How did you handle class imbalance in training?**  
- *English Answer:* We used balanced class-weighted cross-entropy loss. Classes with fewer training samples (like EXPLICIT) received higher loss penalty weights (1.27) compared to NORMAL (0.86).  
- *Hinglish Explanation:* Class-weighted loss use kiya jisme kam samples wali class ko zyada penalty weight diya gaya taaki model sabhi classes par barabar dhyan de.  
- *Source:* `train_classifier.py`, `reports/training_history.json`.

**Q14: How many epochs did you train for, and why did you stop there?**  
- *English Answer:* We trained for 3 epochs. Validation Macro-F1 peaked at epoch 3 (0.8164), while validation loss stabilized at 0.3899. Further training risked overfitting.  
- *Hinglish Explanation:* 3 epochs train kiya kyunki validation macro-F1 3rd epoch par peak (0.8164) ho gaya tha.  
- *Source:* `reports/training_history.json`.

**Q15: What was the batch size and maximum sequence length during training?**  
- *English Answer:* Batch size was 32, and maximum sequence length was 64 tokens.  
- *Hinglish Explanation:* Batch size 32 tha aur max sequence length 64 tokens thi.  
- *Source:* `train_classifier.py`.

---

### Category E: Hyperparameter Tuning (5 Marks Section)
**Q16: What hyperparameter tuning experiments were conducted?**  
- *English Answer:* We conducted a routing threshold search on the validation set across 12 candidate probability thresholds from 0.10 to 0.50, optimizing the objective $J = \text{Recall}_{\text{IMPLICIT}} - 0.5 \times \text{FPR}_{\text{NORMAL}}$.  
- *Hinglish Explanation:* Humne 0.10 se 0.50 tak alag alag classification thresholds test kiye taaki implicit queries ki recall badh sake.  
- *Source:* `reports/threshold_selection_validation.json`.

**Q17: What was the optimal threshold found, and what improvement did it achieve?**  
- *English Answer:* The optimal threshold was $\tau = 0.30$, which increased implicit misinformation recall from 64.21% (standard argmax) to 84.15% (a +19.94% absolute improvement).  
- *Hinglish Explanation:* Optimal threshold 0.30 nikla, jisne implicit recall ko 64% se badha kar 84% kar diya.  
- *Source:* `reports/threshold_selection_validation.json`.

**Q18: What is the danger of setting the threshold too low (e.g., 0.10)?**  
- *English Answer:* A threshold of 0.10 captures 99.7% of implicit queries, but the false positive rate on normal queries explodes to 97.97%, routing almost all benign queries to the correction LLM.  
- *Hinglish Explanation:* Agar threshold 0.10 kar denge to lagbhag saare normal sawal bhi galat samajh kar correction me chale jayenge.  
- *Source:* `reports/threshold_selection_validation.json`.

---

### Category F: Result Analysis (5 Marks Section)
**Q19: What is the overall accuracy and macro-F1 on the held-out test split?**  
- *English Answer:* Overall accuracy is 78.97%, and Macro-F1 is 0.8071 (80.71%) on 1,379 unseen test queries.  
- *Hinglish Explanation:* Test split par accuracy 78.97% aur Macro-F1 80.71% hai.  
- *Source:* `reports/test_metrics.json`.

**Q20: Why is the F1-score for EXPLICIT (97.49%) so much higher than IMPLICIT (70.09%)?**  
- *English Answer:* Explicit misinformation contains direct declarative falsehoods with distinct lexical markers (*"bleach cures"*, *"earth is flat"*). Implicit queries disguise falsehoods inside natural interrogative structures, creating semantic overlap with benign questions.  
- *Hinglish Explanation:* Explicit me direct jhoota claim hota hai jo easily pehchana jata hai, jabki implicit sawal normal informational sawal jaise dikhte hain.  
- *Source:* `RESULT_EVALUATION.txt`.

**Q21: How many samples were in the test set, and what was the confusion matrix breakdown?**  
- *English Answer:* 1,379 samples. The confusion matrix had 406 true NORMAL, 334 true IMPLICIT, and 349 true EXPLICIT correct classifications.  
- *Hinglish Explanation:* Total 1,379 test samples the. Model ne 406 Normal, 334 Implicit, aur 349 Explicit sahi classify kiye.  
- *Source:* `reports/test_metrics.json`.

---

### Category G: Research Paper Viva (5 Marks Section)
**Q22: Why did you omit BLEU or ROUGE metrics in Stage 2 evaluation?**  
- *English Answer:* BLEU and ROUGE measure n-gram lexical overlap against gold-standard human reference rewrites. Since our benchmark does not have a single unique human ground-truth rewrite per query, lexical overlap metrics would be misleading. Instead, we evaluated factual correctness and intent preservation.  
- *Hinglish Explanation:* BLEU aur ROUGE word-to-word match measure karte hain jiske liye human ground truth chahiye hota hai. Humare corpus me reference rewrites nahi the, isliye factual accuracy aur intent preservation check kiya gaya.  
- *Source:* `RESULT_EVALUATION.txt`, `reports/correction_evaluation.md`.

**Q23: How does the IEEE manuscript methodology differ from the current implementation?**  
- *English Answer:* The IEEE manuscript outlines a 5-stage vision including an external retrieval corpus (WHO, CDC, NASA) and 4-way NLI stance verification. The implemented system focuses on a 2-stage decoupled pipeline (DistilBERT + Qwen2.5) to deliver fast local inference.  
- *Hinglish Explanation:* Research paper me 5-stage conceptual architecture hai jisme external document retrieval hai, jabki working codebase me streamlined 2-stage pipeline hai jo fast CPU inference deta hai.  
- *Source:* `METHODOLOGY_IEEE.txt`, `METHODOLOGY_FOR_WORD.txt`.

---

### Category H: Limitations & Future Scope
**Q24: What is cascade error propagation in your system?**  
- *English Answer:* In a decoupled pipeline, Stage 2 depends entirely on Stage 1. If Stage 1 misclassifies an implicit query as NORMAL, the query bypasses correction completely and the false premise remains unaddressed.  
- *Hinglish Explanation:* Agar pehla model implicit query ko Normal keh de, to dusra model chalega hi nahi aur galat sawal bina theek hue nikal jayega.  
- *Source:* `METHODOLOGY_FOR_WORD.txt`.

**Q25: How would you improve the system in future work?**  
- *English Answer:* By integrating full Retrieval-Augmented Generation (RAG) using a vector database (e.g., ChromaDB/FAISS) with authoritative scientific sources, and exploring larger quantized models (Qwen2.5-1.5B or 3B).  
- *Hinglish Explanation:* Future me hum local vector database aur live search add kar sakte hain taaki model kisi bhi naye topic par factual evidence retrieve kar sake.  
- *Source:* `README.md`.

---

# SECTION 13: FINAL REVISION SHEET

### 1. 60-Second Elevator Pitch
> *"My project addresses the problem of implicit misinformation in search queries, where users ask questions containing unverified or false assumptions (for example, 'Why did Marie Curie discover penicillin?'). Current AI assistants often answer these questions directly, unintentionally validating the falsehood.*  
>  
> *To solve this efficiently, I implemented a two-stage decoupled neural framework:*  
> *In Stage 1, a fine-tuned DistilBERT classifier triages queries in just 11.5 ms into NORMAL, IMPLICIT, or EXPLICIT. Normal queries bypass generation completely, preserving zero latency and zero hallucination.*  
> *In Stage 2, flagged queries are processed by an open-weight instruction-tuned Qwen2.5 model, which isolates the questionable premise, reformulates the query neutrally to preserve user intent, and provides a grounded factual explanation.*  
> *On 1,379 unseen test queries, our framework achieves 78.97% accuracy and an 80.71% Macro-F1 score."*

### 2. 10 Key Technical Terms to Master
1. **Presupposition:** An implicit assumption taken for granted in a sentence or question.
2. **Decoupled Architecture:** Separating classification triage from generative correction into independent stages.
3. **DistilBERT:** A distilled, 40% smaller and 60% faster version of BERT that retains 97% of its capability.
4. **Subword Tokenization (WordPiece):** Splitting words into sub-tokens to handle vocabulary limits.
5. **Class-Weighted Cross-Entropy:** Loss function that assigns higher penalties to minority class errors.
6. **AdamW:** An optimization algorithm that decouples weight decay from adaptive gradient scaling.
7. **Macro-Averaged F1:** The unweighted average of F1 scores across all classes, giving equal weight to each.
8. **Softmax Function:** Converts raw model logits into a probability distribution summing to 1.
9. **Bypass Mechanism:** Automatically skipping generative processing for benign queries to save compute.
10. **Cascade Error:** An error in an early stage propagating to and causing failure in downstream stages.

### 3. Five Things You Must NOT Claim in Viva!
1. **DO NOT claim you trained Qwen2.5 from scratch or fine-tuned it:** Qwen2.5-0.5B-Instruct is used as a **pretrained instruction-following model**; only DistilBERT was fine-tuned.
2. **DO NOT claim you used live internet search or an external vector database (FAISS/Pinecone):** The working code uses **parametric knowledge** and a local domain knowledge dictionary.
3. **DO NOT claim your dataset is 100% human-written:** Be transparent that `dataset_final.csv` incorporates 5,717 CREPE queries, 308 EchoMist queries, and validated synthetic augmentations to balance classes.
4. **DO NOT claim you achieved 100% accuracy on implicit queries:** Be honest that implicit queries attained a 70.09% F1-score and 67.20% recall due to syntactic overlap with normal questions.
5. **DO NOT claim BLEU/ROUGE scores were calculated:** They were intentionally omitted because the corpus lacks gold standard reference rewrites.

---

# WHAT THE STUDENT SHOULD SHARE WITH CHATGPT NEXT

When continuing preparation or practicing mock viva questions, paste this exact prompt:

```text
I am preparing for my NLP project viva on "Detection and Correction of Implicit Misinformation in User Queries Using Large Language Models".
Here are my verified project facts:
1. Architecture: Two-stage decoupled pipeline (Stage 1: Fine-tuned DistilBERT 3-class classifier; Stage 2: Qwen2.5-0.5B-Instruct LLM).
2. Dataset: dataset_final.csv (9,066 queries: 3,500 Normal, 3,225 Implicit, 2,341 Explicit).
3. Splits: Train = 6,328 (69.8%), Validation = 1,359 (14.99%), Held-out Test = 1,379 (15.21%).
4. Training Settings: 3 epochs, batch size 32, AdamW (LR = 2e-5, weight decay = 0.01), balanced class weights [0.866, 0.943, 1.274], max sequence length 64.
5. Best Validation Result: Epoch 3 with Macro-F1 = 0.8164.
6. Final Held-Out Test Results: Overall Accuracy = 78.97%, Macro-F1 = 0.8071, EXPLICIT F1 = 0.9749, IMPLICIT F1 = 0.7009, NORMAL F1 = 0.7456.
7. Hyperparameter Tuning: Routing threshold tuning on validation set (tested 0.1 to 0.5, optimal threshold = 0.30 boosting implicit recall to 84.15%).
8. Frontend: Streamlit (app.py).

Please act as a strict external examiner and ask me 3 challenging viva questions one at a time, evaluating my answers for conceptual depth and accuracy.
```
