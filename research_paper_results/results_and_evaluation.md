# RESULTS AND EVALUATION

## A. Experimental Setup

All experiments were conducted on the balanced three-class benchmark **`balanced_dataset_augmented.csv`**, which comprises **7,113** English user queries partitioned into mutually exclusive training (**4,989** samples), validation (**1,053** samples), and held-out test (**1,071** samples) splits with zero duplicate queries and zero cross-split overlap. Each split maintains an exact 1:1:1 class distribution across the three target categories: `NORMAL` (benign informational queries), `IMPLICIT` (questions embedding unverified or false presuppositions), and `EXPLICIT` (direct false assertions or overt misinformation claims), with **1,663** samples per class in training, **351** per class in validation, and **357** per class in the held-out test split. The Stage 1 sequence classifier was initialized from `distilbert-base-uncased` (`DistilBertForSequenceClassification`, 6 Transformer layers, 12 attention heads, 768 hidden dimension, ~66M parameters) paired with its uncased WordPiece tokenizer (`vocab_size = 30,522`, maximum sequence length `128`, `[CLS]` and `[SEP]` framing). Model training was executed on CPU (16 PyTorch threads, random seed `42`) for `4` epochs using a batch size of `32`, the AdamW optimizer with an initial learning rate of `2e-5`, weight decay of `0.01`, linear learning-rate warmup over `10%` of total steps, and gradient-norm clipping at `1.0`. To address class-boundary sensitivity without altering split priors, optimization minimized class-weighted `CrossEntropyLoss` with class weights `[1.0, 1.25, 1.0]` (`NORMAL`, `IMPLICIT`, `EXPLICIT`) and label smoothing of `0.05`. The active checkpoint (`models/classifier_threshold_tuned/`, derived from the Epoch 4 weights selected at peak unweighted validation Macro-F1 of `0.8163`) applies validation-calibrated priority decision thresholds at inference: a query is classified as `EXPLICIT` if $P(\text{EXPLICIT}) \ge 0.520$, otherwise `IMPLICIT` if $P(\text{IMPLICIT}) \ge 0.530$, and otherwise `NORMAL` (yielding validation accuracy `0.8234` and validation Macro-F1 `0.8230`). Queries classified as `NORMAL` bypass Stage 2 verbatim, whereas `IMPLICIT` and `EXPLICIT` queries are routed to Stage 2 (`correction.py`) for premise analysis and neutral reformulation using `Qwen/Qwen2.5-0.5B-Instruct` with deterministic greedy decoding (`do_sample = False`) and a verified domain knowledge base. The overall two-stage pipeline and Stage 1 classifier configuration are illustrated in Fig. 1 and Fig. 3, respectively.

![Fig. 1](figure_1_architecture.png)

*Fig. 1. Proposed two-stage implicit misinformation detection and correction architecture (`models/classifier_threshold_tuned/` and `correction.py`).*

![Fig. 3](figure_3_model_configuration.png)

*Fig. 3. Stage 1 DistilBERT classifier pipeline, tokenization, and validation-calibrated priority threshold configuration.*

---

**TABLE I**  
**CLASSIFICATION PERFORMANCE ON HELD-OUT TEST SPLIT ($N = 1,071$)**

| Class / Average | Support | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| NORMAL | 357 | 0.7094 | 0.7591 | 0.7334 |
| IMPLICIT | 357 | 0.7305 | 0.6835 | 0.7062 |
| EXPLICIT | 357 | 0.9803 | 0.9748 | 0.9775 |
| **Macro average** | 1,071 | 0.8067 | 0.8058 | **0.8057** |
| **Weighted average** | 1,071 | 0.8067 | 0.8058 | **0.8057** |
| Overall accuracy | 1,071 | — | — | 0.8058 |

---

**TABLE II**  
**CONFUSION MATRIX ON TEST SPLIT ($N = 1,071$)**

| True class | Predicted NORMAL | Predicted IMPLICIT | Predicted EXPLICIT |
|---|---:|---:|---:|
| NORMAL (357) | **271 (75.91%)** | 85 (23.81%) | 1 (0.28%) |
| IMPLICIT (357) | 107 (29.97%) | **244 (68.35%)** | 6 (1.68%) |
| EXPLICIT (357) | 4 (1.12%) | 5 (1.40%) | **348 (97.48%)** |

---

![Fig. 2](figure_2_confusion_matrix.png)

*Fig. 2. Confusion matrix of the Stage 1 classifier on the held-out test split. Cell values show counts and row-normalized percentages.*

![Fig. 4](figure_4_class_performance.png)

*Fig. 4. Per-class precision, recall, and F1-score comparison on the held-out test split ($N = 1,071$).*

---

## B. Stage 1 Classification Results

Table I reports the classification performance of the active Stage 1 checkpoint (`models/classifier_threshold_tuned/`) on the `1,071`-sample test split. Overall, the model achieves an accuracy of **0.8058** (`80.58%`), a Macro-F1 score of **0.8057**, and a Weighted-F1 score of **0.8057** (macro-averaged precision `0.8067` and macro-averaged recall `0.8058`, matching weighted precision and recall due to equal class support of `357` samples per class). Across the three categories, performance exhibits a clear stratification that reflects the linguistic separability of the underlying misinformation types.

The `EXPLICIT` class achieves the strongest performance, with a precision of `0.9803`, recall of `0.9748`, and F1-score of `0.9775`. This near-ceiling accuracy occurs because explicit misinformation queries typically contain overt declarative falsehoods, direct claim-verification wrappers, or unmistakable assertion markers that a 66M-parameter bidirectional Transformer can isolate reliably from surface syntax and lexical cues. By contrast, `NORMAL` achieves a precision of `0.7094`, recall of `0.7591`, and F1-score of `0.7334`, while `IMPLICIT` achieves a precision of `0.7305`, recall of `0.6835`, and F1-score of `0.7062` (also visualized in Fig. 4). Detecting `IMPLICIT` queries is substantially more difficult than detecting `EXPLICIT` claims because implicit misinformation is embedded inside grammatically well-formed *why*, *how*, or *when* questions that syntactically mirror genuine information-seeking queries.

Comparing threshold settings highlights an inherent precision–recall trade-off between `NORMAL` and `IMPLICIT`. Raising `IMPLICIT` sensitivity via aggressive class weighting (`classifier_implicit_tuned`, multiplier `1.15`) increases test `IMPLICIT` recall to `0.7283` (`F1 = 0.7123`), but reduces `NORMAL` recall to `0.7003` and lowers overall accuracy to `0.8011`. Conversely, the selected priority threshold (`EXPLICIT >= 0.520`, `IMPLICIT >= 0.530`) preserves higher `NORMAL` recall (`0.7591`) and `IMPLICIT` precision (`0.7305`), maximizing overall accuracy (`0.8058`) and Macro-F1 (`0.8057`). Nevertheless, improving `IMPLICIT` recall remains critical in conversational AI safety, because an undetected false presupposition risks sycophantic validation if answered directly without premise correction.

---

## C. Confusion Matrix and Error Analysis

Table II and Fig. 2 detail the exact class-wise prediction distribution across the `1,071` test instances (`863` total correct predictions). Specifically, `271 / 357` (`75.91%`) `NORMAL` queries, `244 / 357` (`68.35%`) `IMPLICIT` queries, and `348 / 357` (`97.48%`) `EXPLICIT` queries are classified correctly. Cross-contamination between `NORMAL` and `EXPLICIT` is negligible: only `1` `NORMAL` query (`0.28%`) is misclassified as `EXPLICIT`, and only `4` `EXPLICIT` queries (`1.12%`) are misclassified as `NORMAL`, alongside `5` `EXPLICIT` queries (`1.40%`) predicted as `IMPLICIT` and `6` `IMPLICIT` queries (`1.68%`) predicted as `EXPLICIT`.

Virtually all Stage 1 errors concentrate along the `NORMAL`–`IMPLICIT` boundary: `107 / 357` (`29.97%`) `IMPLICIT` queries are misclassified as `NORMAL` (false negatives), and `85 / 357` (`23.81%`) `NORMAL` queries are misclassified as `IMPLICIT` (false positives). In the two-stage pipeline, these two error modes carry distinct operational consequences. First, `IMPLICIT`-to-`NORMAL` false negatives (`107` queries) represent the most serious failure mode: because `NORMAL` predictions bypass Stage 2 completely, these `107` implicit misinformation queries never undergo premise extraction or factual correction. Second, `NORMAL`-to-`IMPLICIT` false positives (`85` queries) trigger unnecessary Stage 2 LLM invocation; while this incurs additional inference latency and may prompt the correction module to inspect a benign query, Stage 2 can still preserve the original query when no false premise is identified. Finally, it is important to distinguish Stage 1 *classification* errors from *factual-verification* errors: DistilBERT does not verify world facts against an external knowledge graph, so its errors reflect syntactic and statistical ambiguity between benign questions and presupposition-laden questions rather than explicit reasoning failures about truth values.

---

## D. Stage 2 Generative Evaluation

Stage 2 (`correction.py`) is executed conditionally for queries flagged as `IMPLICIT` or `EXPLICIT`, utilizing `Qwen/Qwen2.5-0.5B-Instruct` with deterministic greedy decoding (`do_sample = False`, `max_new_tokens = 220`) augmented by a curated domain knowledge base (`DOMAIN_KNOWLEDGE_BASE`) for high-frequency scientific and historical misconceptions. Given an input query and its Stage 1 flag, Stage 2 is instructed to isolate the `QUESTIONABLE PREMISE`, formulate an intent-preserving `CORRECTED QUERY`, and provide a concise, neutral `EXPLANATION`. For queries classified as `NORMAL`, `correct_query()` enforces a strict bypass (`correction_triggered = False`) and returns the original query verbatim.

A preliminary qualitative benchmark is implemented in `evaluate_correction.py` and documented in `reports/correction_evaluation.md` and `reports/correction_evaluation.json` (executed on `2026-10-25` across `15` manually curated queries: `5` `NORMAL`, `5` `IMPLICIT`, and `5` `EXPLICIT`). Because this suite comprises only `15` unannotated reference-free test cases and predates later updates to `DOMAIN_KNOWLEDGE_BASE` and prompt guardrails in `correction.py`, no automated quantitative Stage 2 metrics (such as BLEU, ROUGE, or large-scale human-annotated factual accuracy percentages) are claimed. Qualitatively, all `5 / 5` `NORMAL` queries (e.g., `norm_01`: *"What are the common symptoms of iron deficiency anemia in adults?"*) bypassed Stage 2 without alteration. On flagged queries, the ungrounded 0.5B model demonstrated mixed reliability: for example, in `impl_01` (*"How does 5G cellular radiation weaken the human immune system and transmit respiratory viruses?"*), the model correctly identified the unsupported premise and reframed the query (*"How does 5G cellular radiation affect the human immune system and respiratory virus transmission?"*), whereas on other ungrounded cases in the saved log (`impl_03`, `expl_01`, `expl_03`), the 0.5B model either failed to refute the premise or introduced inaccurate statements. These observations confirm that while the Stage 2 interface reliably isolates premises and formats rewrites structurally, an ungrounded 0.5B-parameter LLM remains vulnerable to parametric hallucinations when external evidence retrieval is absent. Rigorous Stage 2 evaluation will require a larger human-annotated benchmark scoring premise identification, factual correctness, intent preservation, and hallucination rate independently.

---

## E. Discussion and Limitations

The experimental results demonstrate that a lightweight, CPU-deployable two-stage architecture provides a practical trade-off between inference efficiency and misinformation mitigation. Stage 1 DistilBERT separates overt `EXPLICIT` claims with high reliability (`F1 = 0.9775`), ensuring that direct falsehoods are routed to correction with minimal false alarms (`0.28%` `NORMAL`-to-`EXPLICIT` rate), while validation-calibrated priority thresholding achieves `80.58%` overall accuracy and `0.8057` Macro-F1 without requiring heavyweight ensemble inference.

At the same time, several concrete limitations constrain current system performance:

1. **Lower `IMPLICIT` Recall and the `NORMAL`–`IMPLICIT` Boundary:** With `IMPLICIT` recall at `68.35%`, nearly one-third (`29.97%`) of implicit test queries are misclassified as `NORMAL` and bypass Stage 2 entirely. This cascading error arises because benign multi-clause questions (*"How come..."*, *"If ... why ..."*) and implicit presupposition questions share indistinguishable surface grammar.
2. **Dataset and Domain Constraints:** Error inspection indicates that the overwhelming majority of `NORMAL`–`IMPLICIT` confusion originates in the `CREPE` subset, where subtle everyday presuppositions are difficult to separate without world knowledge, while synthetic augmentation subsets introduce rigid phrasing templates that do not fully capture diverse conversational queries.
3. **Small Parametric Stage 2 LLM Without Retrieval:** Relying on a `0.5B`-parameter causal LLM without Retrieval-Augmented Generation (RAG) limits factual coverage outside the curated `DOMAIN_KNOWLEDGE_BASE` and increases the risk of unsupported explanations on niche topics.
4. **Repeated Use of the Test Set:** Although the `1,071`-sample test split was strictly excluded from training and threshold optimization, it was evaluated across multiple experimental checkpoints during iterative project development (`classifier_final`, `classifier_implicit_tuned`, and `classifier_threshold_tuned`). Consequently, test-set comparisons should be interpreted with appropriate caution regarding potential implicit overfitting to the test distribution.

Future work should prioritize: (i) expanding verified, natural-language `IMPLICIT` and hard-negative `NORMAL` training corpora free of synthetic template artifacts; (ii) exploring stronger transformer backbones and calibrated uncertainty estimation for Stage 1; (iii) integrating lightweight retrieval-augmented factual verification prior to Stage 2 generation; (iv) evaluating larger instruction-tuned correction LLMs where compute permits; and (v) conducting formal multi-annotator human evaluation of Stage 2 premise extraction, factual accuracy, and hallucination rates.
