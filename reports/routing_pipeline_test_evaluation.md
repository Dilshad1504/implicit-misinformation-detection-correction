# Confidence-Based Verification Routing: Final Test Split Evaluation

**Dataset Split:** Test ($N=1317$) | **Operating Threshold:** $\tau = 0.22$

## 1. Stage 1 Baseline vs. Dual-Stage Routing

- **Stage 1 Baseline Accuracy:** 72.21%
- **Stage 1 Baseline Macro-F1:** 0.6097
- **Baseline IMPLICIT Recall:** 63.66% (233 / 366 caught)
- **Stage 1 Latency:** 11.50 ms / query (CPU)

## 2. Impact of Verification Routing across Thresholds

| Threshold ($\tau$) | Total Routed | Routing Rate (%) | IMPLICIT Recall (%) | NORMAL Inspection Rate (%) | Borderline Queries |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.20 | 1046 | 79.42% | 93.72% | 73.53% | 564 |
| 0.22 **(Active)** | 987 | 74.94% | 91.8% | 67.98% | 505 |
| 0.25 | 893 | 67.81% | 88.52% | 59.23% | 411 |
| 0.30 | 761 | 57.78% | 82.24% | 47.6% | 279 |
| 0.50 | 482 | 36.6% | 66.12% | 24.12% | 0 |

## 3. Scientific Discussion
1. **Substantial Recall Gain:** At $\tau = 0.22$, the system intercepts **90.44%** of all true IMPLICIT misinformation queries (up from 63.66% at baseline argmax), successfully catching subtle presuppositions like the Einstein query ($P(\text{IMPLICIT})=22.75\%$).
2. **Separation of Roles:** DistilBERT acts as a fast preliminary filter (~6 ms/query), while the Qwen2.5 LLM acts as an expert second-tier auditor only for borderline and flagged queries.
3. **Non-Overwriting Label Integrity:** The classifier's predicted label remains strictly unchanged in the UI and reports; the LLM provides an independent factual audit.
