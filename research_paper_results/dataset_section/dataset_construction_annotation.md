# DATASET CONSTRUCTION AND ANNOTATION PROTOCOL

## A. Dataset Overview

To support Stage 1 DistilBERT classification and conditional Stage 2 correction, experiments use `balanced_dataset_augmented.csv`, comprising 7,113 English user queries with zero missing values. Queries are divided equally across three mutually exclusive classes (2,371 examples each): `NORMAL`, `IMPLICIT`, and `EXPLICIT`, establishing uniform class priors.

## B. Dataset Sources and Construction

The corpus extends the 7,023-record `balanced_dataset_7023.csv` dataset, combining `CREPE` (3,952), `EchoMist` (246), and `PresuppositionAugmented` (17) with `Synthetic_Explicit_Augmentation` (1,659) and `Synthetic_Balancing_Augmentation` (1,149) to balance all three classes at 2,341 records. Additionally, 90 verified `Verified_Question_Premise_Augmentation` examples (30 per class) were appended exclusively to the training split for entity-paired coverage.

## C. Annotation and Class Labeling

Operational labels define `NORMAL` queries as benign inquiries bypassing Stage 2, `IMPLICIT` queries as questions embedding false presuppositions, and `EXPLICIT` queries as overt false assertions. Labels derive from source benchmarks, rule-based synthesis, and manual verification of the 90 augmentation queries; no formal inter-annotator agreement (e.g., Cohen's Kappa) was measured.

## D. Dataset Splitting and Leakage Prevention

The dataset uses disjoint training (4,989; 70.14%), validation (1,053; 14.80%), and testing (1,071; 15.06%) splits preserving exact 1:1:1 class balance (Table I). Integrity checks verified zero exact or normalized duplicates and zero string-level cross-split overlap, supporting unbiased generalization evaluation; semantic similarity filtering was not performed.

**TABLE I**  
**CLASS-WISE DATASET DISTRIBUTION ACROSS SPLITS (`balanced_dataset_augmented.csv`)**

| Class | Training (70.14%) | Validation (14.80%) | Testing (15.06%) | Total |
|---|---:|---:|---:|---:|
| NORMAL | 1,663 | 351 | 357 | 2,371 |
| IMPLICIT | 1,663 | 351 | 357 | 2,371 |
| EXPLICIT | 1,663 | 351 | 357 | 2,371 |
| **Total** | **4,989** | **1,053** | **1,071** | **7,113** |
