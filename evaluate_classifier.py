"""
Evaluate Fine-Tuned DistilBERT Classifier on Unseen Test Split
IEEE Paper: Detection and Correction of Implicit Misinformation in User Queries Using Large Language Models
Reports: Accuracy, Macro-F1, Per-class Precision/Recall/F1, Confusion Matrix, and Prediction Export
"""

import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABEL_MAP = {"NORMAL": 0, "IMPLICIT": 1, "EXPLICIT": 2}
ID2LABEL = {0: "NORMAL", 1: "IMPLICIT", 2: "EXPLICIT"}

class QueryEvalDataset(Dataset):
    def __init__(self, queries, labels, ids, tokenizer, max_length=96):
        self.queries = list(queries)
        self.labels = list(labels)
        self.ids = list(ids)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        query = str(self.queries[idx])
        label = self.labels[idx]
        sample_id = self.ids[idx]
        encoding = self.tokenizer(
            query,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        return {
            "id": sample_id,
            "query": query,
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long)
        }

def evaluate_model(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Evaluation running on: {device}")

    # Check if model exists
    if not os.path.exists(args.model_dir):
        raise FileNotFoundError(
            f"Trained model not found at '{args.model_dir}'. Please run 'train_classifier.py' first."
        )

    # Load label mapping if present
    meta = {}
    mapping_path = os.path.join(args.model_dir, "label_mapping.json")
    if os.path.exists(mapping_path):
        with open(mapping_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
            print(f"[Model Metadata] Best Epoch: {meta.get('best_epoch')}, Val Macro-F1: {meta.get('best_val_macro_f1')}")
    thresholds = meta.get("decision_thresholds", None)
    multipliers = meta.get("class_multipliers", [1.0, 1.0, 1.0])
    if thresholds is not None:
        print(f"[Inference Policy] Priority thresholds: EXPLICIT>={thresholds['EXPLICIT']}, IMPLICIT>={thresholds['IMPLICIT']}, else NORMAL")
    elif multipliers != [1.0, 1.0, 1.0]:
        print(f"[Inference Policy] Class multipliers: {multipliers}")

    # Load tokenizer and model
    print(f"[Model] Loading weights from {args.model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)
    model.eval()

    # Load data
    print(f"[Data] Loading dataset from {args.data_path}")
    df = pd.read_csv(args.data_path)

    split_df = df[df["_model_split"] == args.split].copy()
    if len(split_df) == 0:
        raise ValueError(f"No samples found for split '{args.split}' in {args.data_path}")

    print(f"[Data] Evaluating on '{args.split}' split: {len(split_df)} samples")
    print(f"[Data] Label distribution:\n{split_df['query_type'].value_counts().to_dict()}")

    labels = [LABEL_MAP[t] for t in split_df["query_type"]]
    dataset = QueryEvalDataset(
        split_df["query"], labels, split_df["id"], tokenizer, max_length=args.max_length
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    all_ids = []
    all_queries = []
    all_true_labels = []
    all_pred_labels = []
    all_probs = []

    print("[Inference] Running model evaluation...")
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            batch_labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            if thresholds is not None:
                preds = np.zeros(len(probs), dtype=int)
                preds[probs[:, 1] >= float(thresholds["IMPLICIT"])] = 1
                preds[probs[:, 2] >= float(thresholds["EXPLICIT"])] = 2
            else:
                preds = np.argmax(probs * np.array(multipliers), axis=-1)

            all_ids.extend(batch["id"])
            all_queries.extend(batch["query"])
            all_true_labels.extend(batch_labels.cpu().numpy())
            all_pred_labels.extend(preds)
            all_probs.extend(probs)

    all_true = np.array(all_true_labels)
    all_pred = np.array(all_pred_labels)
    all_probs = np.array(all_probs)

    # Compute metrics
    acc = accuracy_score(all_true, all_pred)
    macro_f1 = f1_score(all_true, all_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_true, all_pred, average="weighted", zero_division=0)

    p_class, r_class, f1_class, support = precision_recall_fscore_support(
        all_true, all_pred, labels=[0, 1, 2], zero_division=0
    )

    cm = confusion_matrix(all_true, all_pred, labels=[0, 1, 2])
    cm_norm = confusion_matrix(all_true, all_pred, labels=[0, 1, 2], normalize="true")

    class_names = [ID2LABEL[i] for i in range(3)]

    # Detailed report dictionary
    metrics_summary = {
        "split": args.split,
        "sample_count": len(all_true),
        "overall": {
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(float(weighted_f1), 4)
        },
        "per_class": {
            class_names[i]: {
                "precision": round(float(p_class[i]), 4),
                "recall": round(float(r_class[i]), 4),
                "f1_score": round(float(f1_class[i]), 4),
                "support": int(support[i])
            }
            for i in range(3)
        },
        "confusion_matrix_raw": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 4).tolist(),
        "classes": class_names
    }

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Save JSON metrics
    metrics_file = os.path.join(args.output_dir, f"{args.split}_metrics.json")
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"[Output] Metrics saved to {metrics_file}")

    # 2. Save text classification report
    report_text = classification_report(
        all_true, all_pred, target_names=class_names, digits=4, zero_division=0
    )
    report_file = os.path.join(args.output_dir, f"{args.split}_classification_report.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(f"IEEE Research Paper Evaluation Report\n")
        f.write(f"Split: {args.split.upper()} (Unseen)\n")
        f.write("=" * 60 + "\n\n")
        f.write(report_text)
        f.write("\n\nConfusion Matrix (Rows=True, Columns=Pred):\n")
        f.write(f"{'':<12} {'NORMAL':<10} {'IMPLICIT':<10} {'EXPLICIT':<10}\n")
        for i, row in enumerate(cm):
            f.write(f"{class_names[i]:<12} {row[0]:<10} {row[1]:<10} {row[2]:<10}\n")
    print(f"[Output] Formatted report saved to {report_file}")

    # 3. Save Confusion Matrix Plot
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True
    )
    plt.title(f"Confusion Matrix ({args.split.capitalize()} Split)", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Class", fontsize=11)
    plt.ylabel("True Class", fontsize=11)
    plt.tight_layout()
    cm_plot_file = os.path.join(args.output_dir, f"{args.split}_confusion_matrix.png")
    plt.savefig(cm_plot_file, dpi=300)
    plt.close()
    print(f"[Output] Confusion matrix plot saved to {cm_plot_file}")

    # 4. Save detailed predictions CSV
    pred_df = pd.DataFrame({
        "id": all_ids,
        "query": all_queries,
        "true_label": [ID2LABEL[t] for t in all_true],
        "predicted_label": [ID2LABEL[p] for p in all_pred],
        "prob_NORMAL": np.round(all_probs[:, 0], 4),
        "prob_IMPLICIT": np.round(all_probs[:, 1], 4),
        "prob_EXPLICIT": np.round(all_probs[:, 2], 4),
        "confidence": np.round(np.max(all_probs, axis=-1), 4),
        "is_correct": all_true == all_pred
    })
    pred_csv_file = os.path.join(args.output_dir, f"{args.split}_predictions.csv")
    pred_df.to_csv(pred_csv_file, index=False)
    print(f"[Output] Predictions saved to {pred_csv_file}")

    # Console display for IEEE paper
    print("\n" + "=" * 65)
    print(f"       EVALUATION RESULTS ON {args.split.upper()} SPLIT (UNSEEN)")
    print("=" * 65)
    print(f"Overall Accuracy:  {acc * 100:.2f}%")
    print(f"Macro-Averaged F1: {macro_f1:.4f}")
    print(f"Weighted-Avg F1:   {weighted_f1:.4f}")
    print("-" * 65)
    print(f"{'Class':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<8}")
    print("-" * 65)
    for i in range(3):
        print(f"{class_names[i]:<12} {p_class[i]:<12.4f} {r_class[i]:<12.4f} {f1_class[i]:<12.4f} {support[i]:<8}")
    print("-" * 65)
    print("Confusion Matrix (Counts):")
    print(f"{'True \\ Pred':<14} {'NORMAL':<10} {'IMPLICIT':<10} {'EXPLICIT':<10}")
    for i, row in enumerate(cm):
        print(f"{class_names[i]:<14} {row[0]:<10} {row[1]:<10} {row[2]:<10}")
    print("=" * 65 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate classifier on dataset split")
    parser.add_argument("--model_dir", type=str, default=os.path.join("models", "classifier_improved"), help="Path to saved model")
    parser.add_argument("--data_path", type=str, default="balanced_dataset_7023.csv", help="Path to dataset")
    parser.add_argument("--split", type=str, default="test", choices=["test", "validation", "train"], help="Split to evaluate")
    parser.add_argument("--output_dir", type=str, default="reports", help="Reports directory")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--max_length", type=int, default=96, help="Max length")

    args = parser.parse_args()
    evaluate_model(args)
