"""
Train DistilBERT Three-Class Sequence Classifier on dataset_final.csv
IEEE Paper: Detection and Correction of Implicit Misinformation in User Queries Using Large Language Models
Classes: NORMAL (0), IMPLICIT (1), EXPLICIT (2)

Training Specifications:
- Training split: train (6,328 samples)
- Validation split: validation (1,359 samples)
- Model selection: Peak validation macro-F1
- Class weights: Standard balanced cross-entropy (justified by slight 2450/2245/1633 distribution)
- Test split is STRICTLY untouched during training and tuning.
"""

import argparse
import json
import os
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup
)

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

LABEL_MAP = {"NORMAL": 0, "IMPLICIT": 1, "EXPLICIT": 2}
ID2LABEL = {0: "NORMAL", 1: "IMPLICIT", 2: "EXPLICIT"}

class QueryDataset(Dataset):
    def __init__(self, queries, labels, tokenizer, max_length=96):
        self.queries = list(queries)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        query = str(self.queries[idx])
        label = self.labels[idx]
        encoding = self.tokenizer(
            query,
            truncation=True,
            max_length=self.max_length
        )
        return {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "labels": int(label)
        }

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = criterion(logits, labels)
            total_loss += loss.item() * len(labels)

            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    p_class, r_class, f1_class, support = precision_recall_fscore_support(
        all_labels, all_preds, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])

    metrics = {
        "loss": round(float(avg_loss), 4),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": {
            ID2LABEL[i]: {
                "precision": round(float(p_class[i]), 4),
                "recall": round(float(r_class[i]), 4),
                "f1": round(float(f1_class[i]), 4),
                "support": int(support[i])
            }
            for i in range(3)
        },
        "confusion_matrix": cm.tolist()
    }
    return metrics

def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        threads = min(16, os.cpu_count() or 4)
        torch.set_num_threads(threads)
        print(f"[Device] CPU multi-threading enabled with {threads} threads")
    print(f"[Device] Using compute device: {device}")

    # Load dataset
    print(f"[Dataset] Loading data from {args.data_path}")
    df = pd.read_csv(args.data_path)

    # Strictly separate train and validation splits
    train_df = df[df["_model_split"] == "train"].copy()
    val_df = df[df["_model_split"] == "validation"].copy()

    print(f"[Dataset] Train samples: {len(train_df)}, Validation samples: {len(val_df)}")
    print(f"[Dataset] Train label distribution:\n{train_df['query_type'].value_counts().to_dict()}")
    print(f"[Dataset] Val label distribution:\n{val_df['query_type'].value_counts().to_dict()}")

    train_labels = [LABEL_MAP[t] for t in train_df["query_type"]]
    val_labels = [LABEL_MAP[t] for t in val_df["query_type"]]

    # Class weighting: Balanced weights computed on training set (with optional IMPLICIT boost)
    classes = np.array([0, 1, 2])
    raw_weights = compute_class_weight("balanced", classes=classes, y=np.array(train_labels))
    raw_weights[1] = raw_weights[1] * args.implicit_weight_boost
    class_weights = torch.tensor(raw_weights, dtype=torch.float).to(device)

    print("\n" + "=" * 60)
    print(f"[Class Weights] NORMAL={raw_weights[0]:.4f}, IMPLICIT={raw_weights[1]:.4f}, EXPLICIT={raw_weights[2]:.4f}")
    print("=" * 60)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    # Tokenizer & Model
    print(f"[Model] Initializing {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=args.local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL_MAP,
        ignore_mismatched_sizes=True,
        local_files_only=args.local_files_only
    ).to(device)

    # DataLoaders with dynamic padding for faster CPU execution and full max_length coverage
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_dataset = QueryDataset(train_df["query"], train_labels, tokenizer, max_length=args.max_length)
    val_dataset = QueryDataset(val_df["query"], val_labels, tokenizer, max_length=args.max_length)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    best_val_macro_f1 = -1.0
    best_epoch = -1
    best_metrics = None
    epochs_without_improvement = 0
    history = []

    print("\n" + "=" * 60)
    print(f"Starting Training: {args.epochs} epochs | Batch size: {args.batch_size} | LR: {args.learning_rate}")
    print("=" * 60)

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        train_loss = 0.0

        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item() * len(labels)

            if step % 50 == 0 or step == len(train_loader):
                elapsed = time.time() - epoch_start
                print(f"Epoch {epoch}/{args.epochs} | Step {step}/{len(train_loader)} | Batch Loss: {loss.item():.4f} | Elapsed: {elapsed:.1f}s")

        avg_train_loss = train_loss / len(train_dataset)

        # Validation evaluation
        val_metrics = evaluate(model, val_loader, criterion, device)
        epoch_duration = round(time.time() - epoch_start, 2)

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_per_class": val_metrics["per_class"],
            "val_confusion_matrix": val_metrics["confusion_matrix"],
            "epoch_duration_seconds": epoch_duration
        }
        history.append(epoch_record)

        print("-" * 60)
        print(f"Epoch {epoch} Complete in {epoch_duration}s")
        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f}")
        print(f"Val Accuracy: {val_metrics['accuracy']:.4f} | Val Macro-F1: {val_metrics['macro_f1']:.4f}")
        for cls_name, cls_m in val_metrics["per_class"].items():
            print(f"  {cls_name:<9}: Precision={cls_m['precision']:.4f}, Recall={cls_m['recall']:.4f}, F1={cls_m['f1']:.4f} (Support={cls_m['support']})")

        cm = val_metrics["confusion_matrix"]
        print(f"  Confusion Matrix: NORMAL={cm[0]}, IMPLICIT={cm[1]}, EXPLICIT={cm[2]}")
        print(f"  IMPLICIT misclassified as NORMAL: {cm[1][0]} / {val_metrics['per_class']['IMPLICIT']['support']}")
        print(f"  EXPLICIT misclassified as NORMAL: {cm[2][0]} / {val_metrics['per_class']['EXPLICIT']['support']}")
        print("-" * 60)

        # Model selection based strictly on validation Macro-F1
        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_metrics = val_metrics
            epochs_without_improvement = 0
            print(f"[Checkpoint] Validation Macro-F1 improved to {best_val_macro_f1:.4f}. Saving best model...")

            os.makedirs(args.output_dir, exist_ok=True)
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)

            mapping_info = {
                "label2id": LABEL_MAP,
                "id2label": ID2LABEL,
                "model_name": args.model_name,
                "dataset_file": args.data_path,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_macro_f1,
                "best_val_accuracy": val_metrics["accuracy"],
                "max_length": args.max_length,
                "class_weights": raw_weights.tolist(),
                "seed": args.seed,
                "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            with open(os.path.join(args.output_dir, "label_mapping.json"), "w", encoding="utf-8") as f:
                json.dump(mapping_info, f, indent=2)
        else:
            epochs_without_improvement += 1
            if args.early_stopping_patience > 0 and epochs_without_improvement >= args.early_stopping_patience:
                print(f"[Early Stopping] No validation Macro-F1 improvement for {args.early_stopping_patience} epochs. Stopping.")
                break

    total_time = round(time.time() - start_time, 2)
    print("\n" + "=" * 60)
    print(f"Training Complete! Total time: {total_time}s")
    print(f"Best Validation Macro-F1: {best_val_macro_f1:.4f} at Epoch {best_epoch}")
    print(f"Best model checkpoint saved to: {args.output_dir}")
    print("=" * 60)

    # Save training history
    os.makedirs(os.path.dirname(args.history_file), exist_ok=True)
    with open(args.history_file, "w", encoding="utf-8") as f:
        json.dump({
            "dataset": args.data_path,
            "hyperparameters": vars(args),
            "class_weights": raw_weights.tolist(),
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_macro_f1,
            "best_metrics": best_metrics,
            "total_duration_seconds": total_time,
            "epochs": history
        }, f, indent=2)
    print(f"[Report] Training history saved to {args.history_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train sequence classifier on balanced_dataset_7023.csv")
    parser.add_argument("--data_path", type=str, default="balanced_dataset_7023.csv", help="Path to CSV dataset")
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased", help="Base model")
    parser.add_argument("--output_dir", type=str, default=os.path.join("models", "classifier"), help="Directory for best model")
    parser.add_argument("--history_file", type=str, default=os.path.join("reports", "training_history.json"), help="History file")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--max_length", type=int, default=96, help="Max sequence length")
    parser.add_argument("--implicit_weight_boost", type=float, default=1.0, help="Multiplier for IMPLICIT class weight")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="Cross-entropy label smoothing")
    parser.add_argument("--local_files_only", action="store_true", help="Load base model from local cache only")
    parser.add_argument("--early_stopping_patience", type=int, default=2, help="Early stopping patience (0 to disable)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    train(args)
