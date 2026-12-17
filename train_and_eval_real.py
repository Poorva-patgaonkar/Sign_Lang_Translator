"""
Retraining and Evaluation Script for Real ISL Data.
Fine-tunes the CNN-LSTM model on real recorded samples, evaluates on a held-out real test split,
and plots the class-wise confusion matrix.
"""
import os
import sys
import glob
import json
import argparse
import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.models.cnn_lstm import SignLanguageCNNLSTM
from src.models.export import export_to_onnx, quantize_onnx_model


class SimpleDataset(Dataset):
    def __init__(self, data_list, label_list):
        self.data = data_list
        self.labels = label_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.data[idx]).float()
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


def train_and_eval_on_real_data(data_dir: str = "data", results_dir: str = "results", epochs: int = 15):
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    with open("models/label_map.json", "r", encoding="utf-8") as f:
        lm = json.load(f)
    label_to_idx = {k: int(v) for k, v in lm["label_to_idx"].items()}
    idx_to_label = {int(k): v for k, v in lm["idx_to_label"].items()}
    num_classes = len(label_to_idx)

    # 1. Search for real signer directories
    real_signers = [d for d in os.listdir(data_dir) if d.startswith("real_") and os.path.isdir(os.path.join(data_dir, d))]

    if not real_signers:
        print("\n" + "=" * 60)
        print("  NOTICE: NO REAL LANDMARK DATASETS FOUND IN 'data/'")
        print("=" * 60)
        print("The current model was trained entirely on synthetic benchmark data.")
        print("To collect real webcam samples, run:")
        print("   python src/data/collect_real_samples.py --signer real_signer_1 --samples 5")
        print("\nDisplaying held-out benchmark test set confusion matrix instead:")
        print(f"Existing Confusion Matrix: {os.path.join(results_dir, 'confusion_matrix.png')}")
        print("=" * 60 + "\n")
        return

    print(f"Found real signer datasets: {real_signers}")
    all_x = []
    all_y = []
    classes_found = set()

    for s in real_signers:
        for cls_name, cls_idx in label_to_idx.items():
            cls_folder = os.path.join(data_dir, s, cls_name)
            if os.path.exists(cls_folder):
                files = glob.glob(os.path.join(cls_folder, "*.npy"))
                for f in files:
                    arr = np.load(f).astype(np.float32)
                    all_x.append(arr)
                    all_y.append(cls_idx)
                    classes_found.add(cls_name)

    print(f"Loaded {len(all_x)} real samples across {len(classes_found)} classes: {sorted(list(classes_found))}")
    if len(all_x) < 4:
        print("Insufficient samples to train and evaluate. Need at least 4 real samples.")
        return

    # Train / test split (80% train, 20% test)
    indices = np.random.permutation(len(all_x))
    split = int(0.8 * len(all_x))
    train_idx, test_idx = indices[:split], indices[split:]

    train_x = [all_x[i] for i in train_idx]
    train_y = [all_y[i] for i in train_idx]
    test_x = [all_x[i] for i in test_idx]
    test_y = [all_y[i] for i in test_idx]

    train_loader = DataLoader(SimpleDataset(train_x, train_y), batch_size=8, shuffle=True)
    test_loader = DataLoader(SimpleDataset(test_x, test_y), batch_size=8, shuffle=False)

    # Load base model
    model = SignLanguageCNNLSTM(in_features=126, num_classes=num_classes)
    ckpt = torch.load("models/best_cnn_lstm.pt", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    print(f"\nFine-tuning model on real dataset for {epochs} epochs...")
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if ep % 5 == 0 or ep == epochs:
            print(f"  Epoch {ep:02d}/{epochs:02d} | Loss: {total_loss/len(train_loader):.4f}")

    # Evaluate on real held-out test split
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for x, y in test_loader:
            logits = model(x)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(y.cpu().numpy())

    present_classes = sorted(list(set(all_targets + all_preds)))
    target_names = [idx_to_label[i] for i in present_classes]

    cm = confusion_matrix(all_targets, all_preds, labels=present_classes)
    acc = np.mean(np.array(all_preds) == np.array(all_targets))
    print(f"\nReal Test Accuracy: {acc*100:.2f}%")

    # Plot Confusion Matrix
    os.makedirs(results_dir, exist_ok=True)
    plt.figure(figsize=(max(8, len(present_classes)), max(6, len(present_classes)*0.8)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicted Class", fontsize=11)
    plt.ylabel("True Class", fontsize=11)
    plt.title(f"Class-Wise Confusion Matrix on Real Test Data (Acc: {acc*100:.1f}%)", fontsize=13)
    plt.tight_layout()

    cm_path = os.path.join(results_dir, "confusion_matrix_real.png")
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"Saved real confusion matrix to: {cm_path}")

    # Save classification report
    report = classification_report(all_targets, all_preds, labels=present_classes, target_names=target_names, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    report_path = os.path.join(results_dir, "classification_report_real.csv")
    report_df.to_csv(report_path)
    print(f"Saved real classification report to: {report_path}\n")

    # Re-export ONNX model
    onnx_path = "models/sign_language_model.onnx"
    export_to_onnx(model, onnx_path, sequence_length=30, feature_dim=126)
    quant_path = "models/sign_language_model_quantized.onnx"
    quantize_onnx_model(onnx_path, quant_path)
    print("Updated ONNX runtime models with real-trained weights.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()

    train_and_eval_on_real_data(epochs=args.epochs)
