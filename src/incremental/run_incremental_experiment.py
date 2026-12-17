"""
Catastrophic Forgetting and Incremental Rehearsal Experiment.
Measures old-class retention before and after adding new classes,
comparing Naive Fine-Tuning vs. Exemplar Rehearsal Continual Learning.
"""
import os
import sys
import copy
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.dataset import get_signer_independent_splits, ISLDataset
from src.models.cnn_lstm import SignLanguageCNNLSTM
from src.incremental.rehearsal import ExemplarMemoryBuffer, extend_model_classifier, run_continual_training_step


def run_experiment(config_path: str = "config.yaml", results_dir: str = "results"):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_dir = cfg["paths"]["data_dir"]
    models_dir = cfg["paths"]["models_dir"]
    os.makedirs(results_dir, exist_ok=True)

    all_classes = (
        cfg["vocabulary"]["static_alphabets"] +
        cfg["vocabulary"]["static_digits"] +
        cfg["vocabulary"]["dynamic_words"]
    )

    # Let base classes be first 45, and new classes be the remaining 6 classes
    base_classes = all_classes[:45]
    new_classes = all_classes[45:]
    print(f"Base classes: {len(base_classes)} | Incremental classes to add: {len(new_classes)} ({new_classes})")

    # Load test dataset for evaluation
    _, _, test_ds_all, label_to_idx, _ = get_signer_independent_splits(
        data_dir=data_dir,
        classes=all_classes,
        train_signers=cfg["data"]["signers"]["train"],
        val_signers=cfg["data"]["signers"]["val"],
        test_signers=cfg["data"]["signers"]["test"],
        augment_train=False
    )

    # Load trained base model
    base_model = SignLanguageCNNLSTM(in_features=126, num_classes=len(all_classes))
    ckpt = torch.load(os.path.join(models_dir, "best_cnn_lstm.pt"), map_location="cpu", weights_only=False)
    base_model.load_state_dict(ckpt["model_state_dict"])
    base_model.eval()

    # Pre-populate exemplar buffer from training signers for base classes
    buffer = ExemplarMemoryBuffer(max_exemplars_per_class=6)
    train_signers = cfg["data"]["signers"]["train"]

    for c_idx, c_name in enumerate(base_classes):
        seqs = []
        for s in train_signers:
            cls_dir = os.path.join(data_dir, s, c_name)
            if os.path.exists(cls_dir):
                for fname in os.listdir(cls_dir)[:2]:
                    seqs.append(np.load(os.path.join(cls_dir, fname)))
        buffer.add_exemplars(c_idx, seqs)

    # Gather training sequences for the new classes
    new_train_x = []
    new_train_y = []
    for c_idx_offset, c_name in enumerate(new_classes):
        actual_class_idx = 45 + c_idx_offset
        for s in train_signers:
            cls_dir = os.path.join(data_dir, s, c_name)
            if os.path.exists(cls_dir):
                for fname in os.listdir(cls_dir):
                    new_train_x.append(np.load(os.path.join(cls_dir, fname)))
                    new_train_y.append(actual_class_idx)

    # Evaluation helper
    def evaluate_retention(eval_model, loader):
        eval_model.eval()
        preds = []
        targets = []
        for x, y in loader:
            logits = eval_model(x)
            p = torch.argmax(logits, dim=-1)
            preds.extend(p.cpu().numpy().tolist())
            targets.extend(y.numpy().tolist())
        preds = np.array(preds)
        targets = np.array(targets)

        old_mask = targets < 45
        new_mask = targets >= 45

        old_acc = accuracy_score(targets[old_mask], preds[old_mask]) if np.any(old_mask) else 0.0
        new_acc = accuracy_score(targets[new_mask], preds[new_mask]) if np.any(new_mask) else 0.0
        overall_acc = accuracy_score(targets, preds)
        return old_acc * 100, new_acc * 100, overall_acc * 100

    test_loader = DataLoader(test_ds_all, batch_size=32, shuffle=False)

    # Step 0: Before adding new classes
    base_old_acc, _, _ = evaluate_retention(base_model, test_loader)
    print(f"\nInitial Base Model Old-Class Accuracy (45 classes): {base_old_acc:.2f}%")

    # Step 1: Naive Fine-Tuning on new classes
    naive_model = copy.deepcopy(base_model)
    naive_model = run_continual_training_step(
        naive_model, new_train_x, new_train_y, exemplar_buffer=None, epochs=20, lr=0.001, use_rehearsal=False
    )
    naive_old, naive_new, naive_tot = evaluate_retention(naive_model, test_loader)
    print(f"Naive Fine-Tuning  -> Old-Class Acc: {naive_old:.2f}% (Forgetting: {base_old_acc - naive_old:+.2f}%) | New-Class Acc: {naive_new:.2f}%")

    # Step 2: Rehearsal Continual Learning on new classes + buffer
    rehearsal_model = copy.deepcopy(base_model)
    rehearsal_model = run_continual_training_step(
        rehearsal_model, new_train_x, new_train_y, exemplar_buffer=buffer, epochs=20, lr=0.001, use_rehearsal=True
    )
    reh_old, reh_new, reh_tot = evaluate_retention(rehearsal_model, test_loader)
    print(f"Exemplar Rehearsal -> Old-Class Acc: {reh_old:.2f}% (Forgetting: {base_old_acc - reh_old:+.2f}%) | New-Class Acc: {reh_new:.2f}%")

    # Save results to CSV
    results_df = pd.DataFrame([
        {"Method": "Before Adding New Signs", "Old-Class Retention (%)": round(base_old_acc, 2), "New-Class Accuracy (%)": 0.0, "Overall Accuracy (%)": round(base_old_acc * (45/51), 2), "Forgetting Delta (%)": 0.0},
        {"Method": "Naive Fine-Tuning (No Rehearsal)", "Old-Class Retention (%)": round(naive_old, 2), "New-Class Accuracy (%)": round(naive_new, 2), "Overall Accuracy (%)": round(naive_tot, 2), "Forgetting Delta (%)": round(base_old_acc - naive_old, 2)},
        {"Method": "Exemplar Rehearsal (Ours)", "Old-Class Retention (%)": round(reh_old, 2), "New-Class Accuracy (%)": round(reh_new, 2), "Overall Accuracy (%)": round(reh_tot, 2), "Forgetting Delta (%)": round(base_old_acc - reh_old, 2)},
    ])
    csv_path = os.path.join(results_dir, "incremental_learning.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"\n Saved incremental learning table to {csv_path}")

    # Plot comparison bar chart
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(3)
    width = 0.28

    methods = ["Initial Model", "Naive Fine-Tuning", "Exemplar Rehearsal"]
    old_accs = [base_old_acc, naive_old, reh_old]
    new_accs = [0.0, naive_new, reh_new]
    overall_accs = [base_old_acc * (45/51), naive_tot, reh_tot]

    ax.bar(x - width, old_accs, width, label='Old Classes Retention (%)', color='#1f77b4')
    ax.bar(x, new_accs, width, label='New Classes Accuracy (%)', color='#2ca02c')
    ax.bar(x + width, overall_accs, width, label='Overall Accuracy (%)', color='#ff7f0e')

    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title('Mitigating Catastrophic Forgetting via Exemplar Rehearsal', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=10)
    ax.set_ylim(0, 105)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    ax.legend()
    plt.tight_layout()

    plot_path = os.path.join(results_dir, "incremental_learning.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f" Saved incremental learning plot to {plot_path}")


if __name__ == "__main__":
    run_experiment()
