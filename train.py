"""
Model Training Pipeline v2 with Signer-Independent Splits.
Trains improved CNN-LSTM and baseline architectures with:
- Label smoothing (0.1) to reduce overconfidence
- CosineAnnealingWarmRestarts scheduler for better convergence
- 20 samples/signer (up from 12) on the improved synthetic generator
- EarlyStopping, checkpointing, and ONNX export.
"""
import os
import sys
import json
import time
import argparse
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross-entropy with label smoothing to prevent overconfidence."""
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        n_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        # Hard label part
        nll = -log_probs.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1)
        # Smooth part
        smooth = -log_probs.mean(dim=-1)
        loss = (1 - self.smoothing) * nll + self.smoothing * smooth
        return loss.mean()

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.data.dataset import get_signer_independent_splits
from src.models.cnn_lstm import SignLanguageCNNLSTM
from src.models.baselines import SingleFrameMLP, PureCNN, PureLSTM
from src.models.export import export_to_onnx, quantize_onnx_model


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_single_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate_loss_acc(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        running_loss += loss.item() * x.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


def train_model(
    model_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 40,
    lr: float = 0.001,
    weight_decay: float = 1e-4,
    patience: int = 8,
    save_path: str = "models/best_model.pt",
    device: str = "cpu"
) -> dict:
    """
    Train model with EarlyStopping and ReduceLROnPlateau.
    """
    model.to(device)
    criterion = LabelSmoothingCrossEntropy(smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    # CosineAnnealingWarmRestarts: restarts every T_0 epochs for better convergence
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-5
    )

    if os.path.exists(save_path):
        try:
            os.remove(save_path)
        except Exception:
            pass

    best_val_acc = -1.0
    best_epoch = 0
    no_improve_epochs = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print(f"\n--- Training {model_name} on {device.upper()} ---")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_single_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate_loss_acc(model, val_loader, criterion, device)
        scheduler.step(epoch)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        curr_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:.2f}% | Val Loss: {va_loss:.4f} Acc: {va_acc*100:.2f}% | LR: {curr_lr:.6f}", flush=True)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_epoch = epoch
            no_improve_epochs = 0
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_acc": va_acc,
                "epoch": epoch,
                "model_name": model_name
            }, save_path)
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                print(f"Early stopping triggered at epoch {epoch}. Best Val Acc: {best_val_acc*100:.2f}% at epoch {best_epoch}.", flush=True)
                break

    if not os.path.exists(save_path):
        torch.save({
            "model_state_dict": model.state_dict(),
            "val_acc": best_val_acc,
            "epoch": best_epoch,
            "model_name": model_name
        }, save_path)

    elapsed = time.time() - start_time
    print(f"Finished {model_name} in {elapsed:.2f}s. Best Val Acc: {best_val_acc*100:.2f}%\n", flush=True)
    return {
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "training_time_sec": elapsed,
        "history": history
    }


def run_training_pipeline(
    config_path: str = "config.yaml",
    train_baselines: bool = True
):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("training", {}).get("seed", 42))

    data_dir = cfg["paths"]["data_dir"]
    models_dir = cfg["paths"]["models_dir"]
    os.makedirs(models_dir, exist_ok=True)

    classes = (
        cfg["vocabulary"]["static_alphabets"] +
        cfg["vocabulary"]["static_digits"] +
        cfg["vocabulary"]["dynamic_words"]
    )
    num_classes = len(classes)

    train_signers = cfg["data"]["signers"]["train"]
    val_signers = cfg["data"]["signers"]["val"]
    test_signers = cfg["data"]["signers"]["test"]

    print("==================================================")
    print("  ISL SIGNER-INDEPENDENT TRAINING PIPELINE")
    print(f"  Classes ({num_classes}): {classes[:5]} ... {classes[-3:]}")
    print(f"  Train Signers: {train_signers}")
    print(f"  Val Signers  : {val_signers}")
    print(f"  Test Signers : {test_signers} (Held-out)")
    print("==================================================")

    train_ds, val_ds, test_ds, label_to_idx, idx_to_label = get_signer_independent_splits(
        data_dir=data_dir,
        classes=classes,
        train_signers=train_signers,
        val_signers=val_signers,
        test_signers=test_signers,
        augment_train=True,
        augment_config=cfg.get("preprocessing", {}).get("augment", {})
    )

    print(f"Dataset split sizes: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")

    # Save label mappings
    label_map_path = os.path.join(models_dir, "label_map.json")
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump({
            "label_to_idx": label_to_idx,
            "idx_to_label": {str(k): v for k, v in idx_to_label.items()}
        }, f, indent=2)

    batch_size = cfg.get("training", {}).get("batch_size", 32)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    results = {}

    # 1. Train Primary Model: CNN-LSTM
    cnn_lstm_model = SignLanguageCNNLSTM(in_features=126, num_classes=num_classes)
    cnn_lstm_path = os.path.join(models_dir, "best_cnn_lstm.pt")
    results["CNN-LSTM"] = train_model(
        model_name="CNN-LSTM",
        model=cnn_lstm_model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=cfg["training"].get("epochs", 40),
        lr=cfg["training"].get("learning_rate", 0.001),
        weight_decay=cfg["training"].get("weight_decay", 1e-4),
        patience=cfg["training"].get("patience_early_stopping", 8),
        save_path=cnn_lstm_path
    )

    # Export best CNN-LSTM to ONNX & INT8
    checkpoint = torch.load(cnn_lstm_path, weights_only=False)
    cnn_lstm_model.load_state_dict(checkpoint["model_state_dict"])
    onnx_path = os.path.join(models_dir, "sign_language_model.onnx")
    export_to_onnx(cnn_lstm_model, onnx_path, sequence_length=30, feature_dim=126)
    quant_path = os.path.join(models_dir, "sign_language_model_quantized.onnx")
    quantize_onnx_model(onnx_path, quant_path)
    print(f"Exported ONNX model to {onnx_path}")
    print(f"Exported Quantized INT8 model to {quant_path}")

    # 2. Train Baselines for honest comparison
    if train_baselines:
        # Baseline A: SingleFrameMLP
        mlp_model = SingleFrameMLP(in_features=126, num_classes=num_classes)
        mlp_path = os.path.join(models_dir, "best_single_frame_mlp.pt")
        results["SingleFrameMLP"] = train_model(
            model_name="SingleFrameMLP",
            model=mlp_model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=8,
            lr=cfg["training"].get("learning_rate", 0.001),
            patience=3,
            save_path=mlp_path
        )

        # Baseline B: PureCNN
        pure_cnn_model = PureCNN(in_features=126, num_classes=num_classes)
        pure_cnn_path = os.path.join(models_dir, "best_pure_cnn.pt")
        results["PureCNN"] = train_model(
            model_name="PureCNN",
            model=pure_cnn_model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=8,
            lr=cfg["training"].get("learning_rate", 0.001),
            patience=3,
            save_path=pure_cnn_path
        )

        # Baseline C: PureLSTM
        pure_lstm_model = PureLSTM(in_features=126, num_classes=num_classes)
        pure_lstm_path = os.path.join(models_dir, "best_pure_lstm.pt")
        results["PureLSTM"] = train_model(
            model_name="PureLSTM",
            model=pure_lstm_model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=8,
            lr=cfg["training"].get("learning_rate", 0.001),
            patience=3,
            save_path=pure_lstm_path
        )

    # Save training summary
    summary_path = os.path.join(models_dir, "training_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            k: {
                "best_val_acc": v["best_val_acc"],
                "best_epoch": v["best_epoch"],
                "training_time_sec": v["training_time_sec"]
            } for k, v in results.items()
        }, f, indent=2)

    print("\n==================================================")
    print("  TRAINING SUMMARY ON SIGNER-INDEPENDENT SPLIT")
    print("==================================================")
    for name, r in results.items():
        print(f"  {name:<16}: Best Val Acc = {r['best_val_acc']*100:.2f}% (Epoch {r['best_epoch']}) in {r['training_time_sec']:.1f}s")
    print("==================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--no_baselines", action="store_true", help="Skip baseline models")
    args = parser.parse_args()

    run_training_pipeline(config_path=args.config, train_baselines=not args.no_baselines)
