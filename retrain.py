"""
retrain.py  –  One-shot model improvement pipeline.

Steps:
1. Regenerate synthetic dataset with improved biomechanical generator (v2).
2. Retrain CNN-LSTM (v2 architecture) + baselines on new data.
3. Export ONNX + quantized INT8 model.
4. Quick sanity-check on held-out signer_5 data to report accuracy.

Usage:
    python retrain.py
    python retrain.py --no_baselines    # skip baselines, faster
    python retrain.py --epochs 60       # more epochs
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.data.synthetic import generate_benchmark_dataset, STATIC_POSES
from src.data.dataset import get_signer_independent_splits
from src.models.cnn_lstm import SignLanguageCNNLSTM
from src.models.baselines import SingleFrameMLP, PureCNN, PureLSTM
from src.models.export import export_to_onnx, quantize_onnx_model


# ── Label-smoothing loss ──────────────────────────────────────────────────────
class LabelSmoothingCE(nn.Module):
    def __init__(self, smoothing: float = 0.10):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits, targets):
        log_p  = F.log_softmax(logits, dim=-1)
        nll    = -log_p.gather(1, targets.view(-1, 1)).squeeze(1)
        smooth = -log_p.mean(dim=-1)
        return ((1 - self.smoothing) * nll + self.smoothing * smooth).mean()


# ── Training helpers ──────────────────────────────────────────────────────────
def train_epoch(model, loader, criterion, opt, device):
    model.train()
    tot_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        out  = model(x)
        loss = criterion(out, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot_loss += loss.item() * x.size(0)
        correct  += (out.argmax(1) == y).sum().item()
        total    += y.size(0)
    return tot_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    tot_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out  = model(x)
        loss = criterion(out, y)
        tot_loss += loss.item() * x.size(0)
        correct  += (out.argmax(1) == y).sum().item()
        total    += y.size(0)
    return tot_loss / max(total, 1), correct / max(total, 1)


def train_model(name, model, tr_loader, va_loader, epochs, lr, wd, patience, save_path, device):
    model.to(device)
    criterion = LabelSmoothingCE(0.05)
    opt       = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched     = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=4, min_lr=1e-5
    )
    best_acc, best_ep, no_imp, t0 = -1.0, 0, 0, time.time()
    print(f"\n--- Training {name} ---")
    for ep in range(1, epochs + 1):
        tr_l, tr_a = train_epoch(model, tr_loader, criterion, opt, device)
        va_l, va_a = eval_epoch(model, va_loader, criterion, device)
        sched.step(va_a)
        lr_now = opt.param_groups[0]["lr"]
        print(f"  Ep {ep:3d}/{epochs} | Tr {tr_a*100:5.1f}% | Va {va_a*100:5.1f}% | LR {lr_now:.5f}", flush=True)
        if va_a > best_acc:
            best_acc, best_ep, no_imp = va_a, ep, 0
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({"model_state_dict": model.state_dict(), "val_acc": va_a, "epoch": ep}, save_path)
        else:
            no_imp += 1
            if no_imp >= patience:
                print(f"  Early stop at ep {ep}. Best val acc: {best_acc*100:.1f}%")
                break
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s. Best val acc: {best_acc*100:.2f}%")
    return {"best_val_acc": best_acc, "best_epoch": best_ep, "training_time_sec": elapsed}


# ── Main pipeline ─────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",        type=int,   default=45, help="Max epochs for CNN-LSTM")
    p.add_argument("--lr",            type=float, default=1e-3)
    p.add_argument("--batch_size",    type=int,   default=64)
    p.add_argument("--no_baselines",  action="store_true")
    p.add_argument("--samples",       type=int,   default=20, help="Samples per signer per class")
    p.add_argument("--data_dir",      type=str,   default="data")
    p.add_argument("--models_dir",    type=str,   default="models")
    p.add_argument("--skip_datagen",  action="store_true", help="Skip dataset regeneration")
    p.add_argument("--resume",        action="store_true", help="Resume from existing checkpoint")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42); np.random.seed(42)

    classes = (
        list(STATIC_POSES.keys()) +
        ["hello", "thank you", "please", "help", "water", "food",
         "yes", "no", "sorry", "good", "morning", "name", "doctor", "school", "where"]
    )
    num_classes = len(classes)
    print(f"[Setup] {num_classes} classes | device={device}")

    # ── Step 1: Regenerate dataset ────────────────────────────────────────────
    if not args.skip_datagen:
        import glob
        print("\n[Step 1] Cleaning old synthetic .npy files & regenerating with improved v2 generator...")
        for s_id in ["signer_1", "signer_2", "signer_3", "signer_4", "signer_5"]:
            for old_f in glob.glob(os.path.join(args.data_dir, s_id, "*", "*.npy")):
                try:
                    os.remove(old_f)
                except OSError:
                    pass
        generate_benchmark_dataset(
            output_dir=args.data_dir,
            samples_per_signer=args.samples,
        )
    else:
        print("[Step 1] Skipping dataset regeneration (--skip_datagen set).")

    # ── Step 2: Build data splits ─────────────────────────────────────────────
    print("\n[Step 2] Building signer-independent splits...")
    train_ds, val_ds, test_ds, label_to_idx, idx_to_label = get_signer_independent_splits(
        data_dir=args.data_dir,
        classes=classes,
        train_signers=["signer_1", "signer_2", "signer_3"],
        val_signers=["signer_4"],
        test_signers=["signer_5"],
        augment_train=True,
        augment_config={
            "rotation_deg": 12.0,
            "scale_range": [0.88, 1.12],
            "jitter_sigma": 0.010,
            "time_warp_factor": 0.12,
            "frame_drop_prob": 0.04,
        },
    )
    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    # Save label map
    os.makedirs(args.models_dir, exist_ok=True)
    with open(os.path.join(args.models_dir, "label_map.json"), "w") as f:
        json.dump({"label_to_idx": label_to_idx,
                   "idx_to_label": {str(k): v for k, v in idx_to_label.items()}}, f, indent=2)

    tr_loader  = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    va_loader  = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0)
    tst_loader = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, num_workers=0)

    results = {}

    # ── Step 3: Train improved CNN-LSTM ──────────────────────────────────────
    print("\n[Step 3] Training improved CNN-LSTM (v4 Anatomically-Aware + Temporal CNN + BiLSTM)...")
    cnn_lstm = SignLanguageCNNLSTM(in_features=126, num_classes=num_classes)
    cnn_lstm_path = os.path.join(args.models_dir, "best_cnn_lstm.pt")

    # Optionally warm-start from existing checkpoint (--resume flag)
    if args.resume and os.path.exists(cnn_lstm_path):
        try:
            ckpt = torch.load(cnn_lstm_path, weights_only=False)
            cnn_lstm.load_state_dict(ckpt["model_state_dict"])
            start_val = ckpt.get("val_acc", 0.0)
            print(f"  Resuming from checkpoint (val_acc={start_val*100:.1f}%)")
        except Exception as e:
            print(f"  Could not load checkpoint ({e}), training from scratch.")

    results["CNN-LSTM"] = train_model(
        "CNN-LSTM", cnn_lstm, tr_loader, va_loader,
        epochs=args.epochs, lr=args.lr, wd=1e-4,
        patience=10, save_path=cnn_lstm_path, device=device
    )

    # Load best checkpoint & export
    ckpt = torch.load(cnn_lstm_path, weights_only=False)
    cnn_lstm.load_state_dict(ckpt["model_state_dict"])
    onnx_path  = os.path.join(args.models_dir, "sign_language_model.onnx")
    quant_path = os.path.join(args.models_dir, "sign_language_model_quantized.onnx")
    export_to_onnx(cnn_lstm, onnx_path, sequence_length=30, feature_dim=126)
    quantize_onnx_model(onnx_path, quant_path)
    print(f"  → Exported ONNX: {onnx_path}")
    print(f"  → Quantized INT8: {quant_path}")

    # ── Evaluate on held-out test signer ─────────────────────────────────────
    criterion_eval = LabelSmoothingCE(0.0)
    _, test_acc = eval_epoch(cnn_lstm.to(device), tst_loader, criterion_eval, device)
    print(f"\n  [Test signer_5 accuracy] {test_acc*100:.2f}%")
    results["CNN-LSTM"]["test_acc"] = test_acc

    # ── Step 4: Optional baselines ────────────────────────────────────────────
    if not args.no_baselines:
        print("\n[Step 4] Training baselines for honest comparison...")
        for name, model, path in [
            ("SingleFrameMLP", SingleFrameMLP(126, num_classes), os.path.join(args.models_dir, "best_single_frame_mlp.pt")),
            ("PureCNN",        PureCNN(126, num_classes),        os.path.join(args.models_dir, "best_pure_cnn.pt")),
            ("PureLSTM",       PureLSTM(in_features=126, num_classes=num_classes), os.path.join(args.models_dir, "best_pure_lstm.pt")),
        ]:
            results[name] = train_model(
                name, model, tr_loader, va_loader,
                epochs=25, lr=args.lr, wd=1e-4,
                patience=7, save_path=path, device=device
            )
            b_ckpt = torch.load(path, weights_only=False)
            model.load_state_dict(b_ckpt["model_state_dict"])
            _, b_test_acc = eval_epoch(model.to(device), tst_loader, criterion_eval, device)
            results[name]["test_acc"] = b_test_acc
            print(f"  [{name} Test signer_5 accuracy] {b_test_acc*100:.2f}%")

    # ── Save training summary ─────────────────────────────────────────────────
    summary = {k: {kk: vv for kk, vv in v.items() if kk != "history"} for k, v in results.items()}
    with open(os.path.join(args.models_dir, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 55)
    print("  TRAINING COMPLETE — SUMMARY")
    print("=" * 55)
    for name, r in results.items():
        va = r.get("best_val_acc", 0) * 100
        te = r.get("test_acc",     0) * 100
        print(f"  {name:<18}: Val {va:5.1f}%  Test {te:5.1f}%")
    print("=" * 55)
    print(f"\n✓ Run 'python app.py' to launch the live translator.")


if __name__ == "__main__":
    main()
