"""
train_custom5.py - Focused 5-Class Model (2 Sentences + 3 Words).

Classes:
  Words (3):
    0: "hello"               - Single open palm, fingers spread, waving side-to-side
    1: "help"                - Left flat palm + Right closed fist lifting upward
    2: "thank you"           - Single flat hand (fingers together), pitching forward/down
  Sentences (2):
    3: "Hello, how are you?" - Both hands open & spread wide, rolling/waving outward
    4: "May I help you?"     - Both hands flat palms (fingers together), tilting forward to offer

Trains a lightweight SignLanguageCNNLSTM on signer_1..3, validates on signer_4,
tests on held-out signer_5, and exports ONNX to models/custom_5/.
"""
import os
import sys
import json
import math
import glob
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.data.synthetic import _build_hand
from src.data.dataset import get_signer_independent_splits
from src.preprocessing.normalizer import LandmarkNormalizer
from src.models.cnn_lstm import SignLanguageCNNLSTM
from src.models.export import export_to_onnx

CUSTOM5_CLASSES = [
    "hello",
    "help",
    "thank you",
    "Hello, how are you?",
    "May I help you?",
]

# Safe directory names for Windows filesystem (no '?' or ',')
CLASS_TO_DIR = {
    "hello": "hello",
    "help": "help",
    "thank you": "thank you",
    "Hello, how are you?": "Hello how are you",
    "May I help you?": "May I help you",
}


def generate_custom5_sequence(
    label: str,
    normalizer: LandmarkNormalizer,
    scale: float,
    speed: float,
    jitter: float,
    tilt: float,
    rng: np.random.Generator,
    T: int = 30,
) -> np.ndarray:
    seq = np.zeros((T, 126), dtype=np.float32)
    t_arr = np.linspace(0.0, 1.0, T) * speed
    # Per-sample natural wrist pitch/roll variance so webcam angles generalize cleanly
    base_pitch = float(rng.uniform(-0.18, 0.18))
    base_roll = float(rng.uniform(-0.18, 0.18))

    if label == "hello":
        # Single right open palm (all 5 spread), waving side-to-side
        for t_i, t_val in enumerate(t_arr):
            roll = base_roll + 0.45 * math.sin(t_val * 4 * math.pi)
            pitch = base_pitch + 0.12 * math.cos(t_val * 4 * math.pi)
            rh = _build_hand(
                thumb_curl=0.0, thumb_spread=0.6,
                index_curl=0.0, index_spread=-0.35,
                middle_curl=0.0,
                ring_curl=0.0, ring_spread=0.35,
                pinky_curl=0.0, pinky_spread=0.5,
                wrist_roll=roll, wrist_pitch=pitch, scale=scale,
            )
            rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
            feats, _ = normalizer.normalize_frame(None, rh)
            seq[t_i] = feats

    elif label == "thank you":
        # Single flat hand (fingers closed together), sweeping forward/down
        for t_i, t_val in enumerate(t_arr):
            pitch = base_pitch + 0.85 * min(t_val, 1.0)
            rh = _build_hand(
                thumb_curl=0.2, thumb_spread=0.0,
                index_curl=0.0, index_spread=0.0,
                middle_curl=0.0,
                ring_curl=0.0, ring_spread=0.0,
                pinky_curl=0.0, pinky_spread=0.0,
                wrist_pitch=pitch, wrist_roll=base_roll, scale=scale,
            )
            rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
            feats, _ = normalizer.normalize_frame(None, rh)
            seq[t_i] = feats

    elif label == "help":
        # Two hands: Left flat palm up + Right closed fist lifting upward
        for t_i, t_val in enumerate(t_arr):
            lh = _build_hand(
                thumb_curl=0.4, index_curl=0.0, middle_curl=0.0,
                ring_curl=0.0, pinky_curl=0.0,
                wrist_pitch=-1.0 + 0.2 * min(t_val, 1.0), wrist_roll=base_roll, scale=scale,
            )
            rh = _build_hand(
                thumb_curl=0.1, index_curl=0.92, middle_curl=0.92,
                ring_curl=0.92, pinky_curl=0.92,
                wrist_pitch=base_pitch - 0.45 * min(t_val, 1.0),
                wrist_roll=base_roll + 0.25 * min(t_val, 1.0), scale=scale,
            )
            lh += rng.normal(0, jitter, lh.shape).astype(np.float32)
            rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
            feats, _ = normalizer.normalize_frame(lh, rh)
            seq[t_i] = feats

    elif label == "Hello, how are you?":
        # Two open hands, fingers spread wide, waving / rolling side-to-side
        for t_i, t_val in enumerate(t_arr):
            osc = 0.45 * math.sin(t_val * 3 * math.pi)
            lh = _build_hand(
                thumb_curl=0.0, thumb_spread=0.7,
                index_curl=0.0, index_spread=-0.4,
                middle_curl=0.0,
                ring_curl=0.0, ring_spread=0.35,
                pinky_curl=0.0, pinky_spread=0.5,
                wrist_pitch=base_pitch - 0.3, wrist_roll=base_roll - osc, scale=scale,
            )
            rh = _build_hand(
                thumb_curl=0.0, thumb_spread=0.7,
                index_curl=0.0, index_spread=-0.4,
                middle_curl=0.0,
                ring_curl=0.0, ring_spread=0.35,
                pinky_curl=0.0, pinky_spread=0.5,
                wrist_pitch=base_pitch - 0.3, wrist_roll=base_roll + osc, scale=scale,
            )
            lh += rng.normal(0, jitter, lh.shape).astype(np.float32)
            rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
            feats, _ = normalizer.normalize_frame(lh, rh)
            seq[t_i] = feats

    else:  # "May I help you?"
        # Two flat palms (fingers together), tilting forward smoothly toward viewer (offering gesture)
        for t_i, t_val in enumerate(t_arr):
            fwd_pitch = base_pitch + 0.15 + 0.75 * min(t_val, 1.0)
            lh = _build_hand(
                thumb_curl=0.3, thumb_spread=0.0,
                index_curl=0.0, middle_curl=0.0,
                ring_curl=0.0, pinky_curl=0.0,
                wrist_pitch=fwd_pitch, wrist_roll=base_roll - 0.12, scale=scale,
            )
            rh = _build_hand(
                thumb_curl=0.3, thumb_spread=0.0,
                index_curl=0.0, middle_curl=0.0,
                ring_curl=0.0, pinky_curl=0.0,
                wrist_pitch=fwd_pitch, wrist_roll=base_roll + 0.12, scale=scale,
            )
            lh += rng.normal(0, jitter, lh.shape).astype(np.float32)
            rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
            feats, _ = normalizer.normalize_frame(lh, rh)
            seq[t_i] = feats

    if abs(tilt) > 1e-6:
        ct, st = math.cos(tilt), math.sin(tilt)
        R_tilt = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        for s in (0, 63):
            pts = seq[:, s:s + 63].reshape(T, 21, 3)
            mask = np.any(np.abs(pts) > 1e-6, axis=(1, 2))
            if np.any(mask):
                pts[mask] = pts[mask] @ R_tilt.T
                seq[:, s:s + 63] = pts.reshape(T, 63)

    return seq


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = "data_custom5"
    models_dir = os.path.join("models", "custom_5")
    os.makedirs(models_dir, exist_ok=True)

    signers = {
        "signer_1": {"scale": 1.00, "speed": 1.00, "jitter": 0.005, "tilt": 0.00},
        "signer_2": {"scale": 0.92, "speed": 1.08, "jitter": 0.007, "tilt": 0.05},
        "signer_3": {"scale": 1.08, "speed": 0.92, "jitter": 0.006, "tilt": -0.04},
        "signer_4": {"scale": 0.97, "speed": 1.04, "jitter": 0.006, "tilt": 0.03},
        "signer_5": {"scale": 1.04, "speed": 0.96, "jitter": 0.008, "tilt": -0.06},
    }
    samples_per_signer = 30
    normalizer = LandmarkNormalizer()

    print("[Step 1] Generating focused 5-class dataset (750 sequences)...")
    for s_id, prof in signers.items():
        rng = np.random.default_rng(abs(hash("c5_" + s_id)) % (2**31))
        for cls_name in CUSTOM5_CLASSES:
            folder = CLASS_TO_DIR[cls_name]
            out_dir = os.path.join(data_dir, s_id, folder)
            os.makedirs(out_dir, exist_ok=True)
            for old_f in glob.glob(os.path.join(out_dir, "*.npy")):
                os.remove(old_f)
            for i in range(samples_per_signer):
                seq = generate_custom5_sequence(
                    cls_name, normalizer,
                    scale=prof["scale"], speed=prof["speed"],
                    jitter=prof["jitter"], tilt=prof["tilt"], rng=rng,
                )
                np.save(os.path.join(out_dir, f"sample_{i+1:03d}.npy"), seq)

    dir_classes = [CLASS_TO_DIR[c] for c in CUSTOM5_CLASSES]
    train_ds, val_ds, test_ds, _, _ = get_signer_independent_splits(
        data_dir=data_dir,
        classes=dir_classes,
        train_signers=["signer_1", "signer_2", "signer_3"],
        val_signers=["signer_4"],
        test_signers=["signer_5"],
        augment_train=True,
        augment_config={
            "rotation_deg": 15.0,
            "scale_range": [0.85, 1.15],
            "jitter_sigma": 0.014,
            "time_warp_factor": 0.15,
            "frame_drop_prob": 0.05,
        },
    )
    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    label_to_idx = {cls_name: i for i, cls_name in enumerate(CUSTOM5_CLASSES)}
    idx_to_label = {str(i): cls_name for i, cls_name in enumerate(CUSTOM5_CLASSES)}
    with open(os.path.join(models_dir, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump({"label_to_idx": label_to_idx, "idx_to_label": idx_to_label}, f, indent=2)

    tr_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    va_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    te_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    print("\n[Step 2] Training 5-class CNN-LSTM...")
    model = SignLanguageCNNLSTM(in_features=126, num_classes=len(CUSTOM5_CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    best_val = -1.0
    ckpt_path = os.path.join(models_dir, "best_cnn_lstm.pt")

    t0 = time.time()
    for ep in range(1, 26):
        model.train()
        tr_ok, tr_n = 0, 0
        for x, y in tr_loader:
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_ok += (logits.argmax(1) == y).sum().item()
            tr_n += y.size(0)

        model.eval()
        va_ok, va_n = 0, 0
        with torch.no_grad():
            for x, y in va_loader:
                va_ok += (model(x).argmax(1) == y).sum().item()
                va_n += y.size(0)
        tr_acc = tr_ok / tr_n
        va_acc = va_ok / va_n
        print(f"  Ep {ep:2d}/25 | Tr {tr_acc*100:5.1f}% | Va {va_acc*100:5.1f}%", flush=True)
        if va_acc >= best_val:
            best_val = va_acc
            torch.save({"model_state_dict": model.state_dict(), "val_acc": va_acc, "epoch": ep}, ckpt_path)
        if best_val >= 1.0 and tr_acc >= 0.99 and ep >= 8:
            print("  Reached 100% validation accuracy cleanly.")
            break

    print(f"  Done in {time.time()-t0:.1f}s. Best Val Acc: {best_val*100:.2f}%")

    ckpt = torch.load(ckpt_path, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    te_ok, te_n = 0, 0
    with torch.no_grad():
        for x, y in te_loader:
            te_ok += (model(x).argmax(1) == y).sum().item()
            te_n += y.size(0)
    print(f"  Held-out Test Accuracy (signer_5): {te_ok}/{te_n} ({te_ok/te_n*100:.2f}%)")

    onnx_path = os.path.join(models_dir, "sign_language_model.onnx")
    export_to_onnx(model, onnx_path, sequence_length=30, feature_dim=126)
    print(f"  Exported 5-class ONNX model -> {onnx_path}")


if __name__ == "__main__":
    main()
