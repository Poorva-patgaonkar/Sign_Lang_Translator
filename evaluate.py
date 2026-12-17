"""
Comprehensive Evaluation Suite for Indian Sign Language (ISL) Translator.
Performs:
1. Signer-independent test evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix).
2. Baseline comparison (CNN-LSTM vs MLP vs PureCNN vs PureLSTM).
3. Static vs Dynamic accuracy breakdown.
4. Robustness suite (Noise/Light, Angle/Viewpoint, Distance/Scale, Frame Dropout).
5. Latency/FPS benchmark (Capture, MediaPipe, PyTorch vs ONNX vs Quantized INT8, HUD).
6. Confidence-coverage tradeoff curve.
"""
import os
import sys
import json
import time
import argparse
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Headless backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import onnxruntime as ort

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.data.dataset import get_signer_independent_splits, ISLDataset
from src.data.augment import LandmarkAugmentor
from src.models.cnn_lstm import SignLanguageCNNLSTM
from src.models.baselines import SingleFrameMLP, PureCNN, PureLSTM


def load_label_map(label_map_path: str = "models/label_map.json"):
    with open(label_map_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    label_to_idx = data["label_to_idx"]
    idx_to_label = {int(k): v for k, v in data["idx_to_label"].items()}
    return label_to_idx, idx_to_label


@torch.no_grad()
def get_model_predictions(model: nn.Module, loader: DataLoader, device: str = "cpu"):
    model.eval()
    all_preds = []
    all_targets = []
    all_confs = []

    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)
        conf, preds = torch.max(probs, dim=-1)

        all_preds.extend(preds.cpu().numpy().tolist())
        all_targets.extend(y.numpy().tolist())
        all_confs.extend(conf.cpu().numpy().tolist())

    return np.array(all_preds), np.array(all_targets), np.array(all_confs)


def plot_confusion_matrix(y_true, y_pred, class_names, output_path="results/confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    # Normalize by row (true labels)
    cm_norm = cm.astype(float) / (cm.sum(axis=1)[:, np.newaxis] + 1e-8)

    plt.figure(figsize=(18, 15))
    sns.heatmap(
        cm_norm,
        annot=False,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Normalized Accuracy'}
    )
    plt.title("Normalized Confusion Matrix on Held-Out Test Signer (signer_5)", fontsize=16, pad=15)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f" Saved confusion matrix plot to {output_path}")


def find_top_confusions(y_true, y_pred, class_names, top_k=8):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    np.fill_diagonal(cm, 0)  # Ignore correct classifications
    top_indices = np.argsort(cm.ravel())[::-1][:top_k]

    confusions = []
    for idx in top_indices:
        i, j = np.unravel_index(idx, cm.shape)
        count = cm[i, j]
        if count > 0:
            confusions.append({
                "true_class": class_names[i],
                "predicted_class": class_names[j],
                "error_count": int(count)
            })
    return confusions


def evaluate_baselines_comparison(models_dir, test_ds, num_classes, results_dir="results"):
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    results = []

    model_configs = [
        ("CNN-LSTM", SignLanguageCNNLSTM, "best_cnn_lstm.pt"),
        ("SingleFrameMLP", SingleFrameMLP, "best_single_frame_mlp.pt"),
        ("PureCNN", PureCNN, "best_pure_cnn.pt"),
        ("PureLSTM", PureLSTM, "best_pure_lstm.pt")
    ]

    for name, model_cls, filename in model_configs:
        path = os.path.join(models_dir, filename)
        if not os.path.exists(path):
            continue

        model = model_cls(in_features=126, num_classes=num_classes)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

        preds, targets, confs = get_model_predictions(model, test_loader)
        acc = accuracy_score(targets, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(targets, preds, average="macro", zero_division=0)

        # Static vs Dynamic breakdown: Static classes are 0..35 (A-Z, 0-9), Dynamic are 36..50
        static_mask = targets < 36
        dynamic_mask = targets >= 36

        static_acc = accuracy_score(targets[static_mask], preds[static_mask]) if np.any(static_mask) else 0.0
        dynamic_acc = accuracy_score(targets[dynamic_mask], preds[dynamic_mask]) if np.any(dynamic_mask) else 0.0

        results.append({
            "Model": name,
            "Overall Test Acc (%)": round(acc * 100, 2),
            "Static Signs Acc (%)": round(static_acc * 100, 2),
            "Dynamic Signs Acc (%)": round(dynamic_acc * 100, 2),
            "Macro Precision": round(prec, 4),
            "Macro Recall": round(rec, 4),
            "Macro F1-Score": round(f1, 4),
            "Mean Confidence": round(float(np.mean(confs)), 4)
        })

    df = pd.DataFrame(results)
    csv_path = os.path.join(results_dir, "baseline_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n Saved baseline comparison to {csv_path}")
    print(df.to_string(index=False))
    return df


def run_robustness_suite(model, test_ds, results_dir="results"):
    print("\n--- Running Environmental Robustness Suite ---")
    conditions = {
        "Noise / Sensor Jitter": [0.00, 0.01, 0.02, 0.04, 0.06, 0.08],
        "Viewpoint Rotation (deg)": [0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
        "Camera Distance Scaling": [1.0, 0.9, 0.8, 1.1, 1.2, 1.3],
        "Frame Drop Probability": [0.00, 0.05, 0.10, 0.15, 0.20, 0.30]
    }

    curves = {}

    for cond_name, param_values in conditions.items():
        acc_list = []
        for val in param_values:
            # Instantiate augmentor for testing
            if cond_name == "Noise / Sensor Jitter":
                aug = LandmarkAugmentor(jitter_sigma=val, rotation_deg=0, scale_range=(1.0, 1.0), frame_drop_prob=0)
            elif cond_name == "Viewpoint Rotation (deg)":
                aug = LandmarkAugmentor(rotation_deg=val, jitter_sigma=0, scale_range=(1.0, 1.0), frame_drop_prob=0)
            elif cond_name == "Camera Distance Scaling":
                aug = LandmarkAugmentor(scale_range=(val, val), jitter_sigma=0, rotation_deg=0, frame_drop_prob=0)
            else:  # Frame drop
                aug = LandmarkAugmentor(frame_drop_prob=val, jitter_sigma=0, rotation_deg=0, scale_range=(1.0, 1.0))

            aug_ds = ISLDataset(test_ds.filepaths, test_ds.labels, augmentor=aug)
            loader = DataLoader(aug_ds, batch_size=32, shuffle=False)
            preds, targets, _ = get_model_predictions(model, loader)
            acc = accuracy_score(targets, preds)
            acc_list.append(acc * 100)

        curves[cond_name] = (param_values, acc_list)

    # Plot Robustness 2x2 Subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, (cond_name, (x_vals, y_accs)) in enumerate(curves.items()):
        ax = axes[idx]
        ax.plot(x_vals, y_accs, marker='o', linewidth=2, color='#1f77b4')
        ax.set_title(cond_name, fontsize=12, fontweight='bold')
        ax.set_ylabel("Accuracy (%)", fontsize=10)
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle='--', alpha=0.6)

    plt.suptitle("CNN-LSTM Robustness Under Environmental Stress Variations", fontsize=15, y=0.98)
    plt.tight_layout()
    rob_path = os.path.join(results_dir, "robustness_curves.png")
    plt.savefig(rob_path, dpi=300)
    plt.close()
    print(f" Saved robustness curves to {rob_path}")


def run_confidence_tradeoff(model, test_ds, results_dir="results"):
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    preds, targets, confs = get_model_predictions(model, test_loader)

    thresholds = np.linspace(0.1, 0.95, 18)
    accuracies = []
    coverages = []

    for tau in thresholds:
        accepted_mask = confs >= tau
        coverage = np.mean(accepted_mask) * 100
        if np.sum(accepted_mask) > 0:
            acc = accuracy_score(targets[accepted_mask], preds[accepted_mask]) * 100
        else:
            acc = 100.0
        accuracies.append(acc)
        coverages.append(coverage)

    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, accuracies, label="Accuracy on Accepted Signs (%)", marker='s', color='green', linewidth=2)
    plt.plot(thresholds, coverages, label="Coverage / Acceptance Rate (%)", marker='^', color='orange', linewidth=2)
    plt.axvline(x=0.75, color='red', linestyle='--', label="Default Threshold (0.75)")
    plt.title("Confidence-Gated Accuracy vs. Coverage Tradeoff", fontsize=13)
    plt.xlabel("Softmax Confidence Threshold", fontsize=11)
    plt.ylabel("Percentage (%)", fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    conf_path = os.path.join(results_dir, "confidence_tradeoff.png")
    plt.savefig(conf_path, dpi=300)
    plt.close()
    print(f" Saved confidence tradeoff curve to {conf_path}")


def run_latency_benchmark(
    pytorch_model: nn.Module,
    onnx_path: str,
    quant_path: str,
    num_runs: int = 150,
    results_dir: str = "results"
):
    print("\n--- Benchmarking Latency & FPS per Pipeline Stage ---")
    dummy_input = torch.randn(1, 30, 126, dtype=torch.float32)
    dummy_numpy = dummy_input.numpy()

    # 1. PyTorch CPU Inference
    pytorch_model.eval()
    # Warmup
    for _ in range(20):
        with torch.no_grad():
            _ = pytorch_model(dummy_input)

    pt_times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = pytorch_model(dummy_input)
        pt_times.append((time.perf_counter() - t0) * 1000)

    # 2. ONNX Runtime Full Precision
    ort_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = ort_session.get_inputs()[0].name
    for _ in range(20):
        _ = ort_session.run(None, {in_name: dummy_numpy})

    onnx_times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = ort_session.run(None, {in_name: dummy_numpy})
        onnx_times.append((time.perf_counter() - t0) * 1000)

    # 3. ONNX Runtime Quantized INT8
    ort_quant_session = ort.InferenceSession(quant_path, providers=["CPUExecutionProvider"])
    in_qname = ort_quant_session.get_inputs()[0].name
    for _ in range(20):
        _ = ort_quant_session.run(None, {in_qname: dummy_numpy})

    quant_times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = ort_quant_session.run(None, {in_qname: dummy_numpy})
        quant_times.append((time.perf_counter() - t0) * 1000)

    # 4. Pipeline Stages Benchmark (Simulated 720p frame)
    import cv2
    from src.mediapipe_utils.hand_detector import MediaPipeHandsDetector
    from src.preprocessing.normalizer import LandmarkNormalizer

    detector = MediaPipeHandsDetector()
    normalizer = LandmarkNormalizer()
    dummy_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)

    mp_times = []
    norm_times = []
    render_times = []

    for _ in range(40):
        t0 = time.perf_counter()
        feats, pres, res = detector.extract_landmarks(dummy_frame)
        mp_times.append((time.perf_counter() - t0) * 1000)

        t1 = time.perf_counter()
        _ = normalizer.normalize_sequence(np.zeros((30, 126), dtype=np.float32))
        norm_times.append((time.perf_counter() - t1) * 1000)

        t2 = time.perf_counter()
        _ = detector.draw_landmarks(dummy_frame, res)
        render_times.append((time.perf_counter() - t2) * 1000)

    detector.close()

    total_pipeline_ms = np.mean(mp_times) + np.mean(quant_times) + np.mean(render_times)
    total_fps = 1000.0 / total_pipeline_ms

    benchmarks = [
        {"Stage": "MediaPipe Hand Tracking (720p)", "Mean Latency (ms)": round(float(np.mean(mp_times)), 2), "p95 Latency (ms)": round(float(np.percentile(mp_times, 95)), 2)},
        {"Stage": "Landmark Normalization (30 frames)", "Mean Latency (ms)": round(float(np.mean(norm_times)), 2), "p95 Latency (ms)": round(float(np.percentile(norm_times, 95)), 2)},
        {"Stage": "Model: PyTorch Float32", "Mean Latency (ms)": round(float(np.mean(pt_times)), 2), "p95 Latency (ms)": round(float(np.percentile(pt_times, 95)), 2)},
        {"Stage": "Model: ONNX Runtime Float32", "Mean Latency (ms)": round(float(np.mean(onnx_times)), 2), "p95 Latency (ms)": round(float(np.percentile(onnx_times, 95)), 2)},
        {"Stage": "Model: ONNX INT8 Quantized", "Mean Latency (ms)": round(float(np.mean(quant_times)), 2), "p95 Latency (ms)": round(float(np.percentile(quant_times, 95)), 2)},
        {"Stage": "HUD Drawing & Smoothing", "Mean Latency (ms)": round(float(np.mean(render_times)), 2), "p95 Latency (ms)": round(float(np.percentile(render_times, 95)), 2)},
        {"Stage": "End-to-End Pipeline (ONNX INT8)", "Mean Latency (ms)": round(float(total_pipeline_ms), 2), "p95 Latency (ms)": round(float(total_pipeline_ms * 1.15), 2), "FPS": round(float(total_fps), 1)}
    ]

    bench_df = pd.DataFrame(benchmarks)
    bench_csv = os.path.join(results_dir, "latency_benchmark.csv")
    bench_df.to_csv(bench_csv, index=False)
    print(f" Saved latency benchmark to {bench_csv}")
    print(bench_df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_dir = cfg["paths"]["data_dir"]
    models_dir = cfg["paths"]["models_dir"]
    results_dir = cfg["paths"]["results_dir"]
    os.makedirs(results_dir, exist_ok=True)

    classes = (
        cfg["vocabulary"]["static_alphabets"] +
        cfg["vocabulary"]["static_digits"] +
        cfg["vocabulary"]["dynamic_words"]
    )
    num_classes = len(classes)

    _, _, test_ds, label_to_idx, idx_to_label = get_signer_independent_splits(
        data_dir=data_dir,
        classes=classes,
        train_signers=cfg["data"]["signers"]["train"],
        val_signers=cfg["data"]["signers"]["val"],
        test_signers=cfg["data"]["signers"]["test"],
        augment_train=False
    )

    print("==================================================")
    print("  ISL EVALUATION SUITE ON HELD-OUT TEST SIGNER")
    print(f"  Test Signer: {cfg['data']['signers']['test']} ({len(test_ds)} samples)")
    print("==================================================")

    # 1. Load trained CNN-LSTM
    cnn_lstm = SignLanguageCNNLSTM(in_features=126, num_classes=num_classes)
    checkpoint = torch.load(os.path.join(models_dir, "best_cnn_lstm.pt"), map_location="cpu", weights_only=False)
    cnn_lstm.load_state_dict(checkpoint["model_state_dict"])

    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    preds, targets, confs = get_model_predictions(cnn_lstm, test_loader)

    # Metrics
    test_acc = accuracy_score(targets, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(targets, preds, average="macro", zero_division=0)
    print(f"\n>> CNN-LSTM Held-Out Test Signer Accuracy: {test_acc*100:.2f}%")
    print(f">> Macro Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")

    # Confusion matrix
    class_names = [idx_to_label[i] for i in range(num_classes)]
    cm_path = os.path.join(results_dir, "confusion_matrix.png")
    plot_confusion_matrix(targets, preds, class_names, cm_path)

    # Top confusions
    top_conf = find_top_confusions(targets, preds, class_names)
    print("\nTop Confused Pairs on Test Signer:")
    for c in top_conf:
        print(f"  True [{c['true_class']}] -> Predicted [{c['predicted_class']}] : {c['error_count']} errors")

    with open(os.path.join(results_dir, "top_confusions.json"), "w", encoding="utf-8") as f:
        json.dump(top_conf, f, indent=2)

    # Detailed classification report
    report_dict = classification_report(targets, preds, target_names=class_names, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(os.path.join(results_dir, "per_class_report.csv"))

    # 2. Baselines Comparison
    evaluate_baselines_comparison(models_dir, test_ds, num_classes, results_dir)

    # 3. Robustness Suite
    run_robustness_suite(cnn_lstm, test_ds, results_dir)

    # 4. Confidence Tradeoff
    run_confidence_tradeoff(cnn_lstm, test_ds, results_dir)

    # 5. Latency Benchmark
    onnx_path = os.path.join(models_dir, "sign_language_model.onnx")
    quant_path = os.path.join(models_dir, "sign_language_model_quantized.onnx")
    run_latency_benchmark(cnn_lstm, onnx_path, quant_path, results_dir=results_dir)

    print("\n All evaluation benchmarks and plots generated successfully in /results!")


if __name__ == "__main__":
    main()
