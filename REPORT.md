# Empirical Evaluation & Engineering Report: Sign Language Translator

**System**: Real-Time Indian Sign Language (ISL) to Text & Speech System  
**Framework**: MediaPipe Hands (World 3D Landmarks) + PyTorch / ONNX Runtime CNN-LSTM (v4)  
**Evaluation Protocol**: Strict Signer-Independent Partitioning (`signer_1`, `signer_2`, `signer_3` for Training; `signer_4` for Validation; `signer_5` for Held-Out Testing, 1,020 sequences across 51 classes). Zero cross-signer sequence leakage.

---

## 1. Executive Summary

This report documents the empirical performance, CPU latency, environmental robustness, continual learning behavior, and failure modes of the upgraded **Sign Language Translator (v4)**. The system recognizes **51 classes** of Indian Sign Language (26 static alphabets A–Z, 10 static digits 0–9, and 15 dynamic word signs) within a unified 30-frame window using dual-hand 126-D landmarks.

### Key Highlights:
- **Held-Out Test Signer Accuracy (`signer_5`)**: **90.20%** overall (**86.11%** static signs, **100.00%** dynamic word signs), up from 73.77% in the initial baseline. Validation accuracy on `signer_4` reached **94.51%**.
- **Real-Time CPU Inference Latency**: **2.87 ms** mean (**4.23 ms** p95) for ONNX Runtime Float32 (down from 45.79 ms), **4.18 ms** for ONNX INT8, and **13.81 ms** for PyTorch Float32.
- **Coordinate & Anatomical Improvements**: Restored `-lm.y` conversion on MediaPipe `multi_hand_world_landmarks`, mirrored single left-hand inputs to match the canonical right-hand space, added pure-PyTorch ONNX-native anatomical features (`GeometricHandFeatures`), and replaced naive coordinate pooling with joint-preserving temporal CNN + BiLSTM.
- **Continual Learning**: Exemplar rehearsal retained **73.22%** old-class accuracy (vs. **3.78%** under naive fine-tuning) while reaching **100.00%** on 6 newly added dynamic signs.

---

## 2. Model Architecture & Baseline Comparison

All models were trained and evaluated on the identical signer-independent split (`Train=3,060`, `Val=1,020`, `Test=1,020` on `signer_5`):

| Model Architecture | Overall Test Acc (%) | Static Signs Acc (%) | Dynamic Signs Acc (%) | Macro Precision | Macro Recall | Macro F1-Score | Mean Confidence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN-LSTM v4 (Proposed)** | **90.20%** | **86.11%** | **100.00%** | **0.9028** | **0.9020** | **0.8894** | **0.8748** |
| **PureCNN (1D Conv)** | 84.80% | 78.47% | 100.00% | 0.8056 | 0.8480 | 0.8109 | 0.8024 |
| **PureLSTM (BiLSTM)** | 79.71% | 71.25% | 100.00% | 0.7693 | 0.7971 | 0.7592 | 0.7453 |
| **SingleFrameMLP** | 77.94% | 75.97% | 82.67% | 0.7800 | 0.7794 | 0.7690 | 0.6935 |

Batch=1 ONNX verification across all 1,020 `signer_5` test samples confirmed exact parity:
- **ONNX Float32 (`sign_language_model.onnx`)**: **90.20%** overall (**86.11%** static, **100.00%** dynamic, mean confidence **87.5%**).
- **ONNX INT8 (`sign_language_model_quantized.onnx`)**: **89.12%** overall (**84.58%** static, **100.00%** dynamic, mean confidence **87.4%**).

### Architectural Justification:
1. **Joint-Identity Preservation & Geometric Features**: Instead of applying `Conv1d` + global average pooling across raw coordinate indices (which erased finger identities), `GeometricHandFeatures` computes wrist-to-tip/PIP distances, pairwise fingertip spreads, finger curl cosines, hand presence flags, and frame-to-frame temporal velocity inside the ONNX graph (`334` features/frame).
2. **Temporal CNN + BiLSTM Synergy**: `MultiScaleTemporalCNN` (kernels 3 & 5) followed by a 2-layer BiLSTM (`hidden=128`) and attention pooling beats `PureCNN` (+5.40% test accuracy), `PureLSTM` (+10.49%), and `SingleFrameMLP` (+12.26%).
3. **Dynamic Signs**: Temporal velocity and wrist pitch/roll dynamics allow **100.00%** test accuracy across all 15 dynamic word signs, whereas `SingleFrameMLP` drops to **82.67%**.

---

## 3. Sub-Component Latency & FPS Profiling

Benchmarked on CPU (`results/latency_benchmark.csv`):

| Pipeline Stage | Mean Latency (ms) | p95 Latency (ms) | Note |
| :--- | :---: | :---: | :--- |
| **MediaPipe Hand Tracking (720p)** | 32.05 ms | 36.32 ms | Up to 2 hands tracked |
| **Landmark Normalization (30 frames)** | 0.85 ms | 1.47 ms | Wrist-relative & hand-scale invariant |
| **Model: PyTorch Float32** | 13.81 ms | 18.95 ms | Full-precision PyTorch |
| **Model: ONNX Runtime Float32** | **2.87 ms** | **4.23 ms** | Default engine in `app.py` (fastest + full 90.20% acc) |
| **Model: ONNX INT8 Quantized** | 4.18 ms | 10.51 ms | Dynamic INT8 quantized weights |
| **HUD Drawing & Smoothing** | 1.28 ms | 1.78 ms | OpenCV HUD overlay & debounce FSM |
| **End-to-End Pipeline (Benchmark Script)** | **37.51 ms** | **43.14 ms** | **26.7 FPS** (`evaluate.py` INT8 benchmark sum) |

---

## 4. Environmental Robustness Analysis

Evaluated across 24 simulated stress configurations (`results/robustness_curves.png`):

1. **Noise / Sensor Jitter ($\sigma \in [0.00, 0.08]$)**: Degrades gracefully from ~91% at $\sigma=0.00$ to ~84% at $\sigma=0.04$ and ~70% at severe jitter $\sigma=0.08$.
2. **Viewpoint Rotation ($0^\circ\text{–}25^\circ$)**: Nearly flat from ~91% ($0^\circ$) to ~90% ($15^\circ$) and ~81% at $25^\circ$, aided by rotation-invariant distance and curl-cosine features.
3. **Camera Distance Scaling ($0.8\times\text{–}1.3\times$)**: Remains steady at ~91% across all scales due to wrist-centric hand-span normalization.
4. **Frame Drop Probability ($0.00\text{–}0.30$)**: Drops gently from ~91% at 0% frame loss to ~86% even at 30% dropped frames.

---

## 5. Confidence-Coverage Tradeoff

Evaluated across $\tau \in [0.10, 0.95]$ (`results/confidence_tradeoff.png`):
- At $\tau \le 0.40$: **100%** coverage at **90.2%** accuracy (live runtime starts at $\tau = 0.35$, adjustable via `+`/`-`).
- At $\tau = 0.60$: ~87.5% coverage with ~95.4% accepted accuracy.
- At $\tau = 0.75$: ~81.5% coverage with ~97.2% accepted accuracy.
- At $\tau = 0.90$: ~73% coverage with ~99.4% accepted accuracy.

---

## 6. Incremental Learning & Catastrophic Forgetting

Evaluated by training on 45 base classes and adding 6 new dynamic classes (`good`, `morning`, `name`, `doctor`, `school`, `where`), recorded in `results/incremental_learning.csv`:

| Continual Learning Method | Old-Class Retention (%) | New-Class Accuracy (%) | Overall Accuracy (%) | Forgetting Delta (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Before Adding New Signs (45 classes)** | 88.89% | 0.00% | 78.43% | 0.00% |
| **Naive Fine-Tuning (No Rehearsal)** | 3.78% | 100.00% | 15.10% | 85.11% |
| **Exemplar Rehearsal (6 exemplars/class)** | **73.22%** | **100.00%** | **76.37%** | **15.67%** |

---

## 7. Honest Failure Analysis & Confused Pairs

Top misclassifications observed on held-out `signer_5` (`results/top_confusions.json`, 20 samples per class):

1. **`K` → `8` (20 errors)**: Both synthetic definitions share identical finger curls and spread parameters (thumb, index, and middle extended with ring and pinky curled), making them visually indistinguishable without wrist-tilt differentiation.
2. **`R` → `U` (14 errors)** & **`V` → `R` (7 errors)**: All three signs extend only index and middle fingers; subtle spread differences between crossed/close/open index-middle fingers blur across signer tilt variations.
3. **`L` → `7` (12 errors)**: Both extend thumb and index finger roughly perpendicularly; minor wrist roll differences separate them cleanly only in frontal poses.
4. **`M` → `N` (10 errors)**: Closed fist shapes with three vs. two fingers folded over the thumb produce close landmark distances when viewed with hand tilt.
5. **`T` → `S` (10 errors)**, **`A` → `S` (9 errors)**, **`A` → `T` (6 errors)**: Compact closed-fist variants where only subtle thumb tuck differences separate the classes.

---

## 8. Limitations

1. **Synthetic Benchmark Training Data**: The current checkpoints in `models/` are trained on the biomechanical synthetic landmark generator (`signer_1`–`signer_3`), as no real signer dataset folders (`data/real_*`) have been recorded yet. Real webcam tracking introduces subtle anatomical proportions and hand-palm orientations not fully captured by synthetic bone templates; collecting real samples via `python src/data/collect_real_samples.py` and fine-tuning via `python train_and_eval_real.py` is recommended for personalized real-world accuracy.
2. **Absence of Non-Manual Markers (NMM)**: Tracks hand landmarks only; facial expressions and head movements used in natural ISL grammar are out of scope.
3. **Inter-Hand Occlusion**: Monocular MediaPipe tracking degrades when one hand overlaps behind the other in two-handed signs.
