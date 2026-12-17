# Sign Language Translator (MediaPipe + CNN-LSTM)

A complete, runnable, real-time Indian Sign Language (ISL) to Text & Speech system engineered for standard laptop CPUs without specialized hardware accelerators.

![Sign Language Translator](results/confusion_matrix.png)

---

## Key Features

1. **Static & Dynamic Sign Vocabulary**: Unifies 26 static alphabets (A–Z), 10 static digits (0–9), and 15 dynamic everyday word signs into a single 30-frame sequence pipeline.
2. **Dual-Hand 3D Landmark Representation**: 2 hands $\times$ 21 landmarks $\times$ 3 coordinates $(x,y,z) = 126$ features. Invariant to camera translation and hand scale.
3. **Confidence-Aware Gating & Temporal Smoothing**: Rejects low-confidence inferences ($< 0.75$) with `"Please repeat"`. Rolling majority voting eliminates frame-to-frame flicker.
4. **Sentence Builder FSM**: Debounces rapid gestures, automatically detects word boundaries when hands leave the frame, and provides on-screen backspace and clear controls.
5. **Decoupled Non-Blocking Speech Synthesis**: Background worker daemon runs `pyttsx3` (with `gTTS` fallback) without freezing video playback.
6. **Signer-Independent Evaluation**: Zero sequence leakage across signers (`signer_1`, `signer_2`, `signer_3` Train; `signer_4` Val; `signer_5` Test).
7. **Incremental Vocabulary Workflow**: Add new signs on-the-fly and combat catastrophic forgetting using exemplar memory rehearsal.
8. **Ultra-Low Latency CPU Runtime**: ONNX Runtime INT8 quantization enables real-time 30 FPS inference on standard CPUs.

---

## Project Structure

```text
sign_language_translator/
├── config.yaml                     # Central system configuration
├── requirements.txt                # Pinned python dependencies
├── README.md                       # Setup and user guide
├── REPORT.md                       # Comprehensive empirical evaluation report
├── collect_data.py                 # Multi-signer webcam landmark collector
├── train.py                        # Model training and baseline comparison
├── evaluate.py                     # Evaluation suite, latency, robustness & confusion matrix
├── app.py                          # Live real-time translator with HUD & speech
├── tests/                          # 15 unit tests covering preprocessing, models, FSM
├── src/
│   ├── data/                       # Datasets, augmentations, and synthetic generator
│   ├── preprocessing/              # Landmark normalization, sequence interpolation
│   ├── mediapipe_utils/            # Dual-hand landmark extraction & rendering
│   ├── models/                     # CNN-LSTM, SingleFrameMLP, PureCNN, PureLSTM, ONNX export
│   ├── sentence_builder/           # FSM temporal smoothing and debounce engine
│   ├── tts/                        # Decoupled non-blocking audio engine
│   └── incremental/                # Exemplar memory buffer and continual learning
├── data/                           # Data directory organized by signer_id/label/*.npy
├── models/                         # Saved checkpoints, ONNX models, and label mappings
├── results/                        # Confusion matrices, latency tables, robustness plots
└── docs/
    └── DATASETS.md                 # Public ISL datasets documentation (INCLUDE, Zenodo)
```

---

## Quickstart & Installation

### 1. Prerequisites
- Python 3.10 or 3.11
- Operating System: Windows, macOS, or Linux
- Standard webcam and CPU

### 2. Setup Virtual Environment

#### Windows (PowerShell):
```powershell
# Create virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# Install pinned dependencies
pip install -r requirements.txt
```

#### macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage Guide

### 1. Run Live Real-Time Translator (`app.py`)
Launch the live webcam interface:
```bash
python app.py
```
#### Interactive Keyboard Controls:
- **`q`** : Quit application
- **`c`** : Clear running sentence
- **`b`** : Backspace (delete last confirmed word)
- **`t`** : Toggle Text-to-Speech audio on / off
- **`+`** / **`-`** : Dynamically adjust confidence threshold

#### Automated Headless Self-Test (Verification without Webcam):
```bash
python app.py --headless
```

---

### 2. Record Custom Physical Signs (`collect_data.py`)
Record labeled 30-frame landmark sequences for new signers and environments:
```bash
python collect_data.py --signer_id my_signer_1 --condition normal --samples_per_class 15
```
Includes on-screen countdowns (`3... 2... 1... RECORDING`), visual progress bars, and hand presence checks.

---

### 3. Train Models (`train.py`)
Train the primary CNN-LSTM and all three comparative baseline models on the signer-independent split:
```bash
python train.py
```
Outputs saved checkpoints, training summaries, and ONNX models into `models/`.

---

### 4. Run Evaluation Suite (`evaluate.py`)
Generate the complete evaluation benchmarks on the unseen test signer:
```bash
python evaluate.py
```
Outputs generated in `results/`:
- `results/confusion_matrix.png`
- `results/baseline_comparison.csv`
- `results/latency_benchmark.csv`
- `results/robustness_curves.png`
- `results/confidence_tradeoff.png`
- `results/top_confusions.json`

---

### 5. Run Incremental Rehearsal Experiment
Measure catastrophic forgetting mitigation when extending the vocabulary:
```bash
python src/incremental/run_incremental_experiment.py
```
Generates `results/incremental_learning.png` and `results/incremental_learning.csv`.

---

### 6. Run Unit Tests
Execute the complete test suite:
```bash
pytest tests/ -v
```
All 15 unit tests verify normalization, scale invariance, sequence interpolation, model forward passes, ONNX numerical parity, confidence gating, debounce timeouts, and sentence builder FSM.

---

## Limitations & Future Work

1. **Non-Manual Markers**: Indian Sign Language incorporates facial expressions and head nods. Future releases will integrate MediaPipe Face Mesh landmarks.
2. **Continuous Sentence Recognition (CTC)**: Currently operates on segmented gesture windows with debounce. Future versions can incorporate CTC loss / Connectionist Temporal Classification for continuous fluent stream decoding.
3. **Two-Way Communication**: Clean hooks are left for integrating Whisper or speech-to-text to enable two-way conversational translation.
