# Indian Sign Language (ISL) Datasets & Acquisition Guide

This document outlines public Indian Sign Language datasets, their structures, licensing, and exact procedures to download and integrate them into this project.

---

## 1. Public ISL Datasets

### A. INCLUDE Dataset (ACM Multimedia 2020)
* **Authors**: AI4Bharat & Indian Institute of Technology (IIT) Madras
* **Paper**: *INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition*
* **Access**: [Zenodo Record](https://zenodo.org/records/4010759) / [GitHub Repository](https://github.com/AI4Bharat/INCLUDE)
* **Overview**:
  - **Classes**: 263 Indian Sign Language word signs
  - **Clips**: 4,287 video clips
  - **Signers**: 7 native deaf signers
  - **Format**: MP4 video files recorded at 1920x1080, 30 FPS under varied indoor and outdoor lighting.
* **Download Steps**:
  ```bash
  # Download metadata and video archives from Zenodo
  curl -L -O https://zenodo.org/records/4010759/files/INCLUDE.zip
  unzip INCLUDE.zip -d data/raw_include/
  ```

### B. ISL Finger-Spelling & Digits (Kaggle / Mendeley)
* **Dataset**: Indian Sign Language Alphabet & Digits (Static Signs: A-Z, 0-9)
* **Access**: [Kaggle ISL Dataset](https://www.kaggle.com/datasets/vaishnaviasonawane/indian-sign-language-dataset)
* **Overview**: RGB image frames of static alphabets and numeric digits captured from multiple subjects with varying skin tones.

---

## 2. Converting Video/Image Datasets to `.npy` Landmark Sequences

To convert raw videos from INCLUDE or custom video datasets into our project's standardized `(30, 126)` landmark `.npy` format:

```bash
# Run the dataset converter script:
python -m src.data.convert_video_dataset --input_dir path/to/raw_videos --output_dir data/
```
The extraction pipeline:
1. Opens each video file using OpenCV.
2. Extracts dual-hand landmarks per frame using `MediaPipeHandsDetector`.
3. Normalizes landmarks with `LandmarkNormalizer` (wrist-relative translation and hand-scale invariance).
4. Interpolates missed detections and resamples to exactly 30 frames using `SequenceProcessor`.
5. Saves clean NumPy arrays at `data/<signer_id>/<label>/<sample_id>.npy`.

---

## 3. Real-Time Data Collection (`collect_data.py`)

If you want to record custom signers with your webcam:
```bash
python collect_data.py --signer_id signer_1 --condition normal_lighting
```
- Includes on-screen countdowns, progress bars, and dual-hand skeleton visualization.
- Saves directly to `data/<signer_id>/<label>/`.
