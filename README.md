# road-anomaly-classifier

# RoadGuard CV — Milestone 1: HOG + SVM Road Hazard Classifier

**Course**: Image Processing | **City of Berlin Smart Mobility Division — 2026**

Binary road hazard classification pipeline: **Potholes vs Debris / Road Objects**

---

## Pipeline Overview

```
iCrawler (Web Scraping) → Preprocessing → HOG Features → SVM Training → Evaluate & Save
```

| Step | Module | Description |
|------|--------|-------------|
| 1 | `src/scraper.py` | iCrawler-based image scraper (Google/Bing/Baidu) |
| 2 | `src/preprocessor.py` | Grayscale, resize 128×128, denoise, CLAHE, sharpen |
| 3 | `src/feature_extractor.py` | HOG extraction — 1,764-dim feature vectors |
| 4 | `src/train_classifier.py` | SVM (RBF) + GridSearchCV + evaluation |
| 5 | `src/predict.py` | Single-image & batch inference |

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Scrape images
```bash
python src/scraper.py --count 150 --engine bing
```
Scrapes ≥150 potholes and ≥150 debris images into `data/raw/`.

### 3. Preprocess
```bash
python src/preprocessor.py --size 128
```
Validates, denoises, CLAHE-equalises, and resizes all images → `data/processed/`.

### 4. Train & evaluate
```bash
python src/train_classifier.py
```
Runs GridSearchCV over SVM hyperparameters, evaluates on held-out 20% test set, saves:
- `models/roadguard_hog_svm.pkl` — trained Pipeline
- `results/confusion_matrix.png`
- `results/roc_curve.png`
- `results/metrics.json`

### 5. Predict on a new image
```bash
python src/predict.py --image photo.jpg --visualize
```

### 6. Batch predict on a folder
```bash
python src/predict.py --folder /path/to/dashcam/frames/
```

### 7. Open EDA notebook
```bash
jupyter notebook notebooks/eda_and_results.ipynb
```

---

## Problem Definition

| Item | Detail |
|------|--------|
| Task | Binary image classification |
| Class 0 | Pothole — depression/crater in road surface |
| Class 1 | Debris / Road Object — rocks, cargo, branches, tire fragments |
| Input | Single road-surface image (128×128 px, grayscale) |
| Output | Predicted class + confidence score (0.0–1.0) |
| Baseline method | HOG feature extraction + SVM classification |
| Dataset target | ≥100 images per class |
| Train/test split | 80% / 20% stratified |
| Evaluation | Accuracy, F1 (weighted), Precision, Recall, ROC-AUC, CV F1 |

---

## HOG Feature Extraction

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `orientations` | 9 | Covers 0°–180° unsigned gradients |
| `pixels_per_cell` | (16, 16) | Captures local texture patch |
| `cells_per_block` | (2, 2) | 32×32 px normalisation window |
| `block_norm` | L2-Hys | Robust to gradient outliers |
| Image size | 128×128 | Balance: detail vs speed |

**Feature vector length**: `7×7 blocks × 4 cells × 9 orientations = 1,764 dimensions`

---

## SVM Classification Pipeline

```
Image → HOG Features → StandardScaler → SVM (RBF) → Prediction + Confidence
```

- `StandardScaler` is critical: normalises HOG magnitudes before kernel computation
- `predict_proba()` enables confidence scoring (0–100%)
- `class_weight='balanced'` handles minor class imbalance

---

## Project Structure

```
road-anomaly-classifier/
├── src/
│   ├── scraper.py              # iCrawler image scraper
│   ├── preprocessor.py         # Image cleaning & normalisation
│   ├── feature_extractor.py    # HOG feature extraction
│   ├── train_classifier.py     # SVM training, GridSearchCV, evaluation
│   └── predict.py              # Inference (single image + batch)
├── notebooks/
│   └── eda_and_results.ipynb   # EDA + visualisations + results
├── data/
│   ├── raw/
│   │   ├── potholes/           # Raw scraped pothole images
│   │   └── debris/             # Raw scraped debris images
│   ├── processed/
│   │   ├── potholes/           # Preprocessed 128×128 PNG images
│   │   └── debris/
│   └── features/
│       ├── X.npy               # HOG feature matrix (N × 1764)
│       └── y.npy               # Labels (N,)
├── models/
│   └── roadguard_hog_svm.pkl   # Trained sklearn Pipeline
├── results/
│   ├── metrics.json            # Evaluation metrics
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── ...
└── requirements.txt
```

---

## Example Inference Output

**Single image:**
```
Image      : road_photo.jpg
Prediction : POTHOLE
Confidence : 91.4%
Proba      : {pothole: 91.4%, debris: 8.6%}
```

**Batch folder:**
```
frame_001.jpg → POTHOLE (94.2%)
frame_002.jpg → DEBRIS (87.1%)
frame_003.jpg → POTHOLE (78.9%)
...
Summary: 47 potholes · 12 debris · 59 total processed
```

---

*RoadGuard CV | City of Berlin Smart Mobility Division | 2026*
