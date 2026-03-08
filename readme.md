# 🧠 CNN Image Classification (From Scratch)

This project implements an end-to-end Convolutional Neural Network (CNN) from scratch for object classification using two image datasets:

- Seat Cover (2 classes)
- Toilet (3 classes)

The system focuses on correct preprocessing, aspect-ratio preserving resizing with padding, training with and without data augmentation, rigorous evaluation, and deployment through a GUI and API.

---

## 📌 Objectives

- Build a CNN from scratch (no transfer learning)
- Preserve aspect ratio using padding
- Train models with and without data augmentation
- Compare performance between baseline and augmented models
- Evaluate using standard classification metrics
- Deploy model using GUI and API

---

## 📂 Datasets

Two datasets are used:

### Seat Cover Classes
- Elongated  
- Round  

### Toilet Classes
- Aquapro  
- Montecarlo  
- Smart  

---

## 📁 Dataset Structure (Working Split)

```
data/
└── splits/
├── Seat Cover/
│ ├── train/
│ │ ├── Elongated/
│ │ └── Round/
│ ├── val/
│ │ ├── Elongated/
│ │ └── Round/
│ └── test/
│ ├── Elongated/
│ └── Round/
│
└── Toilets/
├── train/
│ ├── Aquapro/
│ ├── Montecarlo/
│ └── Smart/
├── val/
│ ├── Aquapro/
│ ├── Montecarlo/
│ └── Smart/
└── test/
├── Aquapro/
├── Montecarlo/
└── Smart/
```


Original raw datasets remain unchanged.  
Train/Val/Test splits are created by copying images.

---

## ⚙️ Environment

- Python 3.10  
- PyTorch  
- torchvision  
- scikit-learn  
- matplotlib  
- PIL  
- Streamlit  
- FastAPI  

GPU acceleration supported (CUDA / Apple MPS).

---

## 🖼️ Preprocessing

Images have varying sizes and aspect ratios.  
To prevent distortion:

- Resize longest side to 224  
- Pad remaining sides to form 224×224 image  
- Normalize pixel values  

Two pipelines:

- Base Transform (no augmentation)  
- Augmented Transform (flip, rotation, color jitter)

---

## 🏗️ CNN Architecture (From Scratch)

Architecture:

```
Input (3×224×224)
→ Conv(32) → ReLU → MaxPool
→ Conv(64) → ReLU → MaxPool
→ Conv(128) → ReLU → MaxPool
→ Flatten
→ FC(256) → ReLU → Dropout
→ Output Layer
```


- Seat Cover output: 2 neurons  
- Toilet output: 3 neurons  

---

## 🔁 Training Setup

- Loss Function: CrossEntropyLoss  
- Optimizer: Adam (lr = 0.001)  
- Epochs: 10  
- Batch Size: 32  

Four models trained:

- Seat Cover — No Augmentation  
- Seat Cover — With Augmentation  
- Toilet — No Augmentation  
- Toilet — With Augmentation  

---

## 📊 Evaluation

Models are evaluated using:

- Accuracy  
- Precision  
- Recall  
- F1-score  
- Confusion Matrix  

Misclassified samples are visualized and saved for analysis.

---

## 📈 Test Results Summary

Seat Cover:
- No Augmentation → Best Model  
- Augmentation reduced performance

Toilet:
- No Augmentation → Best Model  
- Achieved near-perfect performance

Augmentation was less effective due to small dataset size and shape sensitivity.

---

## 💾 Saved Trained Models

- seat_no_aug_final.pth  
- seat_aug_final.pth  
- toilet_no_aug_final.pth  
- toilet_aug_final.pth  

Only the best-performing models are used for inference.

---

## 🔍 Minimal Inference

Single-image inference implemented to load saved models and predict class with confidence.

Example:

Prediction: Elongated  
Confidence: 0.62  

---

## 🖥️ Streamlit GUI

A GUI is implemented using Streamlit for interactive inference.

Features:
- Dataset selector (Seat Cover / Toilet)
- Image upload with preview
- Predicted class label
- Confidence percentage
- Class probability bars
- Display of test-set metrics (Accuracy, Precision, Recall, F1)

Run:
```
streamlit run app.py
```

---

## 🎥 GUI Demo (GIF)

The following demo GIFs demonstrate end-to-end inference using trained CNN models:

- Seat Cover Demo: `demo_seatcover.gif`
- Toilet Demo: `demo_toilet.gif`

Each demo shows:
- Image upload
- Model prediction
- Confidence score
- Class probability distribution

---

## 🌐 FastAPI

A REST API endpoint allows image upload and returns JSON prediction.

Run:
```
uvicorn api:app --reload
```



Open:
```
http://127.0.0.1:8000/docs
```

The API uses the same trained models as the Streamlit interface.

---

## ✅ Completed

- Dataset preparation  
- Aspect ratio preserving preprocessing  
- CNN from scratch  
- Baseline training  
- Augmented training  
- Metrics & confusion matrices  
- Misclassification analysis  
- Best model selection  
- Saved trained models  
- Minimal inference  
- Streamlit GUI  
- FastAPI API  
- GUI demo GIFs  

---

## 👤 Author

Bhavya Pandya  
Master’s Student – Artificial Intelligence  

I reviewed standard practices for dataset splitting and made adjustments based on dataset size to ensure stable validation and test evaluation. Despite a reduced training proportion, the models demonstrate effective learning behavior, supported by decreasing training loss and strong validation performance.


labelme data/raw/Toilets
labelme2yolo --json_dir labels/annotations --output_dir yolo_dataset toilet

total images count with annotations
find labels/annotations -name "*.json" | wc -l

find labels/annotations -name "*.json" | wc -l
find data/raw/Toilets -name "*.json" | wc -l

labelme data/raw/Toilets 

conda activate sprint2-cnn

(sprint2-cnn) ompandya@Oms-MacBook-Air cv-sprint-1 % git log --oneline -1
224f00a (HEAD -> main) Finish YOLO detection & segmentation notebook
(sprint2-cnn) ompandya@Oms-MacBook-Air cv-sprint-1 % 

(sprint2-cnn) ompandya@Oms-MacBook-Air cv-sprint-1 % git log --oneline -1
5ba08cf (HEAD -> main) Last updated
(sprint2-cnn) ompandya@Oms-MacBook-Air cv-sprint-1 % 