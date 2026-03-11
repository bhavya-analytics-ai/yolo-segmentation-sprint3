# YOLOv8 Toilet Brand Detection & Instance Segmentation
### Custom-annotated 3-class CV pipeline - detection + pixel-level segmentation, built and deployed end-to-end.

![Stack](https://img.shields.io/badge/Stack-YOLOv8%20%7C%20FastAPI%20%7C%20Streamlit-3776AB?style=flat&logo=python&logoColor=white)
![mAP](https://img.shields.io/badge/mAP%400.5-0.995-brightgreen?style=flat)
![Recall](https://img.shields.io/badge/Recall-1.000-brightgreen?style=flat)
![Classes](https://img.shields.io/badge/Classes-3-orange?style=flat)

---

## What This Is

A full computer vision pipeline for toilet brand detection and instance segmentation using YOLOv8. Custom dataset, custom annotations, two trained models, and full deployment via Streamlit and FastAPI.

Three classes: **Aquapro, Montecarlo, Smart.**

---

## Results

### Detection Performance

| Metric | Score |
|--------|-------|
| Precision | 0.978 |
| Recall | **1.000** |
| mAP@0.5 | **0.995** |
| mAP@0.5:0.95 | 0.944 |

### Per-Class Breakdown

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|-------|-----------|--------|---------|--------------|
| Aquapro | 0.945 | 1.00 | 0.995 | 0.979 |
| Montecarlo | 0.993 | 1.00 | 0.995 | 0.911 |
| Smart | 0.998 | 1.00 | 0.995 | 0.943 |

Recall of 1.0 across all three classes on a custom annotated dataset.

---

## Pipeline

```
Dataset Collection
-> Annotation (LabelMe - polygon masks)
-> Conversion to YOLO segmentation format
-> Train / Val split
-> YOLOv8 Training (Detection + Segmentation)
-> Evaluation (mAP, PR curves, confusion matrix)
-> Deployment (Streamlit GUI + FastAPI)
```

---

## Dataset

242 annotated images across three toilet brands. Each image annotated in LabelMe with polygon masks, then converted to normalized YOLO segmentation format via a custom conversion script.

```
yolo_dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── dataset.yaml
```

---

## Models

Two YOLOv8n variants trained on the same dataset:

| Model | Purpose | Epochs | Batch |
|-------|---------|--------|-------|
| YOLOv8n Detection | Bounding box + class | 50 | 8 |
| YOLOv8n Segmentation | Pixel-level mask + class | 50 | 4 |

Both models saved to `models/` and used for inference.

---

## Deployment

### Streamlit Dashboard
Upload single or multiple images, switch between detection and segmentation mode, adjust confidence threshold, view and download annotated results.

```bash
streamlit run app_yolo.py
```

## Dashboard Preview
![Dashboard](assets/dashboard_preview.png)

### FastAPI Endpoint
Programmatic inference via `POST /predict`.

```bash
uvicorn api_yolo:app --reload
```

Example response:
```json
{
  "detections": [
    {
      "class_name": "Montecarlo",
      "confidence": 0.97,
      "x1": 120, "y1": 95,
      "x2": 480, "y2": 410
    }
  ]
}
```

---

## Repo Structure

```
cv-sprint-1/
├── app_yolo.py
├── api_yolo.py
├── models/
│   ├── yolov8n-toilet-3class-detect.pt
│   └── yolov8n-toilet-3class-seg.pt
├── yolo_dataset/
├── runs/
│   ├── detect/
│   └── segment/
├── data/raw/
├── notebooks/
└── requirements.txt
```

---

**Bhavya Pandya** · [LinkedIn](https://www.linkedin.com/in/bhavya-91p/) · M.S. Data Analytics, LIU Brooklyn
