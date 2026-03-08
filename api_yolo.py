from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
from PIL import Image
import io

app = FastAPI(title="YOLOv8 Toilet Detection API")

# -----------------------------
# Load Models
# -----------------------------
detect_model = YOLO("models/yolov8n-toilet-3class-detect.pt")
seg_model = YOLO("models/yolov8n-toilet-3class-seg.pt")

# -----------------------------
# Health Check
# -----------------------------
@app.get("/")
def root():
    return {"status": "API running"}

# -----------------------------
# Prediction Endpoint
# -----------------------------
@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    conf: float = 0.25,
    task: str = "detection",
):

    image = Image.open(io.BytesIO(await file.read())).convert("RGB")

    task_normalized = task.strip().lower()
    model = seg_model if task_normalized == "segmentation" else detect_model
    results = model(image, conf=conf)
    result = results[0]

    detections = []
    names = result.names if isinstance(result.names, dict) else {}

    if result.boxes is not None:
        for b in result.boxes.data.tolist():
            class_id = int(b[5]) if len(b) > 5 else -1
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": str(names.get(class_id, class_id)),
                    "x1": float(b[0]),
                    "y1": float(b[1]),
                    "x2": float(b[2]),
                    "y2": float(b[3]),
                    "confidence": round(float(b[4]), 4),
                }
            )

    return {
        "num_detections": len(detections),
        "detections": detections,
        "mask_present": bool(getattr(result, "masks", None) is not None),
    }
