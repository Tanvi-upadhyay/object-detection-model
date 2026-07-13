import os
import io
import base64
import pickle
import numpy as np
from PIL import Image

# 1. Limit PyTorch CPU thread count BEFORE importing torch to keep RAM & CPU low
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import cv2
import torch
import torchvision.transforms as T
import faiss
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List

torch.set_num_threads(1)

app = FastAPI(title="Smart Checkout API (YOLOv8 + DINOv2 + FAISS)")

# Enable CORS for easy local testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Paths to models & database
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dino_dir = os.path.join(BASE_DIR, "dino_faiss")
index_path = os.path.join(dino_dir, "dino_faiss.index")
metadata_path = os.path.join(dino_dir, "label_map.pkl")
custom_weights_path = os.path.join(BASE_DIR, "swiftcart_runs", "train_product_detector", "weights", "best.pt")

# Global variables for models
dino_model = None
faiss_index = None
dino_metadata = None
dino_transform = None
yolo_model = None
device = torch.device("cpu")

# Cosine similarity threshold for FAISS matching
CONFIDENCE_THRESHOLD = 0.30

# Simple local database map for pricing and SKUs (self-contained catalog)
CATALOG = {
    "bisleri": {"name": "Bisleri Water Bottle 1L", "price": 20.00, "sku": "BTL-001"},
    "amul": {"name": "Amul Taaza Milk 1L", "price": 68.00, "sku": "MLK-001"},
    "lays": {"name": "Lay's Classic Chips 52g", "price": 20.00, "sku": "SNK-001"},
    "parle": {"name": "Parle-G Biscuits 800g", "price": 60.00, "sku": "BSC-001"},
    "maggi": {"name": "Maggi Noodles 70g", "price": 14.00, "sku": "NDL-001"},
    "coca": {"name": "Coca Cola 750ml", "price": 40.00, "sku": "DRK-001"},
    "real": {"name": "Real Mixed Fruit Juice 1L", "price": 125.00, "sku": "JCE-001"},
    "surf": {"name": "Surf Excel Detergent 1kg", "price": 245.00, "sku": "CLN-001"},
    "dove": {"name": "Dove Shampoo 340ml", "price": 320.00, "sku": "PRS-001"},
    "cadbury": {"name": "Cadbury Dairy Milk 100g", "price": 95.00, "sku": "CHC-001"},
    "ferrero": {"name": "Ferrero Rocher Box", "price": 180.00, "sku": "FRR-001"},
}

def get_product_details(label: str):
    label_lower = label.lower()
    for key, value in CATALOG.items():
        if key in label_lower:
            return value
    # Dynamic fallback: generate a unique SKU based on label to prevent cart collisions
    import hashlib
    clean_name = label.replace("_", " ").title()
    label_hash = hashlib.md5(label.encode('utf-8')).hexdigest()[:6].upper()
    unique_sku = f"GEN-{label_hash}"
    return {"name": clean_name, "price": 19.99, "sku": unique_sku}

# 3. Load Models on startup
@app.on_event("startup")
def load_models():
    global dino_model, faiss_index, dino_metadata, dino_transform, yolo_model
    
    # A. Load YOLOv8 for object localization
    try:
        from ultralytics import YOLO
        if os.path.exists(custom_weights_path):
            print(f"Loading custom YOLO weights: {custom_weights_path}")
            yolo_model = YOLO(custom_weights_path)
        else:
            print("No custom YOLO weights found. Loading default pre-trained YOLOv8 Nano...")
            yolo_model = YOLO("yolov8n.pt")
    except Exception as e:
        print(f"Error loading YOLOv8: {e}")
        raise RuntimeError("Failed to load YOLOv8 model")

    # B. Load FAISS index database
    print(f"Checking DINO+FAISS files in: {dino_dir}...")
    if not os.path.exists(index_path) or not os.path.exists(metadata_path):
        print(f"Error: FAISS files not found at {index_path} or {metadata_path}")
        raise RuntimeError("FAISS index files missing. Run index_dataset.py first.")
        
    print("Loading FAISS index...")
    faiss_index = faiss.read_index(index_path)
    
    print("Loading label map metadata...")
    with open(metadata_path, "rb") as f:
        meta_data = pickle.load(f)
    dino_metadata = meta_data["metadata"]
    
    # C. Load DINOv2 feature extractor
    print("Loading DINOv2 model from PyTorch Hub...")
    dino_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
    dino_model.to(device)
    dino_model.eval()
    
    dino_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    print("YOLOv8 + DINOv2 + FAISS pipeline successfully initialized!")

# 4. Pydantic request models
class ClassifyPayload(BaseModel):
    image: str  # Base64 encoded JPEG/PNG frame

# 5. API Endpoints
@app.get("/api/health")
def health_check():
    status = "healthy" if (dino_model is not None and faiss_index is not None and yolo_model is not None) else "loading"
    return {"status": status, "engine": "YOLOv8 + DINOv2 + FAISS", "device": str(device)}

@app.post("/api/classify")
async def classify_image(payload: ClassifyPayload):
    if dino_model is None or faiss_index is None or yolo_model is None:
        raise HTTPException(status_code=503, detail="Model pipeline is still loading")
        
    try:
        # A. Decode base64 image into OpenCV format
        header, encoded = payload.image.split(",", 1) if "," in payload.image else ("", payload.image)
        img_bytes = base64.b64decode(encoded)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image payload")
            
        # B. Run YOLOv8 to locate all objects in the frame
        yolo_results = yolo_model(frame, conf=0.15, verbose=False)
        detections = []
        
        # Check if we are running COCO classes or custom classes
        is_custom = os.path.exists(custom_weights_path)
        exclude_classes = ["person", "chair", "couch", "dining table", "bed", "toilet", "tv", "laptop", "keyboard", "mouse"]
        
        for result in yolo_results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                yolo_class_name = yolo_model.names[cls_id]
                
                # Exclude human and furniture detections, passing all potential product regions to DINO
                if not is_custom and yolo_class_name in exclude_classes:
                    continue
                
                # Verify box is large enough to contain a product crop
                if (x2 - x1) >= 10 and (y2 - y1) >= 10:
                    # Crop object region
                    obj_crop = frame[y1:y2, x1:x2]
                    
                    # Convert to RGB PIL image for DINOv2
                    obj_crop_rgb = cv2.cvtColor(obj_crop, cv2.COLOR_BGR2RGB)
                    obj_crop_pil = Image.fromarray(obj_crop_rgb)
                    
                    # C. Compute DINOv2 Embeddings
                    img_tensor = dino_transform(obj_crop_pil).unsqueeze(0).to(device)
                    with torch.no_grad():
                        features = dino_model(img_tensor)
                        
                    # Normalize for inner product (cosine similarity)
                    features = features / features.norm(dim=-1, keepdim=True)
                    query_vector = features[0].cpu().numpy().reshape(1, -1).astype("float32")
                    
                    # D. Query FAISS Database
                    distances, indices = faiss_index.search(query_vector, 1)
                    
                    if indices.size > 0 and indices[0][0] != -1:
                        similarity = float(distances[0][0])
                        idx_match = indices[0][0]
                        match_info = dino_metadata[idx_match]
                        predicted_class = match_info["class_name"]
                        
                        # E. Check similarity confidence threshold
                        if similarity < CONFIDENCE_THRESHOLD:
                            name = "Unknown Item"
                            price = 0.00
                            sku = "UNK-000"
                        else:
                            details = get_product_details(predicted_class)
                            name = details["name"]
                            price = details["price"]
                            sku = details["sku"]
                            
                        detections.append({
                            "label": name,
                            "confidence": round(similarity * 100, 2),
                            "bbox": [x1, y1, x2, y2],
                            "price": price,
                            "sku": sku
                        })
                        
        return {
            "success": True,
            "detections": detections
        }
            
    except Exception as e:
        print(f"Error classifying frame: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# 6. Serve frontend static files
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir)

app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000)
