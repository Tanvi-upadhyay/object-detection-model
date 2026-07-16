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
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import json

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
CONFIDENCE_THRESHOLD = 0.52

catalog_file_path = os.path.join(BASE_DIR, "smart-checkout", "catalog.json")
CATALOG = {}

def load_catalog():
    global CATALOG
    if os.path.exists(catalog_file_path):
        try:
            with open(catalog_file_path, "r") as f:
                CATALOG = json.load(f)
        except Exception as e:
            print(f"Error loading catalog.json: {e}")
            CATALOG = {}
    else:
        CATALOG = {
            "bisleri": {"name": "Bisleri Water Bottle 1L", "price": 20.0, "sku": "BTL-001", "stock": 45},
            "amul": {"name": "Amul Taaza Milk 1L", "price": 68.0, "sku": "MLK-001", "stock": 12},
            "lays": {"name": "Lay's Classic Chips 52g", "price": 20.0, "sku": "SNK-001", "stock": 3},
            "parle": {"name": "Parle-G Biscuits 800g", "price": 60.0, "sku": "BSC-001", "stock": 25},
            "maggi": {"name": "Maggi Noodles 70g", "price": 14.0, "sku": "NDL-001", "stock": 8},
            "coca": {"name": "Coca Cola 750ml", "price": 40.0, "sku": "DRK-001", "stock": 30},
            "real": {"name": "Real Mixed Fruit Juice 1L", "price": 125.0, "sku": "JCE-001", "stock": 15},
            "surf": {"name": "Surf Excel Detergent 1kg", "price": 245.0, "sku": "CLN-001", "stock": 6},
            "dove": {"name": "Dove Shampoo 340ml", "price": 320.0, "sku": "PRS-001", "stock": 2},
            "cadbury": {"name": "Cadbury Dairy Milk 100g", "price": 95.0, "sku": "CHC-001", "stock": 4},
            "ferrero": {"name": "Ferrero Rocher Box", "price": 180.0, "sku": "FRR-001", "stock": 18}
        }
        save_catalog()

def save_catalog():
    try:
        with open(catalog_file_path, "w") as f:
            json.dump(CATALOG, f, indent=4)
    except Exception as e:
        print(f"Error saving catalog: {e}")

load_catalog()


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

class TrainPayload(BaseModel):
    image: str
    name: str
    price: float

# 5. API Endpoints
@app.get("/api/health")
def health_check():
    status = "healthy" if (dino_model is not None and faiss_index is not None and yolo_model is not None) else "loading"
    return {"status": status, "engine": "YOLOv8 + DINOv2 + FAISS", "device": str(device)}

@app.post("/api/train")
async def train_product(payload: TrainPayload):
    if dino_model is None or faiss_index is None:
        raise HTTPException(status_code=503, detail="Model pipeline is still loading")
        
    try:
        # A. Decode base64 image
        header, encoded = payload.image.split(",", 1) if "," in payload.image else ("", payload.image)
        img_bytes = base64.b64decode(encoded)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image payload")
            
        # B. Convert to PIL and extract DINO features
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        img_t = dino_transform(pil_img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            features = dino_model(img_t)
            
        # C. Normalize and add to FAISS
        features = features / features.norm(dim=-1, keepdim=True)
        vector = features.cpu().numpy().astype('float32')
        faiss_index.add(vector)
        
        # D. Update Metadata Label Map
        dino_metadata.append(payload.name)
        
        # Save FAISS index and metadata to disk for persistence
        faiss.write_index(faiss_index, index_path)
        meta_data_wrap = {"metadata": dino_metadata}
        with open(metadata_path, "wb") as f:
            pickle.dump(meta_data_wrap, f)
            
        # E. Update Product CATALOG in memory
        import hashlib
        clean_name = payload.name.replace("_", " ").title()
        label_hash = hashlib.md5(payload.name.encode('utf-8')).hexdigest()[:6].upper()
        unique_sku = f"TRN-{label_hash}"
        
        CATALOG[payload.name.lower()] = {
            "name": clean_name,
            "price": payload.price,
            "sku": unique_sku
        }
        
        return {"success": True, "message": f"Successfully trained '{clean_name}'", "sku": unique_sku}
        
    except Exception as e:
        print(f"Training error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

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
            
        frame_h, frame_w = frame.shape[:2]
        
        # B. Run YOLOv8 to locate potential objects in the frame
        yolo_results = yolo_model(frame, conf=0.25, verbose=False)
        proposals = []
        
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
                
                proposals.append((x1, y1, x2, y2))
                
        # C. Contour-based proposal generator for custom items
        # Segment high-contrast objects on the scanner tray
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Adaptive threshold to isolate items from background
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                        cv2.THRESH_BINARY_INV, 11, 2)
        
        # Clean noise using morphological closing and opening
        # Use a much larger closing kernel to merge text and textures into solid blobs
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_open)
        
        # We do not subtract internal edges here to avoid shattering products with high-contrast text (like Oreo)
        
        # Find contours on the mask
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        contour_proposals = []
        for cnt in contours:
            cx, cy, cw, ch = cv2.boundingRect(cnt)
            # Filter out tiny noise (must be > 90x90) and full-box boundary contours
            if 90 <= cw <= (frame_w - 15) and 90 <= ch <= (frame_h - 15) and (cw * ch) > 8500:
                contour_proposals.append((cx, cy, cx + cw, cy + ch))
                
        # Merge contour proposals with YOLO detections to prevent duplicate scans
        for cp in contour_proposals:
            cx1, cy1, cx2, cy2 = cp
            is_duplicate = False
            for yp in proposals:
                yx1, yy1, yx2, yy2 = yp
                # Calculate overlap area
                ix1 = max(cx1, yx1)
                iy1 = max(cy1, yy1)
                ix2 = min(cx2, yx2)
                iy2 = min(cy2, yy2)
                
                if ix1 < ix2 and iy1 < iy2:
                    inter_area = (ix2 - ix1) * (iy2 - iy1)
                    cp_area = (cx2 - cx1) * (cy2 - cy1)
                    # If overlap is high (>40%), skip it
                    if (inter_area / cp_area) > 0.40:
                        is_duplicate = True
                        break
            if not is_duplicate:
                proposals.append(cp)
                
        # Fallback: if absolutely nothing is proposed, treat the entire frame as one proposal
        if not proposals:
            proposals.append((0, 0, frame_w, frame_h))
            
        detections = []
        batch_tensors = []
        valid_proposals = []
        
        # D. Gather crop images and stack them for batch processing
        for rx1, ry1, rx2, ry2 in proposals:
            # Constrain crop inside image frame bounds
            rx1 = max(0, min(rx1, frame_w - 1))
            ry1 = max(0, min(ry1, frame_h - 1))
            rx2 = max(0, min(rx2, frame_w))
            ry2 = max(0, min(ry2, frame_h))
            
            if (rx2 - rx1) < 10 or (ry2 - ry1) < 10:
                continue
                
            obj_crop = frame[ry1:ry2, rx1:rx2]
            obj_crop_rgb = cv2.cvtColor(obj_crop, cv2.COLOR_BGR2RGB)
            obj_crop_pil = Image.fromarray(obj_crop_rgb)
            
            img_t = dino_transform(obj_crop_pil)
            batch_tensors.append(img_t)
            valid_proposals.append((rx1, ry1, rx2, ry2))
            
        # E. Perform single-batch inference to optimize CPU memory and throughput
        if batch_tensors:
            batch_tensor = torch.stack(batch_tensors).to(device)
            with torch.no_grad():
                features = dino_model(batch_tensor)
                
            # Normalize and convert embeddings
            features = features / features.norm(dim=-1, keepdim=True)
            query_vectors = features.cpu().numpy().astype('float32')
            
            for idx, query_vector in enumerate(query_vectors):
                rx1, ry1, rx2, ry2 = valid_proposals[idx]
                query_vector = query_vector.reshape(1, -1)
                
                # Query nearest neighbor
                distances, indices = faiss_index.search(query_vector, 1)
                
                if indices.size > 0 and indices[0][0] != -1:
                    similarity = float(distances[0][0])
                    idx_match = indices[0][0]
                    match_info = dino_metadata[idx_match]
                    predicted_class = match_info["class_name"]
                    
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
                        "bbox": [rx1, ry1, rx2, ry2],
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

# 6. Admin and Transactions persistence
class LoginPayload(BaseModel):
    userid: str
    password: str

class TransactionItem(BaseModel):
    sku: str
    name: str
    price: float
    qty: int

class TransactionPayload(BaseModel):
    id: str
    date: str
    time: str
    items: List[TransactionItem]
    total: float
    timestamp: float

class CatalogItemEditPayload(BaseModel):
    sku: str
    name: str
    price: float
    stock: int
    label: Optional[str] = None

transactions_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transactions.json")
creds_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "admin_creds.json")

# Ensure credentials file exists
if not os.path.exists(creds_file_path):
    with open(creds_file_path, "w") as f:
        json.dump({"admin": "admin123"}, f, indent=4)

@app.post("/api/login")
def login(payload: LoginPayload):
    try:
        with open(creds_file_path, "r") as f:
            creds = json.load(f)
        
        if payload.userid in creds and creds[payload.userid] == payload.password:
            return {"success": True, "token": "mock-admin-token-XYZ"}
    except Exception as e:
        print(f"Error reading credentials: {e}")
        
    raise HTTPException(status_code=401, detail="Invalid credentials")

@app.post("/api/transactions")
def add_transaction(payload: TransactionPayload):
    try:
        transactions = []
        if os.path.exists(transactions_file_path):
            with open(transactions_file_path, "r") as f:
                try:
                    transactions = json.load(f)
                except Exception:
                    transactions = []
        
        transactions.append(payload.dict())
        
        with open(transactions_file_path, "w") as f:
            json.dump(transactions, f, indent=4)
            
        # Decrement stock levels in CATALOG
        for item in payload.items:
            for key, val in CATALOG.items():
                if val.get("sku") == item.sku:
                    current_stock = val.get("stock", 50)
                    new_stock = max(0, current_stock - item.qty)
                    CATALOG[key]["stock"] = new_stock
                    break
        save_catalog()
            
        return {"success": True}
    except Exception as e:
        print(f"Error saving transaction: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/transactions")
def get_transactions():
    try:
        transactions = []
        if os.path.exists(transactions_file_path):
            with open(transactions_file_path, "r") as f:
                try:
                    transactions = json.load(f)
                except Exception:
                    transactions = []
        return transactions
    except Exception as e:
        print(f"Error fetching transactions: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/catalog")
def get_catalog():
    return list(CATALOG.values())

@app.post("/api/catalog")
def save_catalog_item(payload: CatalogItemEditPayload):
    global CATALOG
    label_key = payload.label or payload.name.lower().replace(" ", "_")
    
    # Check if SKU already exists
    existing_key = None
    for key, val in CATALOG.items():
        if val.get("sku") == payload.sku:
            existing_key = key
            break
            
    if existing_key:
        CATALOG[existing_key]["name"] = payload.name
        CATALOG[existing_key]["price"] = payload.price
        CATALOG[existing_key]["stock"] = payload.stock
        if existing_key != label_key:
            CATALOG[label_key] = CATALOG.pop(existing_key)
    else:
        CATALOG[label_key] = {
            "name": payload.name,
            "price": payload.price,
            "sku": payload.sku,
            "stock": payload.stock
        }
        
    save_catalog()
    return {"success": True, "message": f"Product '{payload.name}' saved successfully."}

@app.delete("/api/catalog/{sku}")
def delete_catalog_item(sku: str):
    global CATALOG, faiss_index, dino_metadata
    target_key = None
    for key, val in CATALOG.items():
        if val.get("sku") == sku:
            target_key = key
            break
            
    if not target_key:
        raise HTTPException(status_code=404, detail="Product not found in catalog")
        
    product_details = CATALOG.pop(target_key)
    save_catalog()
    
    # Rebuild index removing match metadata
    label_to_remove = target_key.lower()
    ntotal = faiss_index.ntotal
    keep_indices = []
    new_metadata = []
    
    for idx, meta in enumerate(dino_metadata):
        class_name = meta.get("class_name", "") if isinstance(meta, dict) else meta
        if class_name.lower() != label_to_remove:
            keep_indices.append(idx)
            new_metadata.append(meta)
            
    if len(keep_indices) < ntotal:
        vectors_to_keep = []
        for idx in keep_indices:
            vectors_to_keep.append(faiss_index.reconstruct(idx))
            
        new_index = faiss.IndexFlatIP(384)
        if vectors_to_keep:
            vectors_np = np.array(vectors_to_keep).astype('float32')
            new_index.add(vectors_np)
            
        faiss_index = new_index
        dino_metadata = new_metadata
        
        faiss.write_index(faiss_index, index_path)
        meta_data_wrap = {"metadata": dino_metadata}
        with open(metadata_path, "wb") as f:
            pickle.dump(meta_data_wrap, f)
            
    return {"success": True, "message": f"Successfully deleted '{product_details['name']}' from database."}

@app.get("/admin")
def read_admin():
    return FileResponse(os.path.join(static_dir, "admin.html"))

# 7. Serve frontend static files
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir)

app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000)
