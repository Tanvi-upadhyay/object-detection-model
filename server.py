import os
import cv2
import base64
import numpy as np
import time
from pymongo import MongoClient
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional

# Load .env manually to avoid dependency on python-dotenv, prioritizing existing environment variables
db_url = os.environ.get("DATABASE_URL")
port_env = os.environ.get("PORT")
port = int(port_env) if port_env else None

if not db_url or port is None:
    if os.path.exists(".env"):
        with open(".env", "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    key, val = line.split("=", 1)
                    if key.strip() == "DATABASE_URL" and not db_url:
                        db_url = val.strip()
                    elif key.strip() == "PORT" and port is None:
                        port = int(val.strip())

# Final fallbacks if not defined anywhere
if not db_url:
    db_url = "mongodb://localhost:27017/"
if port is None:
    port = 8000

app = FastAPI(title="SwiftCart Backend API")

# Setup CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize YOLOv8 and MediaPipe
try:
    import mediapipe as mp
    from ultralytics import YOLO
    from interaction_tracker import InteractionTracker
except ImportError as e:
    print(f"Error: Missing required packages: {e}")
    exit(1)

custom_weights_path = "swiftcart_runs/train_product_detector/weights/best.pt"
if os.path.exists(custom_weights_path):
    print(f"Loading custom weights: {custom_weights_path}")
    yolo_model = YOLO(custom_weights_path)
else:
    print("No custom weights found. Loading default pre-trained YOLOv8 Nano model...")
    yolo_model = YOLO("yolov8n.pt")# Optional DINO+FAISS classifier setup
dino_enabled = False
dino_index = None
dino_metadata = None
dino_model = None
dino_transform = None

dino_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dino_faiss")
index_path = os.path.join(dino_dir, "dino_faiss.index")
metadata_path = os.path.join(dino_dir, "label_map.pkl")

clf_method = os.environ.get("CLF_METHOD", "yolo").lower()

if clf_method == "dino_faiss" or (os.path.exists(index_path) and os.path.exists(metadata_path)):
    try:
        import faiss
        import pickle
        import torch
        import torchvision.transforms as T
        from PIL import Image
        
        if os.path.exists(index_path) and os.path.exists(metadata_path):
            print("Loading FAISS index and label map for DINO+FAISS...")
            dino_index = faiss.read_index(index_path)
            with open(metadata_path, "rb") as f:
                dino_data = pickle.load(f)
            dino_metadata = dino_data["metadata"]
            
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"Loading DINOv2 model on: {device}...")
            dino_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
            dino_model.to(device)
            dino_model.eval()
            
            dino_transform = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            dino_enabled = True
            print("DINO+FAISS classification engine successfully loaded and enabled!")
        else:
            print("WARNING: DINO+FAISS index files not found at root. Run index_dataset.py first. Falling back to YOLO classification.")
    except Exception as e:
        print(f"WARNING: Failed to load DINO+FAISS engine: {e}. Falling back to YOLO classification.")

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
tracker = InteractionTracker(proximity_threshold_px=110, max_disappeared_frames=8)

# Database Setup
client = MongoClient(db_url)
db = client["restaurant_ai"]

# Database Initialization (Self-Healing)
def initialize_database():
    print("Checking MongoDB collections...")
    try:
        if db.products.count_documents({}) == 0:
            print("Products collection is empty. Seeding initial catalog...")
            initial_products = [
                {"_id": "p1", "sku": "BTL-001", "name": "Bisleri Water Bottle 1L", "category": "Beverages", "price": 20.00, "stock": 150, "yolo_class_id": 0},
                {"_id": "p2", "sku": "MLK-001", "name": "Amul Taaza Milk 1L", "category": "Dairy", "price": 68.00, "stock": 80, "yolo_class_id": 1},
                {"_id": "p3", "sku": "SNK-001", "name": "Lay's Classic Chips 52g", "category": "Snacks", "price": 20.00, "stock": 120, "yolo_class_id": 2},
                {"_id": "p4", "sku": "BSC-001", "name": "Parle-G Biscuits 800g", "category": "Biscuits", "price": 60.00, "stock": 90, "yolo_class_id": 3},
                {"_id": "p5", "sku": "NDL-001", "name": "Maggi Noodles 70g", "category": "Instant Food", "price": 14.00, "stock": 200, "yolo_class_id": 4},
                {"_id": "p6", "sku": "DRK-001", "name": "Coca Cola 750ml", "category": "Beverages", "price": 40.00, "stock": 110, "yolo_class_id": 5},
                {"_id": "p7", "sku": "JCE-001", "name": "Real Mixed Fruit Juice 1L", "category": "Beverages", "price": 125.00, "stock": 60, "yolo_class_id": 6},
                {"_id": "p8", "sku": "CLN-001", "name": "Surf Excel Detergent 1kg", "category": "Household", "price": 245.00, "stock": 45, "yolo_class_id": 7},
                {"_id": "p9", "sku": "PRS-001", "name": "Dove Shampoo 340ml", "category": "Personal Care", "price": 320.00, "stock": 35, "yolo_class_id": 8},
                {"_id": "p10", "sku": "CHC-001", "name": "Cadbury Dairy Milk 100g", "category": "Chocolate", "price": 95.00, "stock": 75, "yolo_class_id": 9}
            ]
            db.products.insert_many(initial_products)
            print("MongoDB database initialized and catalog seeded successfully.")
        else:
            print("MongoDB collections verified.")
    except Exception as e:
        print(f"Error during database initialization: {e}")

initialize_database()

# Pydantic Schemas
class FramePayload(BaseModel):
    image: str  # Base64 encoded image string

class CartItemPayload(BaseModel):
    id: str
    qty: int
    price: float

class CheckoutPayload(BaseModel):
    items: List[CartItemPayload]
    method: str  # 'Card', 'Cash', 'Mobile'
    total: float

# API Endpoints

@app.post("/api/detect")
async def detect_frame(payload: FramePayload):
    try:
        # Decode base64 image
        header, encoded = payload.image.split(",", 1) if "," in payload.image else ("", payload.image)
        img_data = base64.b64decode(encoded)
        nparr = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid frame format")
            
        frame_h, frame_w = frame.shape[:2]
        
        # 1. MediaPipe Hand landmarks
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_results = hands.process(rgb_frame)
        
        hand_landmarks_pixels = []
        if mp_results.multi_hand_landmarks:
            for hand_landmarks in mp_results.multi_hand_landmarks:
                landmarks = []
                for lm in hand_landmarks.landmark:
                    px_x = int(lm.x * frame_w)
                    px_y = int(lm.y * frame_h)
                    landmarks.append((px_x, px_y))
                hand_landmarks_pixels.append(landmarks)

        # 2. YOLOv8 Detections
        yolo_results = yolo_model(frame, conf=0.30, verbose=False)
        detected_objects = []
        
        for result in yolo_results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = yolo_model.names[cls_id]
                
                if dino_enabled:
                    try:
                        # Extract the detected region crop
                        if (x2 - x1) >= 10 and (y2 - y1) >= 10:
                            obj_crop = frame[y1:y2, x1:x2]
                            obj_crop_rgb = cv2.cvtColor(obj_crop, cv2.COLOR_BGR2RGB)
                            obj_crop_pil = Image.fromarray(obj_crop_rgb)
                            
                            # Preprocess crop
                            img_t = dino_transform(obj_crop_pil).unsqueeze(0)
                            dino_device = next(dino_model.parameters()).device
                            img_t = img_t.to(dino_device)
                            
                            with torch.no_grad():
                                feature = dino_model(img_t)
                            feature = feature / feature.norm(dim=-1, keepdim=True)
                            query_vector = feature[0].cpu().numpy().reshape(1, -1).astype('float32')
                            
                            # Search nearest neighbor
                            k_search = min(1, dino_index.ntotal)
                            distances, indices = dino_index.search(query_vector, k_search)
                            
                            if indices.size > 0 and indices[0][0] != -1:
                                best_match_idx = indices[0][0]
                                matched_class_name = dino_metadata[best_match_idx]["class_name"]
                                class_name = matched_class_name
                                # Override confidence with similarity score (scale from 0.0 to 1.0)
                                similarity = float(1.0 - (distances[0][0] / 2.0))
                                conf = max(0.0, min(1.0, similarity))
                    except Exception as ex:
                        print(f"Error in DINO+FAISS crop classification: {ex}")
                
                # If using generic pre-trained weights, filter categories (only when NOT using DINO)
                if not dino_enabled:
                    is_custom = os.path.exists("swiftcart_runs/train_product_detector/weights/best.pt")
                    if not is_custom:
                        target_classes = ["bottle", "cup", "book", "handbag", "cell phone", "apple", "orange", "banana", "bowl"]
                        if class_name not in target_classes:
                            continue
                            
                detected_objects.append({
                    'label': class_name,
                    'bbox': [x1, y1, x2, y2],
                    'conf': conf
                })
                
        # 3. Update interaction tracker
        tracker.update(detected_objects, hand_landmarks_pixels, frame_w, frame_h)
        
        # 4. Map detected labels to database products to get emojis/skus/etc
        enriched_detections = []
        for obj in detected_objects:
            label = obj['label']
            # Find closest match in MongoDB by name, SKU, or containing name string (case-insensitive)
            search_str = label.replace('_', ' ').lower()
            db_product = db.products.find_one({
                "$or": [
                    {"name": {"$regex": f"^{search_str}$", "$options": "i"}},
                    {"sku": {"$regex": f"^{label}$", "$options": "i"}},
                    {"name": {"$regex": search_str, "$options": "i"}}
                ]
            })
            
            if db_product:
                enriched_detections.append({
                    'id': db_product['_id'],
                    'sku': db_product.get('sku', ''),
                    'name': db_product['name'],
                    'category': db_product['category'],
                    'price': float(db_product['price']),
                    'conf': obj['conf'],
                    'bbox': obj['bbox']
                })
            else:
                # Fallback mapping if not in database
                enriched_detections.append({
                    'id': 'temp_' + label,
                    'sku': label.upper()[:7],
                    'name': label.replace('_', ' ').title(),
                    'category': 'General',
                    'price': 1.99,
                    'conf': obj['conf'],
                    'bbox': obj['bbox']
                })

        # 5. Generate Annotated Frame
        annotated_frame = frame.copy()
        
        # Draw YOLOv8 boxes for detected products
        for obj in detected_objects:
            x1, y1, x2, y2 = obj['bbox']
            conf = obj['conf']
            label = obj['label']
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 120, 0), 2)
            cv2.putText(
                annotated_frame, 
                f"{label.replace('_', ' ').title()} ({conf:.2f})", 
                (x1, y1 - 8), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, 
                (255, 255, 255), 
                1,
                cv2.LINE_AA
            )

        # Draw MediaPipe Hand landmarks
        if mp_results.multi_hand_landmarks:
            for hand_landmarks_proto in mp_results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    annotated_frame, 
                    hand_landmarks_proto, 
                    mp_hands.HAND_CONNECTIONS
                )
                
        # Draw tray status overlay bar at the bottom of the frame
        tray_counts = {}
        for obj in detected_objects:
            label_title = obj['label'].replace('_', ' ').title()
            tray_counts[label_title] = tray_counts.get(label_title, 0) + 1
            
        tray_summary_text = "TRAY: "
        if tray_counts:
            tray_summary_text += ", ".join([f"{name} x{count}" for name, count in tray_counts.items()])
            tray_summary_text += f" (Total: {len(detected_objects)} items)"
        else:
            tray_summary_text += "Empty"
            
        cv2.rectangle(annotated_frame, (0, frame_h - 35), (frame_w, frame_h), (30, 30, 30), -1)
        cv2.putText(
            annotated_frame,
            tray_summary_text,
            (15, frame_h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (100, 255, 100),
            1,
            cv2.LINE_AA
        )
                
        # Encode annotated frame to Base64
        _, buffer = cv2.imencode('.jpg', annotated_frame)
        encoded_img = base64.b64encode(buffer).decode('utf-8')
        annotated_image_url = f"data:image/jpeg;base64,{encoded_img}"
        
        return {
            'success': True,
            'detections': enriched_detections,
            'events': tracker.get_logs()[-5:], # Return last 5 events
            'annotated_image': annotated_image_url
        }
        
    except Exception as e:
        print(f"Error processing frame: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/products")
async def get_products():
    try:
        rows = list(db.products.find())
        for r in rows:
            r['id'] = r.pop('_id')
            r['price'] = float(r['price'])
            r['stock'] = int(r.get('stock', 0))
        # Sort products by ID
        rows.sort(key=lambda x: x['id'])
        return rows
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/checkout")
async def checkout(payload: CheckoutPayload):
    try:
        # 1. Insert Transaction record
        txn_id = f"TXN-{int(time.time() * 1000) % 100000}"
        total_items = sum(x.qty for x in payload.items)
        
        items_list = []
        # 2. Insert Transaction line items & Update inventory counts
        for item in payload.items:
            items_list.append({
                "product_id": item.id,
                "quantity": item.qty,
                "price": item.price
            })
            
            # Decrement stock in database (equivalent to GREATEST(0, stock - qty))
            product = db.products.find_one({"_id": item.id})
            if product:
                new_stock = max(0, int(product.get("stock", 0)) - item.qty)
                db.products.update_one({"_id": item.id}, {"$set": {"stock": new_stock}})
            
        date_str = time.strftime('%Y-%m-%d %H:%M')
        db.transactions.insert_one({
            "_id": txn_id,
            "date": date_str,
            "items": total_items,
            "total": payload.total,
            "method": payload.method,
            "status": "Completed",
            "items_list": items_list
        })
        
        return {"success": True, "transaction_id": txn_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/transactions")
async def get_transactions():
    try:
        # Retrieve all transaction logs sorted by date descending
        rows = list(db.transactions.find().sort("date", -1))
        for r in rows:
            r['id'] = r.pop('_id')
            r['total'] = float(r['total'])
        return rows
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    print(f"Launching FastAPI Server on port {port}...")
    host = os.environ.get("HOST", "0.0.0.0")
    uvicorn.run(app, host=host, port=port)
