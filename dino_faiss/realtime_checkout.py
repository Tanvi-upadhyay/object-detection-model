import os
import sys
import time
import pickle
import numpy as np
import cv2
import torch
import torchvision.transforms as T
from PIL import Image
import faiss
from pymongo import MongoClient
from ultralytics import YOLO

# 1. Parse .env file for database settings
db_url = "mongodb://localhost:27017/"
if os.path.exists(".env"):
    with open(".env", "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                key, val = line.split("=", 1)
                if key.strip() == "DATABASE_URL":
                    db_url = val.strip()

# 2. Database operations manager (Identical to YOLO implementation)
class DBManager:
    def __init__(self, url):
        self.url = url
        self.db_name = "restaurant_ai"
        self.connected = False
        self.client = None
        self.db = None
        self.check_connection()

    def check_connection(self):
        try:
            self.client = MongoClient(self.url, serverSelectionTimeoutMS=2000)
            self.db = self.client["restaurant_ai"]
            # Force connection check
            self.client.server_info()
            self.connected = True
            return True
        except Exception as e:
            print(f"MongoDB connection failed: {e}")
            self.connected = False
            return False

    def load_catalog(self):
        if not self.connected and not self.check_connection():
            return {}
        try:
            catalog = {}
            for r in self.db.products.find():
                p = {
                    'id': r['_id'],
                    'name': r['name'],
                    'sku': r.get('sku'),
                    'category': r['category'],
                    'price': float(r['price']),
                    'stock': int(r.get('stock', 0)),
                    'yolo_class_id': r.get('yolo_class_id')
                }
                catalog[r['name'].lower().replace(" ", "_")] = p
                if r.get('sku'):
                    catalog[r['sku'].lower()] = p
            return catalog
        except Exception as e:
            print(f"Error loading catalog: {e}")
            return {}

    def run_checkout(self, cart_items, total_amount):
        if not self.connected and not self.check_connection():
            print("Checkout failed: No database connection.")
            return None
        
        try:
            txn_id = f"TXN-{int(time.time() * 1000) % 100000}"
            total_qty = sum(item['qty'] for item in cart_items.values())
            
            items_list = []
            for p_id, item in cart_items.items():
                items_list.append({
                    "product_id": p_id,
                    "quantity": item['qty'],
                    "price": item['price']
                })
                
                # Decrement stock (ensure stock is at least 0)
                product = self.db.products.find_one({"_id": p_id})
                if product:
                    new_stock = max(0, int(product.get("stock", 0)) - item['qty'])
                    self.db.products.update_one({"_id": p_id}, {"$set": {"stock": new_stock}})
                    
            # Insert Transaction
            self.db.transactions.insert_one({
                "_id": txn_id,
                "date": time.strftime('%Y-%m-%d %H:%M'),
                "items": total_qty,
                "total": total_amount,
                "method": "Card",
                "status": "Completed",
                "items_list": items_list
            })
            
            print(f"\n[MONGODB] Transaction {txn_id} committed successfully. Stock updated.")
            return txn_id
        except Exception as e:
            print(f"Error executing database checkout: {e}")
            return None

def main():
    print("=== DINO+FAISS Smart Checkout Terminal ===")
    
    # 1. Define paths and check index files
    script_dir = os.path.dirname(os.path.abspath(__file__))
    index_path = os.path.join(script_dir, "dino_faiss.index")
    metadata_path = os.path.join(script_dir, "label_map.pkl")
    dataset_dir = os.path.abspath(os.path.join(script_dir, "..", "dataset-new"))
    
    if not os.path.exists(index_path) or not os.path.exists(metadata_path):
        print("Error: FAISS index or metadata files not found.")
        print("Please build the index first by running:")
        print("  venv\\Scripts\\python dino_faiss/index_dataset.py")
        sys.exit(1)
        
    # Load index and metadata
    index = faiss.read_index(index_path)
    with open(metadata_path, "rb") as f:
        data = pickle.load(f)
    class_names = data["class_names"]
    
    # Initialize DB Manager
    db = DBManager(db_url)
    product_catalog = db.load_catalog()
    
    # 2. Load Models (YOLOv8 for detection, DINOv2 for feature extraction)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Loading YOLOv8 detector (yolov8n.pt)...")
    try:
        yolo_model = YOLO("yolov8n.pt")
    except Exception as e:
        print(f"Error loading YOLO model: {e}")
        sys.exit(1)
        
    print(f"Loading DINOv2 model on: {device}...")
    try:
        model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        model.to(device)
        model.eval()
    except Exception as e:
        print(f"Error loading DINOv2 model: {e}")
        sys.exit(1)
        
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # 3. Setup Camera Input / Mock fallback
    print("Opening webcam (Index 1)...")
    cap = cv2.VideoCapture(1)
    
    # Test grab a frame to make sure it actually works
    has_frame = False
    if cap.isOpened():
        ret, frame = cap.read()
        if ret and frame is not None:
            has_frame = True
            
    if not has_frame:
        print("[WARNING] Could not grab frame from camera index 1. Trying default index 0...")
        if cap.isOpened():
            cap.release()
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                has_frame = True
                
    mock_mode = False
    mock_images = []
    mock_image_index = 0
    
    if not has_frame:
        print("\n[WARNING] Could not open any working webcam. Entering Mock Camera Mode fallback...")
        mock_mode = True
        if cap.isOpened():
            cap.release()
        
        # Load validation images from dataset-new for mock testing
        train_img_dir = os.path.join(dataset_dir, "images", "train")
        if not os.path.exists(train_img_dir):
            train_img_dir = dataset_dir
        if os.path.exists(train_img_dir):
            for file in os.listdir(train_img_dir):
                if file.endswith((".jpg", ".png", ".jpeg")):
                    img_p = os.path.join(train_img_dir, file)
                    mock_images.append((file, img_p))
            print(f"[MOCK] Loaded {len(mock_images)} images from dataset-new for sequence simulation.")
            
        if not mock_images:
            # Synthetic image backup
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            dummy[:] = (40, 40, 40)
            cv2.rectangle(dummy, (170, 90), (470, 390), (255, 120, 0), 2)
            cv2.putText(dummy, "MOCK PRODUCT (Place in center green box)", (100, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            mock_images.append(("dummy.jpg", dummy))
    else:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
    # Local Cart State
    cart = {}  # {product_id: {'name': name, 'price': price, 'qty': qty}}
    receipt_id = None
    
    # Green Box ROI coordinates
    frame_w, frame_h = 640, 480
    box_w = 580
    box_h = 420
    x1 = (frame_w - box_w) // 2
    y1 = (frame_h - box_h) // 2
    x2 = x1 + box_w
    y2 = y1 + box_h
    
    print("\n--- DINO+FAISS Checkout Terminal Active ---")
    print("Controls:")
    print("  Place item in front of camera inside the center GREEN BOX.")
    print("  [C] on keyboard to Checkout cart to database.")
    print("  [R] on keyboard to Reset / Clear cart.")
    print("  [Space] to cycle to next mock product (if in Mock Camera Mode).")
    print("  [Q] on keyboard to Quit / Exit.")
    
    prev_time = time.time()
    last_inference_time = 0
    inference_interval = 0.3  # Perform extraction and lookup every 300ms to preserve CPU
    
    current_detections = []
    
    while True:
        if mock_mode:
            img_info = mock_images[mock_image_index]
            if isinstance(img_info[1], str):
                frame = cv2.imread(img_info[1])
                frame = cv2.resize(frame, (640, 480))
            else:
                frame = img_info[1].copy()
            ret = True
            time.sleep(0.03)  # Simulate 30fps
        else:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
                
        # Draw green bounding box ROI
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Periodic DINO+FAISS Inference
        current_time = time.time()
        if current_time - last_inference_time > inference_interval:
            last_inference_time = current_time
            
            # Crop ROI region
            roi = frame[y1:y2, x1:x2]
            
            try:
                # 1. Run YOLOv8 on ROI to propose bounding boxes
                yolo_results = yolo_model(roi, conf=0.25, verbose=False)
                proposals = []
                
                for result in yolo_results:
                    for box in result.boxes:
                        rx1, ry1, rx2, ry2 = map(int, box.xyxy[0])
                        proposals.append((rx1, ry1, rx2, ry2))
                        
                # 2. Contour-based proposal generator for custom items
                # Segment high-contrast objects on the scanner tray
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                
                # Adaptive threshold to isolate items from background
                thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                                cv2.THRESH_BINARY_INV, 11, 2)
                
                # Clean noise using morphological closing and opening
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
                thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
                thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
                
                # Find high-contrast boundaries between adjacent items using Canny edges
                edges = cv2.Canny(blurred, 30, 100)
                # Dilate edge boundaries slightly to create a strong separating gap
                edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                edges_dilated = cv2.dilate(edges, edge_kernel, iterations=1)
                
                # Subtract edge lines to cut touching objects apart along their borders
                thresh = cv2.subtract(thresh, edges_dilated)
                
                # Find contours on the separated mask
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                contour_proposals = []
                for cnt in contours:
                    cx, cy, cw, ch = cv2.boundingRect(cnt)
                    # Filter out tiny noise and full-box boundary contours
                    if 30 <= cw <= (box_w - 15) and 30 <= ch <= (box_h - 15):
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
                        
                # Fallback: if absolutely nothing is proposed, treat the entire ROI as one proposal
                if not proposals:
                    proposals.append((0, 0, box_w, box_h))
                    
                new_detections = []
                batch_tensors = []
                valid_proposals = []
                
                # 3. Gather crop images and stack them for batch processing
                for rx1, ry1, rx2, ry2 in proposals:
                    if (rx2 - rx1) < 10 or (ry2 - ry1) < 10:
                        continue
                    
                    obj_crop = roi[ry1:ry2, rx1:rx2]
                    obj_crop_rgb = cv2.cvtColor(obj_crop, cv2.COLOR_BGR2RGB)
                    obj_crop_pil = Image.fromarray(obj_crop_rgb)
                    
                    img_t = transform(obj_crop_pil)
                    batch_tensors.append(img_t)
                    valid_proposals.append((rx1, ry1, rx2, ry2))
                
                # 4. Perform single-batch inference to optimize CPU memory and throughput
                if batch_tensors:
                    batch_tensor = torch.stack(batch_tensors).to(device)
                    with torch.no_grad():
                        features = model(batch_tensor)
                    
                    # Normalize and convert embeddings
                    features = features / features.norm(dim=-1, keepdim=True)
                    query_vectors = features.cpu().numpy().astype('float32')
                    
                    for idx, query_vector in enumerate(query_vectors):
                        rx1, ry1, rx2, ry2 = valid_proposals[idx]
                        query_vector = query_vector.reshape(1, -1)
                        
                        # Retrieve the absolute nearest neighbor (k=1) to prevent voting dilution
                        # (Since Lays bags have identical shapes/logos, k=5 voting causes cross-color confusion)
                        k_search = 1
                        distances, indices = index.search(query_vector, k_search)
                        
                        best_similarity = float(distances[0][0])
                        idx_match = indices[0][0]
                        winning_class = data["metadata"][idx_match]["class_name"]
                        
                        if winning_class:
                            
                            # Match if similarity is high
                            if best_similarity >= 0.52:
                                new_detections.append({
                                    'label': winning_class,
                                    'bbox': [rx1, ry1, rx2, ry2],
                                    'sim': best_similarity
                                })
                                
                                label = winning_class.lower()
                                db_item = product_catalog.get(label) or product_catalog.get(label.replace('_', ' '))
                                if not db_item:
                                    for cat_key, item in product_catalog.items():
                                        if label in cat_key or label.replace('_', ' ') in cat_key:
                                            db_item = item
                                            break
                                            
                                p_id = db_item['id'] if db_item else f"temp_{label}"
                                p_name = db_item['name'] if db_item else label.replace('_', ' ').title()
                                p_price = db_item['price'] if db_item else 1.99
                                
                                if p_id not in cart:
                                    cart[p_id] = {'name': p_name, 'price': p_price, 'qty': 1}
                                    print(f"[CART] Hybrid DINO matched: {p_name} (Similarity: {best_similarity:.2f}) - Added to cart")
                                    receipt_id = None
                                    
                current_detections = new_detections
            except Exception as e:
                pass
                
        # Draw target labels on webcam frame
        if current_detections:
            for det in current_detections:
                rx1, ry1, rx2, ry2 = det['bbox']
                label = det['label']
                sim = det['sim']
                # Convert local box ROI coords to global frame coordinates
                gx1 = x1 + rx1
                gy1 = y1 + ry1
                gx2 = x1 + rx2
                gy2 = y1 + ry2
                
                cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)
                lbl_text = f"{label.replace('_', ' ').title()} ({sim:.2f})"
                cv2.putText(frame, lbl_text, (gx1, gy1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        else:
            cv2.putText(frame, "Scan Box: Place product inside", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
        # Draw status bar
        tray_counts = {}
        for det in current_detections:
            label_title = det['label'].replace('_', ' ').title()
            tray_counts[label_title] = tray_counts.get(label_title, 0) + 1
            
        tray_summary_text = "SCANNER STATE: "
        if tray_counts:
            tray_summary_text += ", ".join([f"{name} x{count}" for name, count in tray_counts.items()])
            tray_summary_text += f" (Total: {len(current_detections)} items)"
        else:
            tray_summary_text += "No match detected"
            
        cv2.rectangle(frame, (0, frame_h - 35), (frame_w, frame_h), (30, 30, 30), -1)
        cv2.putText(frame, tray_summary_text, (15, frame_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 100), 1, cv2.LINE_AA)
        
        # 4. Build Sidebar Panel
        sidebar = np.zeros((480, 320, 3), dtype=np.uint8)
        sidebar[:] = (32, 32, 32)
        
        cv2.putText(sidebar, "SWIFTCART DINO+FAISS TERMINAL", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 2)
        cv2.line(sidebar, (15, 42), (305, 42), (80, 80, 80), 1)
        
        cv2.putText(sidebar, "SHOPPING CART:", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        
        subtotal = 0.0
        y_offset = 80
        for p_id, item in cart.items():
            item_total = item['price'] * item['qty']
            subtotal += item_total
            item_str = f"{item['qty']}x {item['name'][:18]}"
            price_str = f"${item_total:.2f}"
            
            cv2.putText(sidebar, item_str, (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.putText(sidebar, price_str, (240, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            y_offset += 25
            if y_offset > 240:
                break
                
        if not cart:
            cv2.putText(sidebar, "Cart is empty", (15, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)
            
        tax = subtotal * 0.08
        total = subtotal + tax
        
        cv2.line(sidebar, (15, 260), (305, 260), (80, 80, 80), 1)
        cv2.putText(sidebar, "Subtotal:", (15, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
        cv2.putText(sidebar, f"${subtotal:.2f}", (240, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(sidebar, "Tax (8%):", (15, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
        cv2.putText(sidebar, f"${tax:.2f}", (240, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        
        cv2.putText(sidebar, "TOTAL:", (15, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(sidebar, f"${total:.2f}", (230, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 2)
        
        cv2.line(sidebar, (15, 350), (305, 350), (80, 80, 80), 1)
        if receipt_id:
            cv2.putText(sidebar, "CHECKOUT SUCCESS!", (15, 375), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 100), 1)
            cv2.putText(sidebar, f"Saved ID: {receipt_id}", (15, 395), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        else:
            db_status_color = (100, 255, 100) if db.connected else (100, 100, 255)
            db_status_text = f"DB Status: Connected ({db.db_name})" if db.connected else "DB Status: Offline"
            cv2.putText(sidebar, db_status_text, (15, 385), cv2.FONT_HERSHEY_SIMPLEX, 0.4, db_status_color, 1)
            if mock_mode and mock_images:
                cv2.putText(sidebar, f"Mock file: {img_info[0]}", (15, 405), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
                
        # Footer
        cv2.rectangle(sidebar, (0, 420), (320, 480), (20, 20, 20), -1)
        cv2.putText(sidebar, "[C] Checkout   [R] Clear Cart   [Q] Quit", (15, 442), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        if mock_mode:
            cv2.putText(sidebar, "Press [Space] for next mock item", (15, 462), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 255, 100), 1)
            
        combined_display = np.hstack((frame, sidebar))
        
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0.0
        prev_time = curr_time
        cv2.putText(combined_display, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.imshow("SwiftCart DINO+FAISS Terminal", combined_display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break
        elif key == ord('r') or key == ord('R'):
            cart.clear()
            receipt_id = None
            print("[CART] Cart cleared.")
        elif key == ord('c') or key == ord('C'):
            if cart:
                print(f"[CART] Processing checkout in PostgreSQL database...")
                tid = db.run_checkout(cart, total)
                if tid:
                    receipt_id = tid
                    cart.clear()
                else:
                    print("[CART] Database checkout transaction failed.")
            else:
                print("[CART] Cannot checkout empty cart.")
        elif key == ord(' ') and mock_mode:
            # Cycle through mock images
            mock_image_index = (mock_image_index + 1) % len(mock_images)
            current_prediction = "None"
            print(f"[MOCK] Changed view to: {mock_images[mock_image_index][0]}")
            
        if cv2.getWindowProperty("SwiftCart DINO+FAISS Terminal", cv2.WND_PROP_VISIBLE) < 1:
            break
            
    if not mock_mode:
        cap.release()
    cv2.destroyAllWindows()
    print("DINO+FAISS Checkout Terminal closed.")

if __name__ == "__main__":
    main()
