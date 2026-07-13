import os
import sys
import pickle
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
import faiss

def main():
    print("=== DINOv2 + FAISS Model Evaluator ===")
    
    # 1. Define paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    index_path = os.path.join(script_dir, "dino_faiss.index")
    metadata_path = os.path.join(script_dir, "label_map.pkl")
    dataset_dir = os.path.abspath(os.path.join(script_dir, "..", "dataset-new"))
    
    if not os.path.exists(index_path) or not os.path.exists(metadata_path):
        print("Error: FAISS index or metadata files not found.")
        print("Please build the index first by running:")
        print("  venv\\Scripts\\python dino_faiss/index_dataset.py")
        sys.exit(1)
        
    if not os.path.exists(dataset_dir):
        print(f"Error: Dataset directory not found at: {dataset_dir}")
        sys.exit(1)
        
    val_images_dir = os.path.join(dataset_dir, "images", "val")
    val_labels_dir = os.path.join(dataset_dir, "labels", "val")
    
    if not os.path.exists(val_images_dir) or not os.path.exists(val_labels_dir):
        print("\nEvaluation requires a validation split (dataset-new/images/val/ and dataset-new/labels/val/).")
        print("Since you are running in flat dataset mode (just the 12 raw product images), evaluation metrics cannot be calculated.")
        sys.exit(0)
        
    # 2. Load index and metadata
    print("Loading FAISS index and metadata...")
    index = faiss.read_index(index_path)
    with open(metadata_path, "rb") as f:
        data = pickle.load(f)
    class_names = data["class_names"]
    
    # 3. Load DINOv2 model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} for evaluation.")
    try:
        model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        model.to(device)
        model.eval()
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
        
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # 4. Walk through validation images and evaluate
    val_files = [f for f in os.listdir(val_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"\nEvaluating on {len(val_files)} validation images...")
    
    y_true = []
    y_pred = []
    
    evaluated_count = 0
    for idx, img_name in enumerate(val_files):
        img_path = os.path.join(val_images_dir, img_name)
        base_name = os.path.splitext(img_name)[0]
        label_path = os.path.join(val_labels_dir, base_name + ".txt")
        
        if not os.path.exists(label_path):
            continue
            
        try:
            img = Image.open(img_path).convert('RGB')
            w, h = img.size
        except Exception as e:
            print(f"  [Warning] Could not load validation image {img_name}: {e}")
            continue
            
        # Parse ground-truth boxes
        boxes = []
        with open(label_path, "r") as lf:
            for line in lf:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:5])
                    boxes.append((class_id, cx, cy, bw, bh))
                    
        for class_id, cx, cy, bw, bh in boxes:
            x_center = cx * w
            y_center = cy * h
            box_width = bw * w
            box_height = bh * h
            
            x1 = int(max(0, x_center - box_width / 2))
            y1 = int(max(0, y_center - box_height / 2))
            x2 = int(min(w, x_center + box_width / 2))
            y2 = int(min(h, y_center + box_height / 2))
            
            if (x2 - x1) < 10 or (y2 - y1) < 10:
                continue
                
            cropped_img = img.crop((x1, y1, x2, y2))
            
            try:
                img_t = transform(cropped_img).unsqueeze(0).to(device)
                with torch.no_grad():
                    feature = model(img_t)
                
                # Normalize feature
                feature = feature / feature.norm(dim=-1, keepdim=True)
                query_vector = feature[0].cpu().numpy().reshape(1, -1).astype('float32')
                
                # Query FAISS - get nearest neighbor (k=1)
                distances, indices = index.search(query_vector, 1)
                
                # Top matching sample in metadata
                matched_idx = indices[0][0]
                matched_metadata = data["metadata"][matched_idx]
                pred_class_name = matched_metadata["class_name"]
                
                # Ground truth class name
                gt_class_name = class_names.get(class_id, f"class_{class_id}")
                
                y_true.append(gt_class_name)
                y_pred.append(pred_class_name)
                evaluated_count += 1
            except Exception as e:
                pass
                
        if (idx + 1) % 10 == 0 or (idx + 1) == len(val_files):
            print(f"  Processed {idx + 1}/{len(val_files)} validation images...")
            
    if not y_true:
        print("Error: No validation objects were successfully evaluated.")
        sys.exit(1)
        
    # 5. Calculate Metrics
    unique_classes = sorted(list(set(y_true + y_pred)))
    
    # Global metrics
    correct = sum(1 for gt, pred in zip(y_true, y_pred) if gt == pred)
    overall_accuracy = correct / len(y_true)
    
    print("\n" + "=" * 60)
    print("               DINO+FAISS MODEL METRICS REPORT")
    print("=" * 60)
    print(f"{'Total Evaluated Objects':<30} : {len(y_true)}")
    print(f"{'Overall Classification Accuracy':<30} : {overall_accuracy:.4f}")
    print("-" * 60)
    print(f"{'Class (Category)':<22} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 60)
    
    # Class-wise metrics
    class_metrics = {}
    for cls in unique_classes:
        tp = sum(1 for gt, pred in zip(y_true, y_pred) if gt == cls and pred == cls)
        fp = sum(1 for gt, pred in zip(y_true, y_pred) if gt != cls and pred == cls)
        fn = sum(1 for gt, pred in zip(y_true, y_pred) if gt == cls and pred != cls)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        class_metrics[cls] = {"precision": precision, "recall": recall, "f1": f1}
        print(f"{cls:<22} | {precision:<10.4f} | {recall:<10.4f} | {f1:<10.4f}")
        
    print("=" * 60)
    print("\nEvaluation completed. You can compare these metrics with the YOLO validation reports.")

if __name__ == "__main__":
    main()
