import os
import sys
import pickle
import yaml
import numpy as np
import cv2
import torch
import torchvision.transforms as T
from PIL import Image
import faiss

def main():
    print("=== DINOv2 + FAISS Dataset Indexer ===")
    
    # 1. Define and check paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.abspath(os.path.join(script_dir, "..", "dataset-new"))
    yaml_path = os.path.join(dataset_dir, "dataset.yaml")
    
    if not os.path.exists(dataset_dir):
        print(f"Error: Dataset directory not found at: {dataset_dir}")
        print("Please ensure your 'dataset-new' folder exists in the workspace.")
        sys.exit(1)
        
    flat_mode = False
    if not os.path.exists(yaml_path):
        print(f"Warning: Dataset config not found at: {yaml_path}. Switching to flat mode (indexing files directly from folder).")
        flat_mode = True
        
    if flat_mode:
        # Flat mode: images are directly in dataset-new folder
        image_files = [f for f in os.listdir(dataset_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if not image_files:
            print(f"Error: No images found directly in {dataset_dir}")
            sys.exit(1)
        
        # Generate class names from files directly inside dataset_dir
        class_names = {}
        for idx, img_name in enumerate(image_files):
            base_name = os.path.splitext(img_name)[0]
            class_names[idx] = base_name
        print(f"Loaded {len(class_names)} classes from flat folder: {class_names}")
        
        train_images_dir = dataset_dir
        train_labels_dir = None
    else:
        # Load class names from dataset.yaml
        with open(yaml_path, "r") as f:
            config = yaml.safe_load(f)
        
        class_names = config.get("names", {})
        # Ensure keys are integers
        class_names = {int(k): v for k, v in class_names.items()}
        print(f"Loaded {len(class_names)} classes: {class_names}")
        
        train_images_dir = os.path.join(dataset_dir, "images", "train")
        train_labels_dir = os.path.join(dataset_dir, "labels", "train")
        
        if not os.path.exists(train_images_dir):
            print(f"Error: Train images folder not found at: {train_images_dir}")
            sys.exit(1)
        
    # 2. Set up hardware device and load DINOv2 model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("Loading DINOv2 model (dinov2_vits14) from PyTorch Hub...")
    try:
        # dinov2_vits14 is lightweight, fast, and outputs 384-dimensional features
        model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        model.to(device)
        model.eval()
        print("DINOv2 model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
        
    # Define DINOv2 image transformation
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # 3. Process training images and extract embeddings
    embeddings = []
    metadata = []  # List of dicts mapping each index to class_id, class_name, and image_path
    
    image_files = [f for f in os.listdir(train_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"\nProcessing {len(image_files)} training images...")
    
    indexed_count = 0
    for idx, img_name in enumerate(image_files):
        img_path = os.path.join(train_images_dir, img_name)
        base_name = os.path.splitext(img_name)[0]
        
        # Load image
        try:
            img = Image.open(img_path).convert('RGB')
            w, h = img.size
        except Exception as e:
            print(f"  [Warning] Could not load image {img_name}: {e}. Skipping.")
            continue
            
        # Parse bounding box labels
        boxes = []
        if not flat_mode and train_labels_dir:
            label_path = os.path.join(train_labels_dir, base_name + ".txt")
            if os.path.exists(label_path):
                with open(label_path, "r") as lf:
                    for line in lf:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            cx, cy, bw, bh = map(float, parts[1:5])
                            boxes.append((class_id, cx, cy, bw, bh))
                            
        if not boxes:
            # Fallback (or Flat mode): use the entire image as the product
            if flat_mode:
                # In flat mode, the class_id is the index of the image file in class_names
                class_id = idx
                boxes.append((class_id, 0.5, 0.5, 1.0, 1.0))
            else:
                guessed_class_id = -1
                for cid, name in class_names.items():
                    if img_name.lower().startswith(name.lower()):
                        guessed_class_id = cid
                        break
                if guessed_class_id != -1:
                    boxes.append((guessed_class_id, 0.5, 0.5, 1.0, 1.0))
                    print(f"  [Info] No label file for {img_name}, guessed class '{class_names[guessed_class_id]}' from prefix.")
                else:
                    print(f"  [Warning] No label file and couldn't determine class from filename prefix for {img_name}. Skipping.")
                    continue
                
        # Extract features for each cropped box
        for box_idx, (class_id, cx, cy, bw, bh) in enumerate(boxes):
            # Convert normalized YOLO box coordinates to absolute pixel values
            x_center = cx * w
            y_center = cy * h
            box_width = bw * w
            box_height = bh * h
            
            x1 = int(max(0, x_center - box_width / 2))
            y1 = int(max(0, y_center - box_height / 2))
            x2 = int(min(w, x_center + box_width / 2))
            y2 = int(min(h, y_center + box_height / 2))
            
            # Skip invalid crop sizes
            if (x2 - x1) < 10 or (y2 - y1) < 10:
                continue
                
            cropped_img = img.crop((x1, y1, x2, y2))
            
            # Extract features for multiple rotations to achieve rotation invariance
            # (0, 45, 90, 135, 180, 225, 270, 315 degrees)
            angles = [0, 45, 90, 135, 180, 225, 270, 315]
            for angle in angles:
                try:
                    if angle == 0:
                        rotated_img = cropped_img
                    else:
                        # Rotate and expand the canvas, filling empty corners with black
                        rotated_img = cropped_img.rotate(angle, expand=True, fillcolor=(0, 0, 0))
                        
                    img_tensor = transform(rotated_img).unsqueeze(0).to(device)
                    with torch.no_grad():
                        feature = model(img_tensor)
                    
                    # Normalize features to unit length for Cosine Similarity (Inner Product)
                    feature = feature / feature.norm(dim=-1, keepdim=True)
                    feature_np = feature[0].cpu().numpy()
                    
                    embeddings.append(feature_np)
                    metadata.append({
                        "class_id": class_id,
                        "class_name": class_names.get(class_id, f"class_{class_id}"),
                        "image_name": f"{img_name}_rot{angle}",
                        "box": (x1, y1, x2, y2),
                        "angle": angle
                    })
                    indexed_count += 1
                except Exception as e:
                    print(f"  [Error] Failed to process crop {box_idx} (angle {angle}) of {img_name}: {e}")
                
        if (idx + 1) % 20 == 0 or (idx + 1) == len(image_files):
            print(f"  Processed {idx + 1}/{len(image_files)} images (Extracted {indexed_count} object embeddings)...")
            
    if not embeddings:
        print("Error: No feature embeddings were extracted. Cannot create index.")
        sys.exit(1)
        
    embeddings_arr = np.array(embeddings).astype('float32')
    print(f"\nEmbedding Matrix Shape: {embeddings_arr.shape}")
    
    # 4. Build FAISS Index
    # We use IndexFlatIP (Inner Product) with normalized vectors for Cosine Similarity
    dimension = embeddings_arr.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings_arr)
    print(f"FAISS index built successfully with {index.ntotal} vectors.")
    
    # Create dino_faiss output dir if not exists
    output_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)
    
    # Save the index and label metadata
    index_path = os.path.join(output_dir, "dino_faiss.index")
    metadata_path = os.path.join(output_dir, "label_map.pkl")
    
    faiss.write_index(index, index_path)
    with open(metadata_path, "wb") as f:
        pickle.dump({
            "class_names": class_names,
            "metadata": metadata
        }, f)
        
    print("\nSuccessfully saved index and metadata:")
    print(f"  Index: {index_path}")
    print(f"  Metadata: {metadata_path}")
    print(f"=== Indexing Completed! ===")

if __name__ == "__main__":
    main()
