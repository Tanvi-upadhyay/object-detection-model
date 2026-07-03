import os
import sys
import argparse
import pickle
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
import faiss

def main():
    parser = argparse.ArgumentParser(description="Query DINO+FAISS Index with a single image")
    parser.add_argument("--image", type=str, required=True, help="Path to query image file")
    parser.add_argument("--k", type=int, default=5, help="Number of nearest neighbors to retrieve")
    parser.add_argument("--crop", action="store_true", help="Crop 300x300 center ROI before querying")
    args = parser.parse_args()
    
    # 1. Define paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    index_path = os.path.join(script_dir, "dino_faiss.index")
    metadata_path = os.path.join(script_dir, "label_map.pkl")
    
    if not os.path.exists(index_path) or not os.path.exists(metadata_path):
        print("Error: FAISS index or metadata files not found.")
        print("Please build the index first by running:")
        print("  venv\\Scripts\\python dino_faiss/index_dataset.py")
        sys.exit(1)
        
    if not os.path.exists(args.image):
        print(f"Error: Query image not found at: {args.image}")
        sys.exit(1)
        
    # 2. Load FAISS index and metadata map
    print("Loading FAISS index and metadata...")
    index = faiss.read_index(index_path)
    with open(metadata_path, "rb") as f:
        data = pickle.load(f)
    class_names = data["class_names"]
    metadata = data["metadata"]
    
    print(f"Index size: {index.ntotal} items. Registered classes: {list(class_names.values())}")
    
    # 3. Load DINOv2 model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} for inference.")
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
    
    # 4. Prepare and crop image
    try:
        img = Image.open(args.image).convert('RGB')
        w, h = img.size
    except Exception as e:
        print(f"Error loading image: {e}")
        sys.exit(1)
        
    if args.crop:
        print("Cropping 300x300 center ROI (Checkout emulation)...")
        # Crop 300x300 in center of image
        box_size = 300
        x1 = max(0, (w - box_size) // 2)
        y1 = max(0, (h - box_size) // 2)
        x2 = min(w, x1 + box_size)
        y2 = min(h, y1 + box_size)
        img = img.crop((x1, y1, x2, y2))
        
    # 5. Extract DINOv2 features
    try:
        img_t = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            feature = model(img_t)
            
        # Normalize vector for cosine similarity (Inner Product)
        feature = feature / feature.norm(dim=-1, keepdim=True)
        query_vector = feature[0].cpu().numpy().reshape(1, -1).astype('float32')
    except Exception as e:
        print(f"Error extracting features: {e}")
        sys.exit(1)
        
    # 6. Search FAISS index
    k_search = min(args.k, index.ntotal)
    distances, indices = index.search(query_vector, k_search)
    
    # 7. Print Results
    print("\n" + "=" * 60)
    print("                    FAISS SEARCH RESULTS")
    print("=" * 60)
    print(f"Query Image: {args.image}")
    if args.crop:
        print("Mode: Cropped Center ROI (300x300)")
    else:
        print("Mode: Full Image")
    print("-" * 60)
    
    votes = {}
    total_score = 0
    
    for i in range(k_search):
        idx_match = indices[0][i]
        similarity = distances[0][i]  # Cosine Similarity score
        
        match_info = metadata[idx_match]
        m_class = match_info["class_name"]
        m_img_name = match_info["image_name"]
        
        print(f"Match #{i+1}: Class='{m_class:<15}' | Similarity={similarity:.4f} | Source Image='{m_img_name}'")
        
        # Accumulate similarity votes
        votes[m_class] = votes.get(m_class, 0.0) + float(similarity)
        total_score += float(similarity)
        
    # Determine the winning class based on vote weight
    print("-" * 60)
    if votes:
        winning_class = max(votes, key=votes.get)
        confidence = (votes[winning_class] / total_score) * 100 if total_score > 0 else 0
        
        print(f"Predicted Class : {winning_class.upper()}")
        print(f"Confidence score : {confidence:.2f}% (Weighted votes: {votes[winning_class]:.3f} / {total_score:.3f})")
    else:
        print("Prediction failed: No matches found.")
    print("=" * 60)

if __name__ == "__main__":
    main()
