# DINOv2 + FAISS Smart Checkout System

This folder contains a complete classification pipeline using Meta's **DINOv2** foundation vision transformer for feature extraction and **FAISS** (Facebook AI Similarity Search) for vector lookup.

Unlike YOLO, which requires training on bounding boxes for hundreds of epochs, DINO+FAISS works by extracting a dense feature representation (embedding) of the objects and storing them in a searchable database. This requires **no neural network training** and works out-of-the-box for any items you add to the folder.

---

## 📂 Folder Structure

```text
dino_faiss/
├── requirements.txt      # Python package dependencies
├── index_dataset.py      # Extract features & build the FAISS database
├── query_image.py        # Query the database with a single image
├── evaluate_model.py     # Measure classification metrics on validation split
├── realtime_checkout.py  # Live checkout dashboard (Webcam or sequence simulator)
└── README.md             # This guide
```

---

## 🚀 Step-by-Step Instructions

Follow these steps to run the pipeline:

### Step 1: Install Dependencies
Ensure you are in the workspace root directory and activate your virtual environment, then install the packages:
```bash
# Activate your venv (Windows cmd/PowerShell)
venv\Scripts\activate

# Install DINO+FAISS requirements
pip install -r dino_faiss/requirements.txt
```

### Step 2: Index your Dataset
Run the indexing script. It will crawl the training images inside `dataset-new/images/train/`, crop the products according to the YOLO coordinates in `dataset-new/labels/train/`, calculate DINOv2 embeddings, and build the FAISS index:
```bash
python dino_faiss/index_dataset.py
```
*This will create two files in the `dino_faiss/` folder: `dino_faiss.index` (the vector index) and `label_map.pkl` (the labels mapping).*

### Step 3: Test with a Single Query Image
You can check how the nearest neighbor matching works on any image. Use the query script and specify a test image path:
```bash
# Query using a full image
python dino_faiss/query_image.py --image dataset-new/images/val/bisleri_1781767592074.jpg

# Emulate a central checkout box crop (crops center 300x300 ROI)
python dino_faiss/query_image.py --image dataset-new/images/val/bisleri_1781767592074.jpg --crop
```
*It will output the top 5 nearest neighbors, their cosine similarity scores, and the final predicted class.*

### Step 4: Evaluate Model Performance
To get precision, recall, and F1-score for the DINO+FAISS model on the validation set, run the evaluation script. This will crop validation images using ground-truth boxes and search the index:
```bash
python dino_faiss/evaluate_model.py
```
*This output can be directly compared against the metrics report printed by YOLO's `evaluate_model.py`.*

### Step 5: Start the Smart Checkout Terminal
Launch the real-time checkout application. It matches items placed inside the green screen box:
```bash
python dino_faiss/realtime_checkout.py
```
- **If a webcam is connected**: It will stream the feed. Place products in the center green box to automatically scan them.
- **If no webcam is connected**: It will automatically launch **Mock Camera Mode** and load images from `dataset-new` sequentially. You can press the **[Spacebar]** to cycle through the items and watch DINO match them in real-time.
- **Keys**: 
  - `c` to commit cart checkout transaction to the PostgreSQL database.
  - `r` to clear/reset the cart.
  - `q` to quit the terminal.

---

## 📊 DINO + FAISS vs. YOLOv8

| Feature | YOLOv8 | DINOv2 + FAISS |
|---|---|---|
| **Core Function** | Object Detection + Classification | Semantic Representation + Similarity Search |
| **Training Time** | Hours (requires GPU for speed) | **Instant (seconds to build index)** |
| **Adding New Items** | Requires re-labeling & training model | **Just add 3–5 pictures of the new item and re-run indexer** |
| **Visual Accuracy** | High context-based accuracy | Extremely high texture/logo/shape matching |
| **Object Localization** | Learns to predict bounding box coords | Heuristic (e.g. green box area) or uses class-agnostic detector |
