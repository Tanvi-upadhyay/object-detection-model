import cv2
import numpy as np
try:
    from ultralytics import YOLO
except ImportError:
    print("Warning: 'ultralytics' library not installed. Please run: pip install ultralytics")
    YOLO = None

# ==========================================
# 3D CAMERA INTRINSICS (Example Settings)
# ==========================================
# These values depend on your specific 3D camera model (Intel RealSense, ZED, Azure Kinect).
# You can query these directly from your camera's SDK (e.g., sensor.get_intrinsics()).
FOCAL_X = 615.0  # Focal length in x
FOCAL_Y = 615.0  # Focal length in y
PRINCIPAL_X = 320.0  # Optical center x (principal point)
PRINCIPAL_Y = 240.0  # Optical center y (principal point)

def deproject_pixel_to_3d(u, v, depth, fx=FOCAL_X, fy=FOCAL_Y, cx=PRINCIPAL_X, cy=PRINCIPAL_Y):
    """
    Converts 2D pixel coordinates (u, v) and depth value to 3D camera coordinates (X, Y, Z).
    
    Args:
        u (int/float): Horizontal pixel index
        v (int/float): Vertical pixel index
        depth (float): Aligned depth value at (u, v) in meters or millimeters
        fx, fy (float): Camera focal lengths
        cx, cy (float): Optical center principal points
        
    Returns:
        tuple (float, float, float): 3D coordinates (X, Y, Z) in the camera frame
    """
    if depth <= 0:
        return (0.0, 0.0, 0.0)
        
    x = (u - cx) * depth / fx
    y = (v - cy) * depth / fy
    z = depth
    return (x, y, z)

def process_frame(color_frame, depth_frame, model):
    """
    Runs YOLO detection on the color frame, aligns depth, and projects coordinates to 3D.
    """
    # Run 2D Object Detection
    results = model(color_frame, verbose=False)
    
    # Process detections
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Get bounding box coordinates [x1, y1, x2, y2]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            class_name = model.names[cls_id]
            
            # Target categories: we are interested in "person" and various product classes
            # (Adjust class filtering depending on your dataset)
            if class_name not in ["person", "bottle", "cup", "book", "handbag", "cell phone"]:
                continue
                
            # Get center of the bounding box
            cx_box = (x1 + x2) // 2
            cy_box = (y1 + y2) // 2
            
            # --- DEPTH EXTRACTION ---
            # Extract depth at the center of the bounding box.
            # To get more robust depth, take the median of a small ROI (e.g., 5x5 pixels)
            # to avoid noise or edge outliers.
            h, w = depth_frame.shape[:2]
            roi_size = 5
            ymin, ymax = max(0, cy_box - roi_size), min(h, cy_box + roi_size)
            xmin, xmax = max(0, cx_box - roi_size), min(w, cx_box + roi_size)
            
            depth_roi = depth_frame[ymin:ymax, xmin:xmax]
            # Filter out zero depth readings (invalid sensor values)
            valid_depths = depth_roi[depth_roi > 0]
            
            if len(valid_depths) > 0:
                # Calculate median depth. Note: if depth is in mm, divide by 1000 to get meters.
                median_depth = np.median(valid_depths)
                # Let's assume camera output is in millimeters (common for RealSense)
                depth_meters = median_depth / 1000.0 if median_depth > 100 else median_depth
            else:
                depth_meters = 0.0
                
            # --- 3D DEPROJECTION ---
            x_3d, y_3d, z_3d = deproject_pixel_to_3d(cx_box, cy_box, depth_meters)
            
            # --- DRAW RESULTS ---
            # Draw bounding box
            color = (0, 255, 0) if class_name == "person" else (255, 100, 0)
            cv2.rectangle(color_frame, (x1, y1), (x2, y2), color, 2)
            
            # Label string with 3D coordinates
            label = f"{class_name} ({conf:.2f})"
            coords_label = f"X:{x_3d:.2f}m Y:{y_3d:.2f}m Z:{z_3d:.2f}m"
            
            cv2.putText(color_frame, label, (x1, y1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(color_frame, coords_label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
    return color_frame

def main():
    if YOLO is None:
        return
        
    print("Loading YOLOv8 Nano model...")
    model = YOLO("yolov8n.pt")  # Lightweight model for real-time edge performance
    
    # NOTE: Swap the code block below with your camera's SDK initialization
    # Example for standard OpenCV webcams (simulation only, since webcams lack true Depth):
    print("Starting video capture stream...")
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break
            
        # For mock depth frame (since normal webcams have no depth):
        # In your real camera script, you would get this directly from the aligned depth stream.
        h, w = frame.shape[:2]
        mock_depth_frame = np.ones((h, w), dtype=np.uint16) * 1500  # Mock 1.5 meters everywhere
        
        # Process the frame
        processed_frame = process_frame(frame, mock_depth_frame, model)
        
        # Display output
        cv2.imshow("Smart 3D Object Detection (Press 'q' to exit)", processed_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
