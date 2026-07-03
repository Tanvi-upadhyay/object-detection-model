import numpy as np
import time

class TrackedProduct:
    def __init__(self, product_id, label, bbox, conf):
        self.id = product_id
        self.label = label
        self.bbox = bbox  # [x1, y1, x2, y2]
        self.centroid = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
        self.conf = conf
        self.last_seen = time.time()
        self.disappeared_frames = 0
        self.hand_proximity_history = []  # Tracks minimum distance to hands over time

class InteractionTracker:
    def __init__(self, proximity_threshold_px=100, max_disappeared_frames=10):
        self.proximity_threshold_px = proximity_threshold_px
        self.max_disappeared_frames = max_disappeared_frames
        self.tracked_products = {}
        self.next_product_id = 0
        self.event_log = []

    def _get_distance(self, p1, p2):
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def _point_inside_bbox(self, pt, bbox):
        x, y = pt
        x1, y1, x2, y2 = bbox
        return x1 <= x <= x2 and y1 <= y <= y2

    def update(self, detected_objects, hand_landmarks_list, frame_width, frame_height):
        """
        Updates the state machine.
        
        detected_objects: List of dicts, e.g., [{'label': 'bottle', 'bbox': [x1, y1, x2, y2], 'conf': 0.85}]
        hand_landmarks_list: List of lists of 21 landmark tuples (x, y) in pixel coords.
        """
        current_time = time.time()
        
        # 1. Update hand landmarks to pixel coordinates and extract critical points (index tip, thumb tip, palm center)
        hands_critical_pts = []
        for landmarks in hand_landmarks_list:
            # MediaPipe landmarks are already in pixel coordinates if converted by caller, 
            # let's assume they are tuples of (px_x, px_y) in pixel space.
            index_tip = landmarks[8]
            thumb_tip = landmarks[4]
            wrist = landmarks[0]
            middle_mcp = landmarks[9]
            
            # Palm center can be approximated as middle of wrist and middle finger MCP
            palm_center = ((wrist[0] + middle_mcp[0]) / 2, (wrist[1] + middle_mcp[1]) / 2)
            
            hands_critical_pts.append({
                'points': [index_tip, thumb_tip, palm_center],
                'palm': palm_center
            })

        # 2. Match newly detected objects with tracked products (Centroid tracking)
        matched_indices = set()
        for obj in detected_objects:
            bbox = obj['bbox']
            label = obj['label']
            conf = obj['conf']
            centroid = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
            
            best_id = None
            best_dist = float('inf')
            
            # Find closest tracked product of the same category
            for prod_id, prod in self.tracked_products.items():
                if prod.label == label:
                    dist = self._get_distance(centroid, prod.centroid)
                    # Check if the centroid is within a reasonable matching radius (e.g. 120 pixels)
                    if dist < 120 and dist < best_dist:
                        best_dist = dist
                        best_id = prod_id
            
            if best_id is not None:
                # Update tracked product
                prod = self.tracked_products[best_id]
                prod.bbox = bbox
                prod.centroid = centroid
                prod.conf = conf
                prod.last_seen = current_time
                prod.disappeared_frames = 0
                
                # Check proximity to hands
                min_hand_dist = float('inf')
                for hand in hands_critical_pts:
                    for pt in hand['points']:
                        dist = self._get_distance(pt, prod.centroid)
                        if dist < min_hand_dist:
                            min_hand_dist = dist
                
                prod.hand_proximity_history.append(min_hand_dist)
                if len(prod.hand_proximity_history) > 10:
                    prod.hand_proximity_history.pop(0)
            else:
                # We have a potential new product. Check if it was placed by a hand!
                new_id = f"prod_{self.next_product_id}"
                self.next_product_id += 1
                
                new_prod = TrackedProduct(new_id, label, bbox, conf)
                
                # See if a hand was in proximity to this location in the current frame
                hand_placed = False
                for hand in hands_critical_pts:
                    # Check if hand is near the new product's bbox or centroid
                    d_centroid = self._get_distance(hand['palm'], new_prod.centroid)
                    if d_centroid < self.proximity_threshold_px or any(self._point_inside_bbox(pt, bbox) for pt in hand['points']):
                        hand_placed = True
                        break
                        
                if hand_placed:
                    self._log_event("PLACE", label, new_id)
                else:
                    self._log_event("DETECTED", label, new_id)
                    
                self.tracked_products[new_id] = new_prod

        # 3. Handle tracked products that were NOT detected in this frame
        disappeared_ids = []
        for prod_id, prod in list(self.tracked_products.items()):
            # If product was not updated in the current loop, increment disappeared frames
            if prod.last_seen < current_time - 0.05:  # Buffer for current frame time
                prod.disappeared_frames += 1
                
                # Check if a hand is currently hovering over its last known location
                hand_hovering = False
                min_hand_dist = float('inf')
                for hand in hands_critical_pts:
                    for pt in hand['points']:
                        dist = self._get_distance(pt, prod.centroid)
                        if dist < min_hand_dist:
                            min_hand_dist = dist
                    if min_hand_dist < self.proximity_threshold_px or any(self._point_inside_bbox(pt, prod.bbox) for pt in hand['points']):
                        hand_hovering = True
                
                # If product is gone, and a hand was hovering/touching it recently or now
                if prod.disappeared_frames >= self.max_disappeared_frames:
                    # Determine if it was picked up / removed
                    was_near_hand_recently = (len(prod.hand_proximity_history) > 0 and 
                                              prod.hand_proximity_history[-1] < self.proximity_threshold_px)
                    
                    if hand_hovering or was_near_hand_recently:
                        # Event trigger: PICK_UP (hand lifted it or took it)
                        self._log_event("PICK_UP", prod.label, prod.id)
                    else:
                        # Object vanished without a hand (e.g. tracking glitch or occlusion)
                        self._log_event("LOST", prod.label, prod.id)
                        
                    disappeared_ids.append(prod_id)
            
        for prod_id in disappeared_ids:
            del self.tracked_products[prod_id]

    def _log_event(self, event_type, label, prod_id):
        event = {
            'timestamp': time.strftime('%H:%M:%S'),
            'epoch_time': time.time(),
            'event': event_type,
            'label': label,
            'id': prod_id
        }
        self.event_log.append(event)
        # Keep log short
        if len(self.event_log) > 50:
            self.event_log.pop(0)
            
        print(f"[{event['timestamp']}] EVENT: {event_type} - {label} ({prod_id})")

    def get_logs(self):
        return self.event_log
