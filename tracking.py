import cv2
import pandas as pd
from sklearn.metrics import mean_absolute_error
import numpy as np

# --- CONFIG ---
ROI_TOP_LEFT = (305, 240) 
ROI_BOTTOM_RIGHT = (525, 400)
BLUE_BONE_HIGH = np.array([200, 220, 255])
BLUE_BONE_LOW = np.array([30, 130, 220])
MIN_AREA = 30
MAX_AREA = 4000  
GRACE_PERIOD_FRAMES = 3
MIN_FRAMES_TO_QUALIFY = 10 # Bone must be seen for 5 frames to be "real"

found_bones = []
# --------------

for i in range(0, 10):
    cap = cv2.VideoCapture(f'data/video{i+1}.mp4')
    bone_count = 0
    tracked_bones = {}  
    next_bone_id = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # 1. Image Processing
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, BLUE_BONE_LOW, BLUE_BONE_HIGH)
        eroded = cv2.erode(mask, np.ones((3,3), np.uint8), iterations=2)
        dilated = cv2.dilate(eroded, np.ones((3,3), np.uint8), iterations=9)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        frame_to_show = frame.copy()
        current_centers = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)
            
            if perimeter > 0:
                circularity = (4 * np.pi * area) / (perimeter * perimeter)

                # Filter by Shape and Size
                if 0.3 < circularity < 0.8:
                    if MIN_AREA < area < MAX_AREA:
                        M = cv2.moments(cnt)
                        if M["m00"] > 0:
                            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                            current_centers.append((cx, cy))
                        

        # 2. Tracking & Maturity Logic
        updated_tracked_bones = {}
        active_this_frame = []

        for pos in current_centers:
            matched_id = None
            for b_id, data in tracked_bones.items():
                if np.linalg.norm(np.array(pos) - np.array(data[0])) < 15:
                    matched_id = b_id
                    break
            
            if matched_id is not None:
                # Increment frames_seen for existing bone
                prev_seen = tracked_bones[matched_id][2]
                updated_tracked_bones[matched_id] = [pos, 0, prev_seen + 1]
                active_this_frame.append((matched_id, pos, prev_seen + 1))
            else:
                # Start new bone with 1 frame seen
                updated_tracked_bones[next_bone_id] = [pos, 0, 1]
                active_this_frame.append((next_bone_id, pos, 1))
                next_bone_id += 1

        # 3. Pickup Check with Maturity Filter
        for b_id, data in tracked_bones.items():
            if b_id not in updated_tracked_bones:
                last_pos, missing_count, frames_seen = data
                
                in_hitbox = (ROI_TOP_LEFT[0] < last_pos[0] < ROI_BOTTOM_RIGHT[0] and 
                            ROI_TOP_LEFT[1] < last_pos[1] < ROI_BOTTOM_RIGHT[1])
                
                if in_hitbox:
                    # If it's still in the grace period, keep tracking it as missing
                    if missing_count < GRACE_PERIOD_FRAMES:
                        updated_tracked_bones[b_id] = [last_pos, missing_count + 1, frames_seen]
                    else:
                        # VALIDATION: Only count if it was seen long enough to not be water
                        if frames_seen >= MIN_FRAMES_TO_QUALIFY:
                            bone_count += 1
                            print(f"Confirmed: Bone {b_id} collected! (Seen for {frames_seen} frames)")

        tracked_bones = updated_tracked_bones

        # --- VISUALIZATION ---
        cv2.rectangle(frame_to_show, ROI_TOP_LEFT, ROI_BOTTOM_RIGHT, (255, 255, 0), 2)
        
        for b_id, pos, seen in active_this_frame:
            # Color changes to Green if it's "Mature" enough to be a bone
            color = (0, 255, 0) if seen >= MIN_FRAMES_TO_QUALIFY else (0, 0, 255)
            cv2.circle(frame_to_show, pos, 10, color, -1) 
            cv2.putText(frame_to_show, f"ID:{b_id} ({seen}f)", (pos[0]+12, pos[1]), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        cv2.putText(frame_to_show, f"Total Bones: {bone_count}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
        
        cv2.imshow('Bone Detection & Tracking', frame_to_show)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()
    found_bones.append(bone_count)

print(f"{mean_absolute_error(pd.read_csv(f"data/count.csv")["count"], found_bones)}")