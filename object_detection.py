import cv2
import numpy as np

# --- SETTINGS ---
VIDEO_FILE = "video.mp4"         # Path to the video file you want to process
OBJ1_FILE = "yellow_base.jpg"    # First cropped template (object image)
OBJ2_FILE = "red_cap.jpg"        # Second cropped template (object image)
SCREENSHOT_EVERY = 30            # Save a screenshot every 30 frames
MAX_SHOTS = 7                    # Maximum number of screenshots to save


THRESH_OBJ1 = 0.60
THRESH_OBJ2 = 0.55               # Lower threshold if object 2 is harder to detect

# List of scales to resize the template for matching (handles zoom in/out)
SCALES = (1.0, 0.9, 0.8, 1.1, 1.2)

# Matching method (OpenCV built-in) → normalized correlation coefficient
METHOD = cv2.TM_CCOEFF_NORMED


# --- LOAD VIDEO AND OBJECT TEMPLATES ---
cap = cv2.VideoCapture(VIDEO_FILE)
if not cap.isOpened():
    raise RuntimeError("Cannot open video.mp4")

# Read the two cropped template images
obj1 = cv2.imread(OBJ1_FILE)
obj2 = cv2.imread(OBJ2_FILE)
if obj1 is None or obj2 is None:
    raise RuntimeError("Could not read yellow_base.jpg or red_cap.jpg (check filenames/paths).")

# Convert templates to grayscale (easier for matching)
obj1_gray = cv2.cvtColor(obj1, cv2.COLOR_BGR2GRAY)
obj2_gray = cv2.cvtColor(obj2, cv2.COLOR_BGR2GRAY)

# Apply Gaussian blur to reduce noise (makes matching more stable)
obj1_gray = cv2.GaussianBlur(obj1_gray, (3,3), 0)
obj2_gray = cv2.GaussianBlur(obj2_gray, (3,3), 0)

# Save template sizes (width and height)
h1, w1 = obj1_gray.shape
h2, w2 = obj2_gray.shape


def best_match_multiscale(frame_gray, templ_gray, scales=SCALES, method=METHOD):
   
    best_score = -1.0
    best = (None, None, None, None)

    # Loop over different scales
    for s in scales:
        new_w = max(8, int(templ_gray.shape[1] * s))  # prevent too-small template
        new_h = max(8, int(templ_gray.shape[0] * s))
        resized = cv2.resize(templ_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Perform template matching
        res = cv2.matchTemplate(frame_gray, resized, method)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

        # Choose score and location depending on method
        score = max_val if method in (cv2.TM_CCORR_NORMED, cv2.TM_CCOEFF_NORMED, cv2.TM_CCOEFF) else -min_val
        loc = max_loc if method in (cv2.TM_CCORR_NORMED, cv2.TM_CCOEFF_NORMED, cv2.TM_CCOEFF) else min_loc

        # Keep the best score across all scales
        if score > best_score:
            best_score = score
            best = (loc, new_w, new_h, resized)

    (loc, new_w, new_h, _) = best
    return best_score, loc, new_w, new_h


# --- MAIN LOOP OVER VIDEO FRAMES ---
frame_count = 0   # track frame number
saved = 0         # track how many screenshots saved

while True:
    ret, frame = cap.read()
    if not ret:
        break   # stop when video ends
    frame_count += 1

    # Convert current frame to grayscale and blur it
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)

    # --- Detect object 1 ---
    score1, loc1, w1s, h1s = best_match_multiscale(gray, obj1_gray)
    if frame_count % 60 == 0:  # print debug info every 60 frames
        print(f"[Debug] f{frame_count} Obj1 score: {score1:.3f}")
    if score1 is not None and score1 >= THRESH_OBJ1:
        top_left = loc1
        bottom_right = (top_left[0] + w1s, top_left[1] + h1s)
        cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
        cv2.putText(frame, f"yellow_base ({score1:.2f})", 
                    (top_left[0], top_left[1]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    # --- Detect object 2 ---
    score2, loc2, w2s, h2s = best_match_multiscale(gray, obj2_gray)
    if frame_count % 60 == 0:
        print(f"[Debug] f{frame_count} Obj2 score: {score2:.3f}")
    if score2 is not None and score2 >= THRESH_OBJ2:
        top_left = loc2
        bottom_right = (top_left[0] + w2s, top_left[1] + h2s)
        cv2.rectangle(frame, top_left, bottom_right, (255, 0, 0), 2)
        cv2.putText(frame, f"red_cap ({score2:.2f})",
                    (top_left[0], top_left[1]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

    # --- Save screenshots every N frames ---
    if frame_count % SCREENSHOT_EVERY == 0 and saved < MAX_SHOTS:
        cv2.imwrite(f"screenshot_{saved+1}.jpg", frame)
        saved += 1

    # Show the live detection window
    cv2.imshow("Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):  # press 'q' to quit early
        break

# --- CLEANUP ---
cap.release()
cv2.destroyAllWindows()
