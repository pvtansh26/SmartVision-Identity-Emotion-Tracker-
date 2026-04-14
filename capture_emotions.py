"""
Step 1: Custom Emotion Dataset Builder
Automatically captures 20 frames per emotion to build a custom SVM dataset.
"""

import cv2
import os
import time

emotions = ["neutral", "happy", "sad", "angry"]
base_dir = "emotions_dataset"

if not os.path.exists(base_dir):
    os.makedirs(base_dir)

# Initialize webcam using robust backends
backends = [
    (cv2.CAP_DSHOW, "DirectShow"),
    (cv2.CAP_MSMF, "MSMF"),
    (cv2.CAP_ANY, "Default"),
]

video_capture = None
for backend_id, backend_name in backends:
    cap = cv2.VideoCapture(0, backend_id)
    if cap.isOpened():
        time.sleep(1)
        ret, test_frame = cap.read()
        if ret and test_frame is not None:
            video_capture = cap
            print(f"Webcam opened with {backend_name}")
            break
        else:
            cap.release()

if video_capture is None:
    print("ERROR: Could not open webcam!")
    exit(1)

cv2.namedWindow("Emotion Capture", cv2.WINDOW_NORMAL)

print("Get ready! The script will guide you through expressing 4 emotions.")
print("Each emotion will record 20 quick snapshot frames of your face.")
time.sleep(2)

for emotion in emotions:
    emotion_dir = os.path.join(base_dir, emotion)
    if not os.path.exists(emotion_dir):
        os.makedirs(emotion_dir)

    # 3 second countdown
    for i in range(3, 0, -1):
        ret, frame = video_capture.read()
        display = frame.copy()
        cv2.putText(display, f"Get ready to look {emotion.upper()}!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(display, f"Starting in {i}...", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Emotion Capture", display)
        cv2.waitKey(1000)

    # Capture 20 frames
    print(f"Capturing {emotion}...")
    frames_captured = 0
    while frames_captured < 20:
        ret, frame = video_capture.read()
        if not ret:
            continue
        
        # Save frame
        filepath = os.path.join(emotion_dir, f"{emotion}_{int(time.time()*1000)}.jpg")
        cv2.imwrite(filepath, frame)
        frames_captured += 1

        # Display progress
        display = frame.copy()
        cv2.putText(display, f"HOLD {emotion.upper()} FACE! [{frames_captured}/20]", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
        cv2.imshow("Emotion Capture", display)
        cv2.waitKey(100) # Short delay between captures to add slight variations

video_capture.release()
cv2.destroyAllWindows()
print("All emotions successfully captured!")
