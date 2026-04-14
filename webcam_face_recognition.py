"""
Live Webcam Face & Emotion Recognition
Uses dlib for identity matching + DeepFace CNN for accurate emotion detection.
Press 'q' to quit.
"""

import cv2
import dlib
import numpy as np
import face_recognition_models
import os
import glob
import time
from datetime import datetime

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Silence TF startup noise

# Load dlib models
face_detector = dlib.get_frontal_face_detector()
predictor_model = face_recognition_models.pose_predictor_five_point_model_location()
pose_predictor = dlib.shape_predictor(predictor_model)
face_rec_model = face_recognition_models.face_recognition_model_location()
face_encoder = dlib.face_recognition_model_v1(face_rec_model)

# Load DeepFace lazily (avoids GPU first-boot freeze on main loop)
print("Loading DeepFace emotion engine (first run may download weights)...")
from deepface import DeepFace
print("DeepFace ready!")


def get_face_encodings(img, face_locations):
    poses = [pose_predictor(img, loc) for loc in face_locations]
    descriptors = []
    for pose in poses:
        full_object_detections = dlib.full_object_detections()
        full_object_detections.append(pose)
        descriptor = face_encoder.compute_face_descriptor(img, full_object_detections)
        descriptors.append(np.array(descriptor[0]))
    return descriptors


def load_and_encode(image_path):
    import PIL.Image
    img = np.array(PIL.Image.open(image_path).convert('RGB'))
    faces = face_detector(img, 1)
    if len(faces) == 0:
        return None
    encodings = get_face_encodings(img, faces)
    return encodings[0] if encodings else None


def predict_emotion(face_bgr_crop):
    """Run DeepFace CNN emotion analysis on a face crop."""
    try:
        result = DeepFace.analyze(
            face_bgr_crop,
            actions=['emotion'],
            enforce_detection=False,
            silent=True
        )
        if isinstance(result, list):
            result = result[0]
        dominant = result['dominant_emotion']
        return dominant.upper()
    except Exception:
        return ""


# --- Load known faces ---
print("Loading known face images from 'known_faces' folder...")
known_face_encodings = []
known_face_names = []

known_faces_dir = "known_faces"
if not os.path.exists(known_faces_dir):
    os.makedirs(known_faces_dir)

for filepath in glob.glob(os.path.join(known_faces_dir, "*.*")):
    filename = os.path.basename(filepath)
    name = os.path.splitext(filename)[0]
    encoding = load_and_encode(filepath)
    if encoding is not None:
        known_face_encodings.append(encoding)
        known_face_names.append(name)
        print(f" -> Registered: {name}")

print(f"Loaded {len(known_face_names)} known faces.")

# --- Start webcam ---
print("Starting webcam... Press 'q' to quit.")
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
            print(f"  -> {backend_name} works!")
            break
        else:
            cap.release()

if video_capture is None:
    print("ERROR: Could not open webcam!")
    exit(1)

face_labels = []
face_rects  = []
frame_count = 0
last_emotions = {}       # identity -> emotion string (cached)
emotion_frame_interval = 12  # Re-run DeepFace every N processed frames (~1s)
emotion_frame_tick = 0

while True:
    ret, frame = video_capture.read()
    frame_count += 1
    if not ret:
        break

    # --- Identity detection (every 3rd frame for smooth video) ---
    if frame_count % 3 == 0:
        resize_scale = 0.40
        small_frame = cv2.resize(frame, (0, 0), fx=resize_scale, fy=resize_scale)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        detected_faces = face_detector(rgb_small_frame, 0)

        face_labels = []
        face_rects  = []

        run_emotion = (emotion_frame_tick % emotion_frame_interval == 0)
        emotion_frame_tick += 1

        if detected_faces and known_face_encodings:
            encodings = get_face_encodings(rgb_small_frame, detected_faces)

            for i, encoding in enumerate(encodings):
                distances = np.linalg.norm(np.array(known_face_encodings) - encoding, axis=1)
                best_idx  = np.argmin(distances)

                label = "Unknown - Alert!"
                color = (0, 0, 255)  # Red

                if distances[best_idx] <= 0.6:
                    identity   = known_face_names[best_idx]
                    confidence = min(100, max(0, int((1.0 - distances[best_idx]) * 100)))

                    # --- DeepFace Emotion (on original-resolution face crop) ---
                    emotion_str = last_emotions.get(identity, "")
                    if run_emotion:
                        rect = detected_faces[i]
                        inv  = 1.0 / resize_scale
                        t = max(0, int(rect.top()    * inv))
                        b = min(frame.shape[0], int(rect.bottom() * inv))
                        l = max(0, int(rect.left()   * inv))
                        r = min(frame.shape[1], int(rect.right()  * inv))

                        face_crop = frame[t:b, l:r]
                        if face_crop.size > 0:
                            emo = predict_emotion(face_crop)
                            if emo:
                                emotion_str = f" | {emo}"
                                last_emotions[identity] = emotion_str

                    label = f"{identity} ({confidence}%){emotion_str}"
                    color = (0, 200, 0)  # Green

                rect = detected_faces[i]
                face_labels.append((label, color))
                face_rects.append((rect.top(), rect.right(), rect.bottom(), rect.left()))

        elif detected_faces:
            for rect in detected_faces:
                face_labels.append(("Unknown - Alert!", (0, 0, 255)))
                face_rects.append((rect.top(), rect.right(), rect.bottom(), rect.left()))

    # --- Draw Time/Date in Top Right ---
    dt_string = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    (tw, th), _ = cv2.getTextSize(dt_string, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.putText(frame, dt_string, (frame.shape[1] - tw - 10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    # --- Draw face boxes ---
    inv_scale = 1.0 / 0.40
    for (top, right, bottom, left), (label, color) in zip(face_rects, face_labels):
        top    = int(top    * inv_scale)
        right  = int(right  * inv_scale)
        bottom = int(bottom * inv_scale)
        left   = int(left   * inv_scale)

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, bottom - 38), (right, bottom), color, cv2.FILLED)
        cv2.putText(frame, label, (left + 6, bottom - 8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1)

    cv2.namedWindow("Face & Emotion Recognition", cv2.WINDOW_NORMAL)
    cv2.imshow("Face & Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_capture.release()
cv2.destroyAllWindows()
print("Done.")
