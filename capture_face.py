"""
Capture a face photo from webcam for registration.
Press SPACE to capture, Q to quit.
Tries DirectShow backend on Windows for better compatibility.
"""
import cv2
import time
import sys

# Try DirectShow backend first (more reliable on Windows), then fallback
backends = [
    (cv2.CAP_DSHOW, "DirectShow"),
    (cv2.CAP_MSMF, "MSMF"),
    (cv2.CAP_ANY, "Default"),
]

video_capture = None
for backend_id, backend_name in backends:
    print(f"Trying {backend_name} backend...")
    cap = cv2.VideoCapture(0, backend_id)
    time.sleep(1)
    ret, test_frame = cap.read()
    if ret and test_frame is not None:
        video_capture = cap
        print(f"  -> {backend_name} works!")
        break
    else:
        cap.release()
        print(f"  -> {backend_name} failed, trying next...")

if video_capture is None:
    print("ERROR: Could not open webcam with any backend!")
    print("Please make sure:")
    print("  1. No other app is using the camera")
    print("  2. Camera access is allowed in Windows Settings > Privacy > Camera")
    sys.exit(1)

print("\n=== FACE CAPTURE ===")
print("Position your face in front of the camera.")
print("Press SPACE to capture your photo, Q to quit.")

captured = False
while True:
    ret, frame = video_capture.read()
    if not ret or frame is None:
        continue

    display = frame.copy()
    cv2.putText(display, "Press SPACE to capture, Q to quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Capture Your Face", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord(' '):
        cv2.imwrite("ansh.jpg", frame)
        print("Photo saved as ansh.jpg!")
        captured = True
        break
    elif key == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()

if captured:
    print("Success! Your face has been registered.")
else:
    print("No photo captured.")
