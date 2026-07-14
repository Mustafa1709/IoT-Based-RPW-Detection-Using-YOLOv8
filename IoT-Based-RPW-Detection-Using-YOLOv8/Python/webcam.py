from ultralytics import YOLO
import cv2
import torch
import os
import time

# Load model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "best.pt")

if not os.path.exists(model_path):
    print("Model not found!")
    exit()

model = YOLO(model_path)

device = 0 if torch.cuda.is_available() else "cpu"
print("Using:", "GPU" if device == 0 else "CPU")

cap = cv2.VideoCapture(0)

prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.7, imgsz=416, device=device)
    frame = results[0].plot()

    # FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    cv2.putText(frame, f"FPS: {int(fps)}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.imshow("Webcam Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()