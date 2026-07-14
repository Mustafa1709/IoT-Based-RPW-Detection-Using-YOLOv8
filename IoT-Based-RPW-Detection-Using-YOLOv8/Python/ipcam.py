import os
import cv2
from ultralytics import YOLO

# ===============================
# LOAD MODEL
# ===============================
model_path = os.path.join("models", "best.pt")
model = YOLO(model_path)

CONF_THRESHOLD = 0.70
IOU_THRESHOLD = 0.45

MAX_BOX_AREA_RATIO = 0.40
MIN_BOX_AREA_RATIO = 0.001
MAX_ASPECT_RATIO = 3.0

# ===============================
# USE IP CAMERA HERE
# ===============================q
ip_address = "http://192.168.137.176:8080/video"   # CHANGE THIS
cap = cv2.VideoCapture(ip_address)

if not cap.isOpened():
    print("IP Camera not detected")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame_height, frame_width = frame.shape[:2]
    frame_area = frame_width * frame_height

    results = model.predict(
        frame,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        verbose=False
    )

    annotated_frame = frame.copy()

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            box_width = x2 - x1
            box_height = y2 - y1
            box_area = box_width * box_height
            area_ratio = box_area / frame_area

            if area_ratio > MAX_BOX_AREA_RATIO:
                continue
            if area_ratio < MIN_BOX_AREA_RATIO:
                continue

            aspect_ratio = box_width / (box_height + 1e-6)
            if aspect_ratio > MAX_ASPECT_RATIO or aspect_ratio < (1 / MAX_ASPECT_RATIO):
                continue

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(
                annotated_frame,
                f"RPW {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,255,0),
                2
            )

    cv2.imshow("RPW IP Camera Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()