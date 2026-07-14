from ultralytics import YOLO

model = YOLO("models/rpw_best.pt")

results = model.predict(source=0, conf=0.65, show=True)