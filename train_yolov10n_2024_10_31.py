from ultralytics import YOLO

model = YOLO("yolov10n.pt")

results = model.train(data="./data/coastal_data_2024_10_31.yaml", epochs=100, imgsz=2016, batch=16, device=[0,1])
