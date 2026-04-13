from ultralytics import YOLO

model = YOLO("./runs/detect/train15/weights/best.pt")

model.train(data="./data/coastal_data_2025_06_17.yaml", epochs=10, imgsz=2016, batch=16,
            optimizer="SGD", lr0=1e-2, momentum=0.937, freeze=["backbone"], device=[0, 1])

model.train(data="./data/coastal_data_2025_06_17.yaml", epochs=30, imgsz=2016, batch=16, lr0=1e-3,
            optimizer="SGD", lrf=0.1, momentum=0.937, freeze=0, patience=10, device=[0, 1])
