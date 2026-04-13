from ultralytics import YOLO

model = YOLO("./runs/detect/train11/weights/best.pt")

results = model.train(data="./data/coastal_data_2024_06_11.yaml", epochs=30, imgsz=2016, batch=16,
                      freeze=10, device=[0,1])
                      # optimizer='SGD', lr0=0.00005, device=[0,1])
