from ultralytics import YOLO

model = YOLO("./runs/detect/train15/weights/best.pt")
#model = YOLO("./yolov10n_coastal_best.py")
model.val(imgsz=2016, conf=0.25, iou=0.7)
