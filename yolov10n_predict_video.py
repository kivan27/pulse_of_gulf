from ultralytics import YOLO
import os

model = YOLO("./runs/detect/train12/weights/best.pt")

video = '../datasets/vis_videos/20240430_10.mp4'
video_1 = '../datasets/vis_videos/20240430_8.mp4'
#
model.predict(source=video, save=True, verbose=True, device=0)
model.predict(source=video_1, save=True, verbose=True, device=0)

# basepath = '../datasets/Poorvids_not_annotated'

# for folder in os.listdir(basepath):
#     dir = basepath + '/' + folder + '/images'
#     model.predict(source=dir, imgsz=2016, device=0, batch=16,
#                   iou=0.6, conf=0.001, save_txt=True)