from sahi import AutoDetectionModel
from sahi.predict import get_prediction, get_sliced_prediction, predict

detection_model = AutoDetectionModel.from_pretrained(
    model_type='yolo11', # or 'yolov8'
    model_path='./runs/detect/train16/weights/best.pt',
    confidence_threshold=0.3,
    device="cuda:0", # or 'cuda:0'
)

result = get_prediction("../datasets/Height_Comparison/60m/MYLTEN/20240830 (11)/images/20240830 (11) 029.jpg", detection_model)
result.export_visuals(export_dir="./visualisation/")

# result = get_sliced_prediction(
#     "../datasets/Height_Comparison/60m/MYLTEN/20240830 (11)/images/20240830 (11) 029.jpg",
#     detection_model,
#     slice_height = 480,
#     slice_width = 640,
#     overlap_height_ratio = 0.2,
#     overlap_width_ratio = 0.2
# )
#
# result.export_visuals(export_dir="./visualisation/")