from sahi import AutoDetectionModel
from sahi.predict import get_prediction, get_sliced_prediction, predict


model_type='yolo11'
model_path='./runs/detect/train16/weights/best.pt'
confidence_threshold=0.3
device="cuda:0"

# Slice height and width are calculated as the height(width) of the image multiplied by
# the ratio between the "real" size of the object (based on the initial training set)
# and the size of the object in the validation set.
# For example, for the altitude of 60m, the size of the objects is approximately two times smaller
# than for initial altitude (30m). This means that the slice_height=1/2*height
slice_height = int((3/4)*2160)
slice_width = int((3/4)*3840)
overlap_height_ratio = 0.2
overlap_width_ratio = 0.2

source_image_dir = "../datasets/Height_Comparison/40m/MYLTEN/20240830 (9)/images/"

predict(
    model_type=model_type,
    model_path=model_path,
    model_device=device,
    model_confidence_threshold=confidence_threshold,
    source=source_image_dir,
    slice_height=slice_height,
    slice_width=slice_width,
    overlap_height_ratio=overlap_height_ratio,
    overlap_width_ratio=overlap_width_ratio,
    novisual=False,
    export_pickle=True
)