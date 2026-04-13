import pickle
import os
import glob

# Define your image dimensions
IMG_WIDTH = 3840
IMG_HEIGHT = 2160

source_folder = "./runs/predict/exp13/pickles/"
output_folder = "./runs/predict/exp13/txt/"

# Create the output folder if it does not exist.
os.makedirs(output_folder, exist_ok=True)

# Get a list of all pickle files in the source folder.
pickle_files = glob.glob(os.path.join(source_folder, "*.pickle"))

for pickle_file_path in pickle_files:
    # Create a corresponding txt file name. For example, "20240830 (11) 001.pickle" becomes "20240830 (11) 001.txt".
    base_name = os.path.splitext(os.path.basename(pickle_file_path))[0]
    output_txt_path = os.path.join(output_folder, base_name + ".txt")

    with open(output_txt_path, "w") as f_out:
        with open(pickle_file_path, "rb") as f_in:
            while True:
                try:
                    # Load an object from the pickle file.
                    obj = pickle.load(f_in)

                    # Sometimes the object may be a list of predictions,
                    # so check its type.
                    if isinstance(obj, list):
                        predictions = obj
                    else:
                        predictions = [obj]

                    # Loop over each prediction and extract the info.
                    for pred in predictions:
                        # Extract class id (assuming it's stored in pred.category.id)
                        class_id = pred.category.id
                        # Extract confidence score (assuming it's stored in pred.score.value)
                        confidence = pred.score.value
                        # Extract bounding box coordinates. The printout suggests
                        # that bbox is stored with x1, y1, x2, y2.
                        x, y, w, h = pred.bbox.to_xywh()

                        # Convert (x, y, w, h) to YOLO format:
                        # 1. Calculate the center of the bounding box.
                        x_center = x + w / 2
                        y_center = y + h / 2

                        # 2. Normalize the coordinates by the image dimensions.
                        x_center_norm = x_center / IMG_WIDTH
                        y_center_norm = y_center / IMG_HEIGHT
                        w_norm = w / IMG_WIDTH
                        h_norm = h / IMG_HEIGHT

                        # Write the formatted string to the output file.
                        # If you prefer a different order for the coordinates,
                        # just swap x2 and y1 accordingly.
                        f_out.write(f"{class_id} {confidence} {x_center_norm} {y_center_norm} {w_norm} {h_norm}\n")
                except EOFError:
                    # End of file reached.
                    break