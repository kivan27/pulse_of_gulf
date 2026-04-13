import os
import shutil
def copy_images_and_annotations(source_images_folder, source_labels_folder, target_images_folder, target_labels_folder,
                                target_class=0):
    # Ensure the target directories exist
    os.makedirs(target_images_folder, exist_ok=True)
    os.makedirs(target_labels_folder, exist_ok=True)

    # Iterate through all annotation files
    for label_file in os.listdir(source_labels_folder):
        if label_file.endswith(".txt"):
            label_path = os.path.join(source_labels_folder, label_file)

            # Read the annotation file
            with open(label_path, "r") as f:
                lines = f.readlines()

            # Check if the file contains the target class
            contains_target_class = any(line.startswith(f"{target_class} ") for line in lines)

            if contains_target_class:
                # Copy the annotation file
                target_label_path = os.path.join(target_labels_folder, label_file)
                shutil.copy(label_path, target_label_path)

                # Copy the corresponding image file (assuming the same name but with an image extension)
                image_file_base = os.path.splitext(label_file)[0]
                for ext in [".jpg", ".png", ".jpeg"]:
                    image_file = os.path.join(source_images_folder, image_file_base + ext)
                    if os.path.exists(image_file):
                        target_image_path = os.path.join(target_images_folder, image_file_base + ext)
                        shutil.copy(image_file, target_image_path)
                        print(f"Copied: {image_file} and {label_path}")
                        break


if __name__ == "__main__":
    source_images_folder = '../datasets/20240507_19/test/images'
    source_labels_folder = '../datasets/20240507_19/test/labels'
    target_images_folder = '../datasets/custom_coastal_datasets/MYLTEN_20240507_19_test/images'
    target_labels_folder = '../datasets/custom_coastal_datasets/MYLTEN_20240507_19_test/labels'

    target_class = 0  # Specify the target class

    copy_images_and_annotations(source_images_folder, source_labels_folder, target_images_folder, target_labels_folder,
                                target_class)