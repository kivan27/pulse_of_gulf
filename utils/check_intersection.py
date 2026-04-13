import os

def check_intersection(source_folder, comparison_folder):
    # Get list of files (without extensions) in source folder
    source_files = set(os.path.splitext(f)[0] for f in os.listdir(source_folder) if os.path.isfile(os.path.join(source_folder, f)))

    # Get list of files (without extensions) in comparison folder
    comparison_files = set(os.path.splitext(f)[0] for f in os.listdir(comparison_folder) if os.path.isfile(os.path.join(comparison_folder, f)))

    # Calculate intersection
    intersection_files = source_files.intersection(comparison_files)
    intersection_count = len(intersection_files)

    print(f"Number of intersecting files/Number of files: {intersection_count}/{len(source_files)}")

    # Optionally, print the names of the intersecting files
    if intersection_count > 0:
    #     print("Intersecting files:")
        for file in intersection_files:
        #     print(file)

    # return intersection_count

if __name__ == "__main__":
    source_folder = "../datasets/Frames_Annotations_ultra/val/images"
    comparison_folder = "../datasets/Frames_Annotations_ultra/train/images"

    check_intersection(source_folder, comparison_folder)
