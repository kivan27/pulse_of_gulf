import os
from collections import Counter


def count_yolo_classes(annotations_folder, num_classes=10):
    """
    Count the occurrences of each class in YOLO-formatted annotation files.

    :param annotations_folder: Path to the folder containing .txt annotation files
    :param num_classes: Total number of classes (default is 8)
    :return: Dictionary mapping class IDs to their counts
    """
    counts = {i: 0 for i in range(num_classes)}

    for filename in os.listdir(annotations_folder):
        if filename.lower().endswith('.txt'):
            filepath = os.path.join(annotations_folder, filename)
            with open(filepath, 'r') as file:
                for line in file:
                    parts = line.strip().split()
                    if parts:
                        try:
                            cls_id = int(float(parts[0]))
                            if cls_id in counts:
                                counts[cls_id] += 1
                        except ValueError:
                            # Skip lines where the class ID isn't a valid number
                            continue
    return counts


if __name__ == '__main__':
    # annotations_folder = ('../datasets/20250617/train/labels')
    # annotations_folder = ('../datasets/Height_Comparison/40m/PHASPP_SUR/20240901 (5)/labels')
    # annotations_folder = ('/path/to/your/datasets/Frames_Annotations_ultra/train/labels')
    # annotations_folder = ('/path/to/your/datasets/20240507_19/train/labels')
    annotations_folder = ('/path/to/your/datasets/labels')
    counts = count_yolo_classes(annotations_folder)
    print("Class counts:")
    for cls_id, count in sorted(counts.items()):
        print(f"  Class {cls_id}: {count}")
    annotations_folder = ('/path/to/your/datasets')
    counts = count_yolo_classes(annotations_folder)
    print("Class counts:")
    for cls_id, count in sorted(counts.items()):
        print(f"  Class {cls_id}: {count}")

    annotations_folder = ('/path/to/your/datasets')
    counts = count_yolo_classes(annotations_folder)
    print("Class counts:")
    for cls_id, count in sorted(counts.items()):
        print(f"  Class {cls_id}: {count}")