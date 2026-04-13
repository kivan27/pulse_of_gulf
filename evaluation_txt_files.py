import os
import glob
import numpy as np


# --- Utility Functions ---

def yolo_to_xyxy(box):
    """
    Convert a YOLO-format box (x_center, y_center, w, h) to corner coordinates (x_min, y_min, x_max, y_max).
    """
    x_center, y_center, w, h = box
    x_min = x_center - w / 2
    y_min = y_center - h / 2
    x_max = x_center + w / 2
    y_max = y_center + h / 2
    return x_min, y_min, x_max, y_max


def compute_iou(box1, box2):
    """
    Compute the Intersection over Union (IoU) between two YOLO-format boxes.
    """
    x1_min, y1_min, x1_max, y1_max = yolo_to_xyxy(box1)
    x2_min, y2_min, x2_max, y2_max = yolo_to_xyxy(box2)

    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)

    inter_w = max(0, inter_xmax - inter_xmin)
    inter_h = max(0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h

    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = area1 + area2 - inter_area

    if union_area == 0:
        return 0
    return inter_area / union_area


def load_ground_truth(file_path):
    """
    Load ground truth boxes from a text file.
    Each line is expected to have the format:
      <class_id> <x_center> <y_center> <w> <h>
    Returns a list of tuples: (class_id, (x_center, y_center, w, h))
    """
    gt_boxes = []
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            box = tuple(map(float, parts[1:]))
            gt_boxes.append((class_id, box))
    return gt_boxes


def load_predictions(file_path):
    """
    Load prediction boxes from a text file.
    Each line is expected to have the format:
      <class_id> <confidence> <x_center> <y_center> <w> <h>
    Returns a list of tuples: (class_id, confidence, (x_center, y_center, w, h))
    Predictions are sorted by descending confidence.
    """
    pred_boxes = []
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 6:
                continue
            class_id = int(parts[0])
            confidence = float(parts[1])
            box = tuple(map(float, parts[2:]))
            pred_boxes.append((class_id, confidence, box))
    # Sort predictions by descending confidence.
    pred_boxes.sort(key=lambda x: x[1], reverse=True)
    return pred_boxes


# --- Main Evaluation Code ---

# IoU threshold for matching predictions to ground truth boxes.
IOU_THRESHOLD = 0.5

# Directories containing the ground truth and prediction text files.
ground_truth_dir = "../datasets/Height_Comparison/40m/MYLTEN/20240830 (9)/labels/"  # Change this to your ground truth folder
predictions_dir = "./runs/predict/exp13/txt/"  # Change this to your predictions folder

# Get a list of all ground truth files (assumes .txt files)
gt_files = glob.glob(os.path.join(ground_truth_dir, "*.txt"))

# Lists to accumulate results across all images.
all_true_positives = []  # 1 if prediction is a true positive, 0 otherwise.
all_false_positives = []  # 1 if prediction is a false positive, 0 otherwise.
all_confidences = []  # Confidence scores for all predictions.
total_ground_truths = 0  # Total number of ground truth boxes.

# Process each ground truth file.
for gt_file in gt_files:
    # Assume prediction file has the same base name.
    base_name = os.path.splitext(os.path.basename(gt_file))[0]
    pred_file = os.path.join(predictions_dir, base_name + ".txt")

    # Load ground truth boxes for this image.
    gt_boxes = load_ground_truth(gt_file)
    total_ground_truths += len(gt_boxes)
    # Create a list to mark which ground truth boxes have been matched.
    gt_matched = [False] * len(gt_boxes)

    # Load prediction boxes (if the file exists).
    if os.path.exists(pred_file):
        pred_boxes = load_predictions(pred_file)
    else:
        pred_boxes = []

    # Process each prediction for this image.
    for pred_class, confidence, pred_box in pred_boxes:
        best_iou = 0
        best_gt_idx = -1

        # Attempt to match prediction to a ground truth box (of the same class).
        for i, (gt_class, gt_box) in enumerate(gt_boxes):
            if pred_class != gt_class:
                continue
            iou = compute_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = i

        # Determine if this prediction is a true positive.
        if best_iou >= IOU_THRESHOLD and best_gt_idx != -1 and not gt_matched[best_gt_idx]:
            all_true_positives.append(1)
            all_false_positives.append(0)
            gt_matched[best_gt_idx] = True
        else:
            all_true_positives.append(0)
            all_false_positives.append(1)
        all_confidences.append(confidence)

# Convert lists to numpy arrays for cumulative sum calculations.
all_true_positives = np.array(all_true_positives)
all_false_positives = np.array(all_false_positives)
all_confidences = np.array(all_confidences)

# Sort all detections by descending confidence.
order = np.argsort(-all_confidences)
all_true_positives = all_true_positives[order]
all_false_positives = all_false_positives[order]

# Compute cumulative true positives and false positives.
cum_tp = np.cumsum(all_true_positives)
cum_fp = np.cumsum(all_false_positives)

# Compute recall and precision at each detection.
recall = cum_tp / (total_ground_truths + 1e-6)
precision = cum_tp / (cum_tp + cum_fp + 1e-6)

# Compute Average Precision (AP) using numerical integration (trapezoidal rule).
ap = np.trapz(precision, recall)

# --- Print the Evaluation Results ---
print("Total ground truth boxes:", total_ground_truths)
print("Average Precision (AP):", ap)
print("Final Precision:", precision[-1] if len(precision) > 0 else 0)
print("Final Recall:", recall[-1] if len(recall) > 0 else 0)
