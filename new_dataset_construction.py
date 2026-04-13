import os
import math
import random
import shutil
from collections import defaultdict, Counter
from pathlib import Path

random.seed(42)

def read_yolo_labels(label_path):
    """
    Returns: dict img_stem -> Counter({class_id: count_in_that_image})
    Assumes label files are in label_path/*.txt and images live alongside in a parallel images folder.
    """
    per_image_counts = {}
    for txt in Path(label_path).glob("*.txt"):
        counts = Counter()
        with open(txt, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                cls = int(parts[0])
                counts[cls] += 1
        per_image_counts[txt.stem] = counts
    return per_image_counts

def sum_counts(per_image_counts):
    total = Counter()
    for c in per_image_counts.values():
        total.update(c)
    return total

def proportions(counts):
    total = sum(counts.values())
    if total == 0:
        return {k: 0.0 for k in sorted(counts)}
    return {k: counts[k]/total for k in sorted(counts)}

def pick_by_major_class(per_image_counts, per_class_quota):
    """
    Simple stratified sampling when each image is assigned to its 'major' class (ties broken arbitrarily).
    Returns a set of img_stems.
    """
    # Bucket images by their major class
    buckets = defaultdict(list)
    for stem, cnts in per_image_counts.items():
        if not cnts:
            continue
        major = max(cnts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        buckets[major].append(stem)
    # Shuffle within each bucket
    for lst in buckets.values():
        random.shuffle(lst)
    # Take up to quota per class
    selected = set()
    for cls, q in per_class_quota.items():
        pool = buckets.get(cls, [])
        selected.update(pool[:q])
    return selected

def greedy_cover(per_image_counts, class_targets):
    """
    Multi-label aware greedy selection:
    At each step, choose the image that most reduces remaining targets (by sum of min(img_count_c, remaining_c)).
    Returns a set of img_stems.
    """
    remaining = Counter({c: max(0, t) for c, t in class_targets.items()})
    candidate_items = dict(per_image_counts)  # shallow copy
    selected = set()

    # Precompute a quick score function
    def score(stem):
        cnts = candidate_items[stem]
        return sum(min(cnts[c], remaining[c]) for c in remaining)

    # Continue until no target remains or no positive-score image remains
    while sum(remaining.values()) > 0 and candidate_items:
        # Find best image
        best_stem, best_score = None, 0
        # Small optimization: stop early if nothing can help
        for stem in candidate_items.keys():
            s = score(stem)
            if s > best_score:
                best_stem, best_score = stem, s
        if best_score == 0 or best_stem is None:
            break
        # Take it
        selected.add(best_stem)
        # Update remaining targets
        for c, k in candidate_items[best_stem].items():
            if remaining[c] > 0:
                remaining[c] = max(0, remaining[c] - k)
        # Remove from candidates
        del candidate_items[best_stem]

    return selected

def compute_targets_to_match_old_props(old_counts, new_counts, desired_old_images=None, desired_old_labels=None, per_image_counts_old=None):
    """
    Compute class-wise label targets for old data so that (new + selected_old) proportions approximate old proportions.

    You must specify ONE of:
      - desired_old_labels: target total label count to draw from old
      - desired_old_images: target number of old images (will be converted into an approximate label budget using avg labels/img)

    Returns: dict class_id -> target_label_count_from_old
    """
    p_old = proportions(old_counts)
    total_new = sum(new_counts.values())

    if desired_old_labels is None:
        if desired_old_images is None:
            raise ValueError("Provide desired_old_labels or desired_old_images.")
        # Estimate labels/image from old data
        if per_image_counts_old is None:
            raise ValueError("per_image_counts_old required when using desired_old_images.")
        total_labels_old = sum(old_counts.values())
        avg_labels_per_img_old = total_labels_old / max(1, len(per_image_counts_old))
        desired_old_labels = int(round(desired_old_images * avg_labels_per_img_old))

    total_target = total_new + desired_old_labels

    # Ideal total labels per class in final mix
    ideal_final = {c: p_old.get(c, 0.0) * total_target for c in set(old_counts.keys()) | set(new_counts.keys())}

    # Old labels we need per class = ideal_final - new_counts (clip to >= 0)
    targets = {c: int(max(0, round(ideal_final.get(c, 0) - new_counts.get(c, 0)))) for c in ideal_final}
    return targets

def copy_selection(selected_stems, old_images_dir, old_labels_dir, out_images_dir, out_labels_dir, image_exts=(".jpg", ".jpeg", ".png")):
    os.makedirs(out_images_dir, exist_ok=True)
    os.makedirs(out_labels_dir, exist_ok=True)
    copied = 0
    for stem in selected_stems:
        # copy label
        src_lbl = Path(old_labels_dir) / f"{stem}.txt"
        if src_lbl.exists():
            shutil.copy2(src_lbl, Path(out_labels_dir) / f"{stem}.txt")
        # copy the first matching image extension
        found = False
        for ext in image_exts:
            src_img = Path(old_images_dir) / f"{stem}{ext}"
            if src_img.exists():
                shutil.copy2(src_img, Path(out_images_dir) / f"{stem}{ext}")
                found = True
                break
        if found:
            copied += 1
    return copied

if __name__ == "__main__":
    # ========= configure these paths =========
    OLD_IMAGES = "../datasets/Frames_Annotations_ultra/train/images"
    OLD_LABELS = "../datasets/Frames_Annotations_ultra/train/images"
    NEW_IMAGES = ""
    NEW_LABELS = "/path/to/new_dataset/labels/train"

    # Where to place the merged dataset (we’ll copy ONLY selected old items here; you can later add/link new set)
    OUT_IMAGES = "/path/to/merged/images/train"
    OUT_LABELS = "/path/to/merged/labels/train"

    # ----- choose ONE mode below -----

    MODE = "match_final_to_old"  # or "stratified_old_fraction"

    # For MODE="stratified_old_fraction"
    OLD_FRACTION = 0.25  # take 25% of old images, by major class, preserving old mix

    # For MODE="match_final_to_old"
    DESIRED_OLD_IMAGES = 500   # choose how many old images to bring in (or set to None)
    DESIRED_OLD_LABELS = None  # OR specify label budget (mutually exclusive with images)

    # =========================================

    # Read counts
    old_img_counts = read_yolo_labels(OLD_LABELS)
    new_img_counts = read_yolo_labels(NEW_LABELS)

    old_counts = sum_counts(old_img_counts)
    new_counts = sum_counts(new_img_counts)

    print("Old label counts:", dict(old_counts))
    print("New label counts:", dict(new_counts))
    print("Old proportions:", proportions(old_counts))
    print("New proportions:", proportions(new_counts))

    if MODE == "stratified_old_fraction":
        # Assign major class per image, then sample proportionally
        # Build per-class image lists
        per_class_images = defaultdict(list)
        for stem, cnts in old_img_counts.items():
            if not cnts:
                continue
            major = max(cnts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            per_class_images[major].append(stem)

        # Compute per-class quotas
        total_old_imgs = sum(len(v) for v in per_class_images.values())
        take_total = int(round(OLD_FRACTION * total_old_imgs))
        # Quotas proportional to counts of images per major class
        quotas = {}
        for cls, lst in per_class_images.items():
            quotas[cls] = int(round(len(lst) / total_old_imgs * take_total))

        # Adjust rounding: ensure exact total
        diff = take_total - sum(quotas.values())
        if diff != 0:
            # Nudge the largest buckets by +1 or -1 as needed
            order = sorted(per_class_images.items(), key=lambda kv: len(kv[1]), reverse=(diff>0))
            idx = 0
            while diff != 0 and idx < len(order):
                cls = order[idx][0]
                quotas[cls] += 1 if diff>0 else -1 if quotas[cls]>0 else 0
                diff += -1 if diff>0 else 1
                idx = (idx + 1) % len(order)

        selected = pick_by_major_class(old_img_counts, quotas)

    elif MODE == "match_final_to_old":
        targets = compute_targets_to_match_old_props(
            old_counts, new_counts,
            desired_old_images=DESIRED_OLD_IMAGES,
            desired_old_labels=DESIRED_OLD_LABELS,
            per_image_counts_old=old_img_counts
        )
        print("Per-class label targets from OLD to match final to OLD proportions:", targets)
        selected = greedy_cover(old_img_counts, targets)
    else:
        raise ValueError("Unknown MODE")

    print(f"Selected {len(selected)} old images.")

    copied = copy_selection(selected, OLD_IMAGES, OLD_LABELS, OUT_IMAGES, OUT_LABELS)
    print(f"Copied {copied} images into {OUT_IMAGES} (labels copied into {OUT_LABELS}).")

    # Note: you probably want to *also* link/copy ALL your new dataset into OUT_* (or keep it separate in your YAML).