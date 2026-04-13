import os
import shutil

# paths
src_images_dir = "../datasets/20240507_19/train/images"
src_labels_dir = "../datasets/20240507_19/train/labels"
dst_images_dir = "../datasets/20250617/train/images"
dst_labels_dir = "../datasets/20250617/train/labels"

# make sure destination label folder exists
os.makedirs(dst_labels_dir, exist_ok=True)

# get set of already-present image basenames in dest (without extension)
dst_basenames = {os.path.splitext(f)[0] for f in os.listdir(dst_images_dir)}

copied = 0

for img_name in os.listdir(src_images_dir):
    base, ext = os.path.splitext(img_name)
    if base in dst_basenames:
        continue  # already copied

    # only consider image files
    if ext.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
        continue

    # corresponding label file
    lbl_path = os.path.join(src_labels_dir, base + ".txt")
    if not os.path.isfile(lbl_path):
        continue  # no annotation, skip

    # check if any annotation line has class 1 or 7
    with open(lbl_path, "r") as f:
        lines = f.readlines()

    wants_copy = False
    for line in lines:
        cls = line.strip().split()[0]
        if cls in {"1", "7"}:
            wants_copy = True
            break

    if wants_copy:
        # copy image
        shutil.copy2(
            os.path.join(src_images_dir, img_name),
            os.path.join(dst_images_dir, img_name)
        )
        # copy label
        shutil.copy2(
            lbl_path,
            os.path.join(dst_labels_dir, base + ".txt")
        )
        copied += 1

print(f"Copied {copied} image+label pairs for classes 1 & 7.")