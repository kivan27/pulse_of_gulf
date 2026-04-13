import os
import shutil
import random

def copy_files(files, val_files, source_path):
    for file in files:
        filename = file.split('/')[-1]
        # print(filename.split('.')[0])
        shutil.copy(file, '../../datasets/20250114/train/labels/{}'.format(filename))
        shutil.copy('{}/images/{}.jpg'.format(source_path, filename.split('.')[0]),
                    '../../datasets/20250114/train/images/{}.jpg'.format(filename.split('.')[0]))

    for file in val_files:
        filename = file.split('/')[-1]
        # print(filename.split('.')[0])
        shutil.copy(file, '../../datasets/20250114/val/labels/{}'.format(filename))
        shutil.copy('{}/images/{}.jpg'.format(source_path, filename.split('.')[0]),
                    '../../datasets/20250114/val/images/{}.jpg'.format(filename.split('.')[0]))



source_path = '../../datasets/Height_Comparison/30m/PHASPP_SUR/20240901 (4)'
random.seed(42)

class_files = os.listdir('{}/labels'.format(source_path))
full_paths = [os.path.join(source_path, './labels/', filename) for filename in class_files]

print(len(full_paths))

split_size = int(0.8 * len(full_paths))
files = random.sample(full_paths, split_size)
val_files = [file for file in full_paths if file not in files]

print(len(files))
print(len(val_files))

copy_files(files, val_files, source_path)