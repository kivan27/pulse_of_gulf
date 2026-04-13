import os
from collections import defaultdict
import random
import shutil

def count_classes_in_txt_files(directory):
    # Dictionary to store class counts
    class_counts = defaultdict(int)
    class_files = []

    # Iterate through all files in the directory
    for filename in os.listdir(directory):
        # Process only .txt files
        if filename.endswith('.txt'):
            filepath = os.path.join(directory, filename)
            with open(filepath, 'r') as file:
                for line in file:
                    # Split line by whitespace and get the first item as class
                    class_id = int(line.split()[0])
                    # Increment count for the class
                    class_counts[class_id] += 1
                    if class_id == 6:
                        class_files.append(filepath)

    return dict(class_counts), class_files

def copy_files(files):
    for file in files:
        filename = file.split('/')[-1]
        # print(filename.split('.')[0])
        shutil.copy(file, '../../datasets/20250114/train/labels/{}'.format(filename))
        shutil.copy('../../datasets/20240507_19/train/images/{}.jpg'.format(filename.split('.')[0]),
                    '../../datasets/20250114/train/images/{}.jpg'.format(filename.split('.')[0]))


# Example usage
directory_path = '../../datasets/20240507_19/train/labels'
class_counts, class_files = count_classes_in_txt_files(directory_path)
print("Class counts across all files:", class_counts)
# print(set(class_files))
print(len(set(class_files)))

random_files = random.sample(set(class_files), 167)
# print(random_files)
# print(len(random_files))

copy_files(random_files)
# print(len(os.listdir(directory_path)))
