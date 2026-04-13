import os
from collections import defaultdict
import numpy as np


def count_classes_in_txt_files(directory):
    # Dictionary to store class counts
    class_counts = defaultdict(int)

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

    return dict(class_counts)


# Example usage
directory_path = '../../datasets/20240507_19/train/labels'
class_counts = count_classes_in_txt_files(directory_path)
# directory_path = '../../datasets/20250114/val/labels'
# class_counts_val = count_classes_in_txt_files(directory_path)
print("Class counts across all files:", class_counts)
# print("Class counts across all files:", class_counts_val)
