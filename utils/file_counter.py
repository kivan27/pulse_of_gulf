import os
from collections import defaultdict

dirs = os.listdir('../../datasets/Poorvids_not_annotated')
n_files = 0

for dir in dirs:
    if dir not in ['preds_high_conf', 'preds_low_conf']:
        files = os.listdir('../datasets/Poorvids_not_annotated/' + dir + '/images')
        n_files += len(files)

print(n_files)
# folder_counts = defaultdict(int)
# for f in files:
#     folder = f.split('.')[0][:-5]
#     folder_counts[folder] += 1
#
# print(dict(folder_counts))
