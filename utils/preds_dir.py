import os
from distutils.dir_util import copy_tree

def create_folder_if_not_exists(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"Folder '{folder_path}' created.")
    else:
        print(f"Folder '{folder_path}' already exists.")

create_folder_if_not_exists('../../datasets/Poorvids_preds')

basepath = '../datasets/Poorvids_not_annotated'
dirs = os.listdir(basepath)
dest_path = '../../datasets/Poorvids_preds'

for dir in dirs:
    if dir not in ['preds_high_conf', 'preds_low_conf']:
        copy_tree(basepath + '/' + dir + '/preds_high_conf',
                  dest_path + '/' + dir + '/preds_high_conf')
        copy_tree(basepath + '/' + dir + '/preds_low_conf',
                  dest_path + '/' + dir + '/preds_low_conf')