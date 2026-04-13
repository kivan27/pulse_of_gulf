import os
import shutil


def create_folder_if_not_exists(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"Folder '{folder_path}' created.")
    else:
        print(f"Folder '{folder_path}' already exists.")

basepath = '../datasets/Poorvids_not_annotated'
dirs = os.listdir(basepath)

for dir in dirs:
    if dir not in ['preds_high_conf', 'preds_low_conf']:
        create_folder_if_not_exists(basepath + '/' + dir + '/preds_low_conf')
        create_folder_if_not_exists(basepath + '/' + dir + '/preds_high_conf')

for file in os.listdir(basepath + '/preds_low_conf'):
    f, _ = file.split('.')
    for dir in dirs:
        if dir in f:
            shutil.copy(basepath + '/preds_low_conf/' + file,
                        basepath + '/' + dir + '/preds_low_conf/' + file)



for file in os.listdir(basepath + '/preds_high_conf'):
    f, _ = file.split('.')
    for dir in dirs:
        if dir in f:
            shutil.copy(basepath + '/preds_high_conf/' + file,
                        basepath + '/' + dir + '/preds_high_conf/' + file)