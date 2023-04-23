import os
from os.path import join
import shutil

data_dir = '../原始数据/data_left'
hasDownedData = '../原始数据/hasDownData_left'
needLabelData = "../原始数据/hasDownData_left_Angio(1)"
if os.path.exists(hasDownedData):
    shutil.rmtree(hasDownedData)
os.mkdir(hasDownedData)
if os.path.exists(needLabelData):
    shutil.rmtree(needLabelData)
os.mkdir(needLabelData)

for sub_dir in os.listdir(data_dir):
    imageList = os.listdir(join(data_dir, sub_dir)) if sub_dir.isdigit() else []
    if len(imageList) == 0:
        continue
    os.makedirs(join(hasDownedData, sub_dir), exist_ok=True)
    for item in imageList:
        new_name = str(sub_dir) + item if item[0] == '_' else item
        shutil.copy(join(data_dir, sub_dir, item), join(hasDownedData, sub_dir, new_name))
        if 'Angio (1)' in new_name:
            shutil.copy(join(data_dir, sub_dir, item), join(needLabelData, new_name))
# mid 300 120 205
# left 1649 316 948
print(len(os.listdir(data_dir)), len(os.listdir(hasDownedData)), len(os.listdir(needLabelData)))
