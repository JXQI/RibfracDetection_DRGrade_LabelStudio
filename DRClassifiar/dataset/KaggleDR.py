import os

import numpy
import torch
from torch.utils.data import Dataset
from os.path import join
import cv2
import pandas as pd
from torchvision import transforms
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2


class KaggleDR_DataSet(Dataset):
    def __init__(self, data_prefix, image_path, label_file, transform):
        self.transform = transform
        self.data_prefix = data_prefix
        self.image_path = image_path
        self.data = pd.read_csv(join(data_prefix, label_file))
        # print(self.data)
        self.images = self.data["image"].tolist()
        self.labels = self.data["level"].tolist()
        # print(len(self.labels), len(self.images))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, item):
        image_name, label = self.images[item], self.labels[item]
        image_file = os.path.join(self.data_prefix, self.image_path, image_name+'.jpeg')
        # print(image_file, label)
        img = cv2.imread(image_file)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            transformed = self.transform(image=img)
            img = transformed["image"]  # albu, totensor
            label = torch.tensor(int(label))
        return img, label, image_name

def collate_fn(batch):
    img, label, img_name = [], [], []
    for item in batch:
        img.append(item[0])
        label.append(item[1])
        img_name.append(item[2])
    return torch.stack(img), torch.stack(label), img_name



if __name__=="__main__":
    data_prefix = "/HDD-8T/jinxiaoqiang/data/Eyes/DR_Kaggle/DataSet/kaggle2015_DR"
    img_path = "train_resized_1024"
    label_file = "trainLabels.csv"

    val_transfomer = A.Compose([
            A.Resize(224, 224),
            A.Normalize(),
            ToTensorV2(),
        ])
    DDR_DataSet = KaggleDR_DataSet(data_prefix, img_path, label_file, val_transfomer)
    # DDR_DataLoader = torch.utils.data.DataLoader(DDR_DataSet, batch_size=4, collate_fn=collate_fn)
    # for i, item in enumerate(DDR_DataLoader):
    #     print(item[0].size(), item[1], item[2])
