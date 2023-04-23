import numpy
import torch
from torch.utils.data import Dataset
from os.path import join
import cv2
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

class DDR_DataSet(Dataset):
    def __init__(self, data_prefix, image_path, label_file, transform, device, imgsize=(224, 224)):
        self.transform = transform
        self.device = device
        self.image = []
        self.label = []
        self.image_name = []
        self.imgsize = imgsize
        self.To_Tensor = transforms.ToTensor()  # (h, w, c)---->(c, h, w)

        with open(join(data_prefix, label_file)) as handle:
            contents = handle.readlines()
            for content in tqdm(contents):
                img_name, label_id = content.strip().split(' ')
                # img = Image.open(join(data_prefix, image_path, img_name)).convert("RGB")
                # img = img.resize(self.imgsize)  # reduce memory
                # self.image.append(img)
                self.image.append(join(data_prefix, image_path, img_name))
                self.label.append(int(label_id))
                self.image_name.append(img_name)
    def __len__(self):
        return len(self.label)
    def __getitem__(self, item):
        # img = Image.open(self.image[item]).convert("RGB")
        # img = img.resize(self.imgsize)
        # img = self.image[item]
        img = cv2.imread(self.image[item])
        img = cv2.resize(img, self.imgsize)
        label = self.label[item]
        img_name = self.image_name[item]

        if self.transform:
            transformed = self.transform(image=img)
            img = self.To_Tensor(transformed["image"])  # albu, totensor
            label = torch.tensor(label)
        return img, label, img_name

def collate_fn(batch):
    img, label, img_name = [], [], []
    for item in batch:
        img.append(item[0])
        label.append(item[1])
        img_name.append(item[2])
    return torch.stack(img), torch.stack(label), img_name



if __name__=="__main__":
    data_prefix = "../data"
    img_path = "image"
    label_file = "train.txt"
    train_transform = transforms.Compose([transforms.RandomResizedCrop(size=224, scale=(0.7, 1.0)),
                                          # transforms.Resize(self.image_size, interpolation=2),
                                          transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), \
                                          transforms.ColorJitter(brightness=32. / 255., saturation=0.5, hue=0.01),
                                          transforms.ToTensor()])
    DDR_DataSet = DDR_DataSet(data_prefix, img_path, label_file, transform=train_transform, device="cpu")
    DDR_DataLoader = torch.utils.data.DataLoader(DDR_DataSet, batch_size=4, collate_fn=collate_fn)
    for i, item in enumerate(DDR_DataLoader):
        pass
