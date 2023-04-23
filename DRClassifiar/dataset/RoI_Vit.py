import mmcv
import torch
from torch.utils.data import Dataset, WeightedRandomSampler, DataLoader
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import random
import h5py
import cv2
from collections import defaultdict

class Vit_Dataset(Dataset):
    """ Loads a preprocessed dataset of input-target pairs, inherits from torch Dataset class"""

    def __init__(self, path, device):
        self.dataset = h5py.File(path, "r")
        self.device = device
        self.ids = list(self.dataset["roi_features"].keys())
        # 打乱顺序,防止有的图像box数目过于少而导致pad出错
        random.shuffle(self.ids)

    def __len__(self):
        return len(self.ids)

    def get_id(self, index):
        return self.ids[index]

    def get_item(self, image_name):
        roi_features = self.dataset["roi_features"][image_name][()]  # (100, 256, 1, 1)
        imagelabel = self.dataset["label"][image_name][()]
        features = torch.tensor(roi_features, dtype=torch.float32)
        features = features.reshape(-1, 128)  # (100, 256)
        imagelabel = torch.tensor(imagelabel)
        return features, imagelabel, image_name

    def __getitem__(self, index):
        id_ = self.get_id(index)
        roi_features = self.dataset["roi_features"][id_][()]  # (100, 2048, 1, 1)
        imagelabel = self.dataset["label"][id_][()]
        features = torch.tensor(roi_features, dtype=torch.float32)
        # print(features.size())
        return features, torch.tensor(imagelabel), id_

    def get_index(self, image_name):
        """
        根据图像名字获取在数据集中的位置次序
        Args:
            image_name:

        Returns:

        """
        return self.ids.index(image_name)

    def get_features(self, index):
        """
        获取特征图
        Args:
            level:

        Returns:

        """
        id_ = self.get_id(index)
        layer_features = self.dataset["features_layer2"][id_][()]  # (100, 256, 1, 1)
        imagelabel = self.dataset["label"][id_][()]
        return layer_features, imagelabel

class PadCollate:
    """
    a variant of collate_fn that pads according to the longest sequence in
    a batch of sequences
    """

    def __init__(self, shuffle_rate=0, imgsize=1, channel=1):
        self.shuffle_rate = shuffle_rate
        self.imgsize = imgsize
        self.channel = channel

    def pad_collate(self, batch):
        """
        args:
            batch - list of (tensor, label) tuples
        return:
            xs - a tensor of all examples in the batch after padding
            ys - a tensor of all labels in batch
        """
        input_tensors = []
        labels = []
        img_metas = []

        if random.random() < self.shuffle_rate:
            self.shuffle_batch(batch)  # shuffle the bounding boxes during training

        max_length = 0
        for i, (inpt, label, img_meta) in enumerate(batch):
            input_tensors.append(inpt)
            labels.append(label)
            img_metas.append(img_meta)
            if len(inpt) > max_length:
                max_length = len(inpt)
        # 如何保证扩充后的box数目一致呢？----补充一个最长的列表元素
        if max_length < self.imgsize * self.imgsize:
            max_length = self.imgsize * self.imgsize
            first_inpt = input_tensors[0]
            first_pad = first_inpt.new_zeros((max_length-len(first_inpt), self.channel, 1, 1))
            new_first_inpt = torch.cat((first_inpt, first_pad))
            input_tensors[0] = new_first_inpt
        # print(input_tensors[0].size())
        padded_input = pad_sequence(input_tensors, batch_first=True)
        # 转换为图像格式
        padded_input = padded_input.reshape(-1, self.imgsize, self.imgsize, self.channel)
        padded_input = padded_input.permute(0, 3, 1, 2).cuda()
        labels = torch.tensor(labels)
        return padded_input, labels, img_metas

    def shuffle_batch(self, batch):
        """
        Permute the bboxes around, batch is a list of (input_tensor, target_tensor) tuples
        """
        for i, (inpt, label, img_metas) in enumerate(batch):
            seq_len = inpt.size(0)
            order = np.random.permutation(seq_len)
            batch[i] = (inpt[order, :], label, img_metas)

    def __call__(self, batch):
        return self.pad_collate(batch)

def featuremap_show(feat):
    cv2.imshow(winname="featmap", mat=feat)


if __name__=="__main__":
    path = "/media/victoria/9c3e912e-22e1-476a-ad55-181dbde9d785/jinxiaoqiang/Mura/all_DDR-dataset/feats/test_layercam_layer2feature_dataset.h5"
    train_dataset = Dataset(path=path)
    layer_feature, imagelabel = train_dataset.get_features(0)
    print(type(layer_feature))
    featuremap_show(layer_feature)

    # val_params = {"batch_size": 1024,
    #               "collate_fn": PadCollate()}
    # dataloader = DataLoader(train_dataset, **val_params)
    # for i, data in enumerate(dataloader):
    #     input_tensor, _, _ = data
    #     print(input_tensor.size())
