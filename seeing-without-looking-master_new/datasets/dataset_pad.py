import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import random


class Dataset(Dataset):
    """ Loads a preprocessed dataset of input-target pairs, inherits from torch Dataset class"""

    def __init__(self, path, input_length=49, isshuffle=True):
        self.inputs = {}
        self.targets = {}
        self.input_length = input_length
        ####by jinxiaoqiang########
        self.img_labels = {}
        ###########################
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        inputs, targets, img_labels = torch.load(path)  # add by jinxiaoqiang


        self.ids = list(inputs.keys())
        # 将ids顺序打乱,保证同时训练不同类别数据
        if isshuffle:
            random.shuffle(self.ids)

        for id_ in self.ids:
            # print(inputs[id_].size())  #####固定一下inputs的大小##########
            self.inputs[id_] = inputs[id_]  # .cpu()
            self.targets[id_] = targets[id_].view(-1, 1)  # .cpu()
            self.img_labels[id_] = img_labels[id_]  # by jinxiaoqiang
        print("Loaded", path)


    def load(self, path):
        inputs, targets, img_labels = torch.load(path)
        new_ids = list(inputs.keys())
        self.ids += new_ids
        for id_ in new_ids:
            self.inputs[id_] = inputs[id_]  # .cpu()
            self.targets[id_] = targets[id_].view(-1, 1)  # .cpu()
            self.img_labels[id_] = img_labels[id_] # by jinxiaoqiang
        print("Loaded", path)

    def get_id(self, index):
        return self.ids[index]

    def __len__(self):
        return len(self.ids)


    def __getitem__(self, index):
        id_ = self.get_id(index)
        input_ = self.inputs[id_].to(self.device)
        target = self.targets[id_].to(self.device)
        img_label = self.img_labels[id_].to(self.device) # by jinxiaoqiang

        # print(input_.size())
        if input_.size()[0] > self.input_length:
            input_ = input_[:self.input_length, :] #TODO:定长
            target = target[:self.input_length]

        return input_, target, img_label


class PadCollate:
    """
    a variant of collate_fn that pads according to the longest sequence in
    a batch of sequences
    """

    def __init__(self, shuffle_rate=0, input_length=49, channel=8):
        self.shuffle_rate = shuffle_rate
        self.input_length = input_length
        self.channel = channel

    def pad_collate(self, batch):
        """
        args:
            batch - list of (tensor, label) tuples
        return:
            xs - a tensor of all examples in the batch after padding
            ys - a tensor of all labels in batch
        """
        input_tensors, target_tensors, img_label_tensors, lengths = [], [], [], []  # by jinxiaoqiang

        if random.random() < self.shuffle_rate:
            self.shuffle_batch(batch)  # shuffle the bounding boxes during training

        max_length = 0
        for i, (inpt, targt, img_label) in enumerate(batch):
            input_tensors.append(inpt)
            target_tensors.append(targt)
            img_label_tensors.append(img_label)  # by jinxiaoqiang
            lengths.append(inpt.size(0))
            if len(inpt) > max_length:
                max_length = len(inpt)

        # 如何保证扩充后的box数目一致呢？----补充一个最长的列表元素
        if max_length < self.input_length:
            max_length = self.input_length
            first_inpt = input_tensors[0]
            first_pad = first_inpt.new_zeros((max_length - len(first_inpt), self.channel))
            new_first_inpt = torch.cat((first_inpt, first_pad))
            input_tensors[0] = new_first_inpt

        padded_input = pad_sequence(input_tensors, batch_first=True)
        padded_target = pad_sequence(target_tensors, batch_first=True, padding_value=-1)  # padding tag is target = -1
        img_label_tensors = torch.tensor(img_label_tensors, device="cuda:0")
        return padded_input, padded_target, img_label_tensors, lengths  # by jinxiaoqiang

    def shuffle_batch(self, batch):
        """
        Permute the bboxes around, batch is a list of (input_tensor, target_tensor) tuples
        """
        for i, (inpt, targt, img_label) in enumerate(batch):
            seq_len = inpt.size(0)
            order = np.random.permutation(seq_len)
            batch[i] = (inpt[order, :], targt[order], img_label) #  by jinxiaoqiang

    def __call__(self, batch):
        return self.pad_collate(batch)
