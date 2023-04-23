import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import random


class Dataset(Dataset):
    """ Loads a preprocessed dataset of input-target pairs, inherits from torch Dataset class"""

    def __init__(self, path, path2, input_length=49, isshuffle=True):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # print("----{}".format(input_length))
        # 得到path数据
        self.inputs1 = {}
        self.targets1 = {}
        self.input_length = input_length
        ####by jinxiaoqiang########
        self.img_labels1 = {}
        ###########################
        inputs1, targets1, img_labels1 = torch.load(path)  # add by jinxiaoqiang

        # 得到path2
        self.inputs2 = {}
        self.targets2 = {}
        ###########################
        inputs2, targets2, img_labels2 = torch.load(path2)  # add by jinxiaoqiang



        self.ids1 = list(inputs1.keys())
        # 将ids顺序打乱,保证同时训练不同类别数据
        if isshuffle:
            random.shuffle(self.ids1)

        for id_ in self.ids1:
            # print(inputs[id_].size())  #####固定一下inputs的大小##########
            self.inputs1[id_] = inputs1[id_]  # .cpu()
            self.targets1[id_] = targets1[id_].view(-1, 1)  # .cpu()
            self.inputs2[id_] = inputs2[id_]  # .cpu()
            self.targets2[id_] = targets2[id_].view(-1, 1)  # .cpu()
            self.img_labels1[id_] = img_labels1[id_]  # by jinxiaoqiang

        # print(inputs1.keys())
        # print(inputs2.keys())
        print("Loaded {} and {}".format(path, path2))


    def get_id(self, index):
        return self.ids1[index]

    def __len__(self):
        return len(self.ids1)


    def __getitem__(self, index):
        id_ = self.get_id(index)
        input1_ = self.inputs1[id_].to(self.device)
        target1 = self.targets1[id_].to(self.device)

        input2_ = self.inputs2[id_].to(self.device)
        target2 = self.targets2[id_].to(self.device)

        img_label = self.img_labels1[id_].to(self.device) # by jinxiaoqiang

        # print(input_.size())
        if input1_.size()[0] > self.input_length:
            input1_ = input1_[:self.input_length, :] #TODO:定长
            target1 = target1[:self.input_length]
            input2_ = input2_[:self.input_length, :]  # TODO:定长
            target2 = target2[:self.input_length]

        return input1_, target1, input2_, target2, img_label


class PadCollate:
    """
    a variant of collate_fn that pads according to the longest sequence in
    a batch of sequences
    """

    def __init__(self, shuffle_rate=0, input_length=49, channel1=2048, channel2=8):
        self.shuffle_rate = shuffle_rate
        self.input_length = input_length
        self.channel1 = channel1
        self.channel2 = channel2

    def pad_collate(self, batch):
        """
        args:
            batch - list of (tensor, label) tuples
        return:
            xs - a tensor of all examples in the batch after padding
            ys - a tensor of all labels in batch
        """
        input1_tensors, input2_tensors, img_label_tensors = [], [], []  # by jinxiaoqiang
        lengths = []

        max_length = 0
        for i, (inpt1, targt1, inpt2, targt2, img_label) in enumerate(batch):
            input1_tensors.append(inpt1)
            input2_tensors.append(inpt2)
            img_label_tensors.append(img_label)  # by jinxiaoqiang

            lengths.append(inpt1.size(0))
            if len(inpt1) > max_length:
                max_length = len(inpt1)

        # 如何保证扩充后的box数目一致呢？----补充一个最长的列表元素
        if max_length < self.input_length:
            new_length = self.input_length
            first_inpt = input1_tensors[0]
            first_pad = first_inpt.new_zeros((new_length - len(first_inpt), self.channel1))
            new_first_inpt = torch.cat((first_inpt, first_pad))
            input1_tensors[0] = new_first_inpt
        padded_input1 = pad_sequence(input1_tensors, batch_first=True)

        # 如何保证扩充后的box数目一致呢？----补充一个最长的列表元素
        if max_length < self.input_length:
            new_length = self.input_length
            first_inpt = input2_tensors[0]
            first_pad = first_inpt.new_zeros((new_length - len(first_inpt), self.channel2))
            new_first_inpt = torch.cat((first_inpt, first_pad))
            input2_tensors[0] = new_first_inpt
        padded_input2 = pad_sequence(input2_tensors, batch_first=True)


        img_label_tensors = torch.tensor(img_label_tensors, device="cuda:0")
        return (padded_input1, padded_input2), img_label_tensors  # by jinxiaoqiang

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

if __name__=="__main__":
    dataset = "valid_sub01_coco"
    dataset = Dataset("./data/preprocessed/preprocessed_{}_maskrcnnpatchesfeats.pt".format(dataset),
                      "./data/preprocessed/preprocessed_{}_maskrcnnpatchscores.pt".format(dataset))
    imgid = dataset.get_id(1181)
    print(1181, imgid)