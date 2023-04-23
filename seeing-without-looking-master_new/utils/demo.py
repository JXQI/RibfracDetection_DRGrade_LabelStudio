# @Time     :2021/11/8 上午9:12
# @Author   : jinxiaoqiang
# @Email    :18811610296@163.com
import os

import torch
import json
from time import time
from argparse import ArgumentParser
import sys
sys.path.append("..")
# print(sys.path)
from dataset_pad_union import Dataset, PadCollate
import mmcv
from plot_headmp import plot_vit_headmap
from relationNet import ViT
import numpy as np
from matplotlib import pyplot as plt
from os.path import join

from demo.image_demo_relation_gdmask import Detector
from test_model_twoclasses_patches_feats import PatchScores
from torch.nn.utils.rnn import pad_sequence

class RelationClassifar:
    def __init__(self, image, work_dir, checkpint):
        """

        Args:
            image:
            work_dir:
            checkpint:
        """
        self.image = image
        self.image_name = os.path.basename(self.image).split('.')[0]
        self.work_dir = work_dir
        self.checkpoint = checkpint
        self.class_name = ["ma", "se", "ex", "he"]

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # Train loop
        self.model = ViT(
            image_size=7,
            patch_size=1,
            num_classes=2,
            dim=1024,
            depth=1,  # 6
            heads=1,  # 16
            mlp_dim=2048,
            dropout=0.3,
            emb_dropout=0.1,
            channels=2048
        )
        self.model.to(self.device)
        self.model.load_state_dict(torch.load(self.checkpoint))

        # attention map
        self.attention_map = "attn1_feats.pt"
        self.attention_w_map = "attn1_w_feats.pt"

    def Classifar(self, input):
        # predict
        self.model.eval()
        # feats
        input_img1 = input[0].reshape(-1, 7, 7, 2048)
        input_img1 = input_img1.permute(0, 3, 1, 2)
        # scores
        input_img2 = input[1].reshape(-1, 7, 7, 8)
        input_img2 = input_img2.permute(0, 3, 1, 2)
        # forward
        pred, pred2 = self.model.forward((input_img1, input_img2))
        # get scores
        pred = torch.softmax(pred, 1)
        _, pred_label = torch.max(pred, 1)
        print(" \n pred  = {}, score = {}".format(pred_label.item(), pred[0][1]))

    def BasisShow(self, att_map, max_attent_boxes=10, bbox_list=None):
        # 绘制注意力图和预测的结果
        max_score_list = plot_vit_headmap(att_map, k=max_attent_boxes, work_dir=self.work_dir)
        # 绘制检测结果
        boxes, labels = [], []
        for leval, max_score_index in enumerate(max_score_list):
            for index in max_score_index:
                if index == 0:
                    continue  # 第一个是cls标志
                else:
                    index -= 1
                if index < len(bbox_list):
                    box = bbox_list[index]['bbox']
                    labels.append(0)
                    boxes.append(box)
        boxes = np.array(boxes)
        print(boxes)
        print(boxes.shape)
        mmcv.imshow_det_bboxes(
            self.image, np.array(boxes), np.array(labels), show=False, class_names=self.class_name,
            out_file=join(self.work_dir, "{}_{}_{}.png").format(self.image_name, os.path.basename(att_map),
                                                                max_attent_boxes),
            text_color=(219, 100, 31),
            bbox_color=(219, 100, 31),
            thickness=5
        )

class PadCollate:
    """
    a variant of collate_fn that pads according to the longest sequence in
    a batch of sequences
    """

    def __init__(self, shuffle_rate=0):
        self.shuffle_rate = shuffle_rate

    def pad_collate(self, batch):
        """
        args:
            batch - list of (tensor, label) tuples
        return:
            xs - a tensor of all examples in the batch after padding
            ys - a tensor of all labels in batch
        """
        input1_tensors, input2_tensors = [], []  # by jinxiaoqiang
        lengths = []

        max_length = 0
        for i, (inpt1, inpt2) in enumerate(batch):
            input1_tensors.append(inpt1)
            input2_tensors.append(inpt2)


            lengths.append(inpt1.size(0))
            if len(inpt1) > max_length:
                max_length = len(inpt1)

        # 如何保证扩充后的box数目一致呢？----补充一个最长的列表元素
        # 扩充inpt1
        self.imgsize = 7
        self.channel1 = 2048
        if max_length < self.imgsize * self.imgsize:
            new_length = self.imgsize * self.imgsize
            first_inpt = input1_tensors[0]
            first_pad = first_inpt.new_zeros((new_length - len(first_inpt), self.channel1))
            new_first_inpt = torch.cat((first_inpt, first_pad))
            input1_tensors[0] = new_first_inpt
        padded_input1 = pad_sequence(input1_tensors, batch_first=True)

        # 如何保证扩充后的box数目一致呢？----补充一个最长的列表元素
        self.imgsize = 7
        self.channel2 = 8
        if max_length < self.imgsize * self.imgsize:
            new_length = self.imgsize * self.imgsize
            first_inpt = input2_tensors[0]
            first_pad = first_inpt.new_zeros((new_length - len(first_inpt), self.channel2))
            new_first_inpt = torch.cat((first_inpt, first_pad))
            input2_tensors[0] = new_first_inpt
        padded_input2 = pad_sequence(input2_tensors, batch_first=True)

        print(padded_input1.size(), padded_input2.size())
        return padded_input1, padded_input2  # by jinxiaoqiang


    def __call__(self, batch):
        return self.pad_collate(batch)

class demo_feats:
    def __init__(self, image, detect_config, detect_checkpoint,
                 classifar_checkpoint, relationNet_checkpoint,  work_dir=".", config_file=None):
        # 环境
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # 检测器的配置
        self.detect_config = detect_config
        self.detect_checkpoint = detect_checkpoint

        # patch分类的模型
        self.patch_scores = PatchScores(classifar_checkpoint, self.device)

        # 相关性网络模型
        self.relationNet_checkpoint = relationNet_checkpoint

        # 输入
        self.config_file = config_file
        self.image = image
        self.image_name = os.path.basename(image).split('.')[0]
        self.work_dir = join(work_dir, self.image_name)
        if not os.path.exists(work_dir):
            os.makedirs(work_dir)
        self.pad = PadCollate()  # pad 输入特征

        self.relation_classifar = RelationClassifar(
                                        image=image,
                                        work_dir=self.work_dir,
                                        checkpint=self.relationNet_checkpoint
        )
    def prepare_data(self):
        # 得到检测结果
        crop_imgs, bboxes, labels, scores, det_result = \
            Detector(img=self.image, config=self.detect_config, score_thr=0.01,
                     checkpoint=self.detect_checkpoint, save_path=self.work_dir, config_file=self.config_file)
        self.det_result = det_result
        # 获得patch-scores 和 特征
        inputs_feats = []  # feats
        inputs_scores = []
        for i in range(len(crop_imgs)):
            patch_score, avg_feats = self.patch_scores(crop_imgs[i])
            print("detect_box scores:{}, patch_scores:{}".format(scores[i], patch_score))
            # 得到feats
            input_ = avg_feats.view(-1)
            inputs_feats.append(input_)
            # 得到scores
            input_ = torch.cat((scores[i], labels[i], bboxes[i], patch_score))
            inputs_scores.append(input_)
        inputs_feats = torch.stack(inputs_feats)
        inputs_scores = torch.stack(inputs_scores)
        # print(input_.size())
        if inputs_feats.size()[0] > 49:
            inputs_feats = inputs_feats[:49, :]  # TODO:定长
            inputs_scores = inputs_scores[:49, :]  # TODO:定长

        print("feats:{}, scores:{}".format(inputs_feats.size(), inputs_scores.size()))

        # 输出batch
        return self.pad([(inputs_feats, inputs_scores)])


    def predict(self):
        # 得到该图像的输入
        input_ = self.prepare_data()
        # # 分类
        self.relation_classifar.Classifar(input=input_)
        # # 可视化结果
        # 不加权的结果
        attention_map = self.relation_classifar.attention_map
        self.relation_classifar.BasisShow(max_attent_boxes=5, att_map=attention_map, bbox_list=self.det_result)
        # 加权的结果
        attention_w_map = self.relation_classifar.attention_w_map
        self.relation_classifar.BasisShow(max_attent_boxes=5, att_map=attention_w_map, bbox_list=self.det_result)

if __name__=="__main__":
    image_path = "/home/victoria/HDD-8T/jinxiaoqiang/data/Eyes/DDR/DDR-dataset/DR_grading"
    dataset = "valid"
    # image_name = "007-2677-100.jpg"
    # image_name = "007-2705-100.jpg"
    # image_name = "007-2808-100.jpg"
    # image_name = "007-2501-100.jpg"
    # image_name = "007-2492-100.jpg"
    # image_name = "007-2600-100.jpg"
    image_name = "007-2621-100.jpg"
    image = join(image_path, dataset, image_name)

    # 检测器配置
    detect_path = "/home/victoria/HDD-8T/jinxiaoqiang/TOV_mmdetection"
    detect_config = join(detect_path, "configs2/TinyPerson/base/mask_rcnn_r50_fpn_2x_DDRMa_ImageCls_Albu.py")
    detect_checkpoint = join(detect_path, "../work_dirs/mask_rcnn_r50_fpn_2x_DDRMa_Albu/latest.pth")
    # 是否获得ground-truth
    # config_file = None
    config_file = join(detect_path, "configs2/_base_/datasets/TinyPerson/DDR_ImgCls.py")

    classifar_path = "/home/victoria/HDD-8T/jinxiaoqiang/DRClassifiar"
    classifar_config = join(classifar_path, "configs/resnet50_twoclasses_patches.py")
    classifar_checkpoint = join(classifar_path, "../DRClassifiar_logs/resnet50_twoclasses_patches/best_model.pt")

    relationNet_checkpoint = "/home/victoria/HDD-8T/jinxiaoqiang/seeing-without-looking-master/" \
                             "log/maskrcnn_cls_patchfeats_union4/best_model.pt"

    demo_handle = demo_feats(image=image, detect_config=detect_config, detect_checkpoint=detect_checkpoint,
                              classifar_checkpoint=classifar_checkpoint, relationNet_checkpoint=relationNet_checkpoint,
                             config_file=config_file)
    demo_handle.predict()

