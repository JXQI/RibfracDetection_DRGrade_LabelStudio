import os

import cv2
import numpy as np


from mmdet.datasets.cocofmt_segment import CocoFmtSegmentDataset
from mmdet.datasets.cocofmt import CocoFmtDataset
import mmcv
from pycocotools.cocoeval import COCOeval as _COCOeval
from tqdm import tqdm
COCOeval = _COCOeval
import h5py

class Patches:
    def __init__(self, pos_anno, pos_img_path, neg_anno, neg_img_path, normal_image, result_files, test_pipeline, patch_size, output_file):
        '''
        从带有病灶的数据集中将ground truth当作positive,将正常图像中误检测为病灶视作负样本
        :param pos_anno: 带病灶的标注集，coco格式的json文件
        :param pos_img_path: 带病灶图像的路径
        :param neg_anno: 正常图像的标注集，coco格式的json文件
        :param neg_img_path: 正常图像的路径, normal_image: 正常图像名称，txt文件
        :param result_files: 正常图像检测到的病灶，检测器的输出json文件
        :param test_pipeline: 检测的test_pipeline，为了调用coco数据集格式
        :param patch_size: 需要裁剪的patch大小
        :param output_file: 输出数据集名称
        '''
        self.pos_anno = pos_anno
        self.pos_img_path = pos_img_path
        self.neg_anno = neg_anno
        self.neg_img_path = neg_img_path
        self.normal_image = normal_image
        self.result_files = result_files
        self.test_pipeline = test_pipeline
        self.patch_size = patch_size

        self.neg_count = 0
        self.pos_count = 0

        dataset_feats = h5py.File(output_file, "w")
        self.patchs_group = dataset_feats.create_group("patchs")
        self.labels_group = dataset_feats.create_group("labels")

    def get_positive_patch(self):
        dataset = CocoFmtSegmentDataset(self.pos_anno, pipeline=self.test_pipeline)
        cocoGt = dataset.coco

        for imgid in tqdm(cocoGt.getImgIds()):
            imgname = cocoGt.dataset["images"][imgid]["file_name"]
            H, W = cocoGt.dataset["images"][imgid]["height"], cocoGt.dataset["images"][imgid]["width"]
            anns_Ids = cocoGt.getAnnIds(imgIds=imgid)
            anns = cocoGt.loadAnns(anns_Ids)
            patchs = []
            gt_boxes = []
            for ann in anns:
                x, y, w, h = ann['bbox']
                gt_boxes.append([x, y, x+w, y+h])
                xcenter = x + w/2
                ycenter = y + h/2
                x1 = max(0, xcenter-self.patch_size/2)
                x2 = min(W, xcenter+self.patch_size/2)
                y1 = max(0, ycenter-self.patch_size/2)
                y2 = min(H, ycenter+self.patch_size/2)
                patchs.append([x1, y1, x2, y2])

            patchs = np.array(patchs)
            img = mmcv.imread(os.path.join(self.pos_img_path, imgname))
            patch_imgs = mmcv.imcrop(img, patchs)

            # mmcv.imshow_det_bboxes(os.path.join(path, imgname), np.array(gt_boxes),
            #                        np.zeros((len(gt_boxes))), win_name="gt")
            # mmcv.imshow_bboxes(os.path.join(path, imgname), patchs, win_name="patch")
            # mmcv.imshow(patch_imgs[0], win_name="crop")
            # cv2.waitKey()

            self.pos_count += len(patch_imgs)
            for i in range(len(patch_imgs)):
                self.patchs_group[imgname+'_'+str(i)] = patch_imgs[i]
                self.labels_group[imgname+'_'+str(i)] = 1
        print(self.pos_count)

    # 从正常图像中随机crop patchs作为负样本
    def get_negative_patch(self):
        # 加载txt文件,筛选正常图像
        with open(self.normal_image) as handle:
            content = handle.readlines()
        self.normal_image_name = []
        for item in content:
            image_name, label = item.strip().split(' ')
            if label == '0':
                self.normal_image_name.append(image_name)
        ############
        dataset = CocoFmtSegmentDataset(self.neg_anno, pipeline=test_pipeline)
        cocoGt = dataset.coco
        cocoDt = cocoGt.loadRes(self.result_files)

        self.neg_count = 0
        for imgid in tqdm(cocoGt.getImgIds()):
            imgname = cocoGt.dataset["images"][imgid]["file_name"]
            if imgname.split('/')[-1] in self.normal_image_name:
                H, W = cocoGt.dataset["images"][imgid]["height"], cocoGt.dataset["images"][imgid]["width"]
                anns_Ids = cocoDt.getAnnIds(imgIds=imgid)
                anns = cocoDt.loadAnns(anns_Ids)

                patchs = []
                gt_boxes = []
                for ann in anns:
                    x, y, w, h = ann['bbox']
                    if ann['score'] < 0.3:
                        continue
                    gt_boxes.append([x, y, x+w, y+h])
                    xcenter = x + w/2
                    ycenter = y + h/2
                    x1 = max(0, xcenter-self.patch_size/2)
                    x2 = min(W, xcenter+self.patch_size/2)
                    y1 = max(0, ycenter-self.patch_size/2)
                    y2 = min(H, ycenter+self.patch_size/2)
                    assert x2 > x1 and y2 > y1
                    patchs.append([x1, y1, x2, y2])
                patchs = np.array(patchs)
                if len(patchs) == 0:
                    continue  # 可能出现没有检测结果的情况，跳过
                img = mmcv.imread(os.path.join(self.neg_img_path, imgname))
                patch_imgs = mmcv.imcrop(img, patchs)

                # mmcv.imshow_det_bboxes(os.path.join(self.neg_img_path, imgname), np.array(gt_boxes),
                #                        np.zeros((len(gt_boxes))), win_name="gt")
                # mmcv.imshow_bboxes(os.path.join(self.neg_img_path, imgname), patchs, win_name="patch")
                # mmcv.imshow(patch_imgs[0], win_name="crop")
                # cv2.waitKey()

                self.neg_count += len(patch_imgs)
                for i in range(len(patch_imgs)):
                    self.patchs_group[imgname+'_'+str(i)] = patch_imgs[i]
                    self.labels_group[imgname+'_'+str(i)] = 0
        print(self.neg_count)

    def __call__(self, *args, **kwargs):
        self.get_positive_patch()
        self.get_negative_patch()
        print("positive patches: {}, negitive patches: {}".format(self.pos_count, self.neg_count))




if __name__=="__main__":
    img_norm_cfg = dict(
        mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
    test_pipeline = [
        dict(type='LoadImageFromFile'),
        dict(
            type='MultiScaleFlipAug',
            scale_factor=[1.0],

            flip=False,
            transforms=[
                dict(type='Resize', keep_ratio=True),
                dict(type='RandomFlip'),
                dict(type='Normalize', **img_norm_cfg),
                dict(type='Pad', size_divisor=32),
                dict(type='ImageToTensor', keys=['img']),
                dict(type='Collect', keys=['img']),
            ])
    ]
    # IDRID数据集
    # anno = "/Users/jinxiaoqiang/Desktop/TOV_mmdetection/data/tiny_set/instances_MA_test2017.json"
    # path = "/Users/jinxiaoqiang/jinxiaoqiang/DATA/eyes/IDRID/A. Segmentation/1. Original Images/b. Testing Set"
    # result_files = "work_dirs/mask_rcnn_r50_fpn_2x_Ma/detection_results.bbox.json"
    #
    # neg_anno = "work_dirs/mask_rcnn_r50_fpn_2x_Ma/train_sub01_coco.json"
    # neg_img_path = "work_dirs/mask_rcnn_r50_fpn_2x_Ma/"
    # neg_result_files = "work_dirs/mask_rcnn_r50_fpn_2x_Ma/mask_rcnn_ImageCls_trainset_results.bbox.json"

    anno = "/HDD-8T/jinxiaoqiang/TOV_mmdetection/data/DDR_ALL/voc07_val.json"
    path = "/HDD-8T/jinxiaoqiang/TOV_mmdetection/data/DDR_ALL/"

    neg_anno = "/HDD-8T/jinxiaoqiang/TOV_mmdetection/data/DDR_CLS/valid_coco.json"
    normal_image = "/HDD-8T/jinxiaoqiang/TOV_mmdetection/data/DDR_CLS/valid_sub01.txt"
    neg_img_path = "/HDD-8T/jinxiaoqiang/TOV_mmdetection/data/DDR_CLS/"
    neg_result_files = "/HDD-8T/jinxiaoqiang/TOV_mmdetection/data_ImageCls/faster_rcnn_ImageCls_validset_results.bbox.json"

    get_patch = Patches(
        pos_anno=anno,
        pos_img_path=path,
        neg_anno=neg_anno,
        normal_image=normal_image,
        neg_img_path=neg_img_path,
        result_files=neg_result_files,
        patch_size=127,
        test_pipeline=test_pipeline,
        output_file="patch_dataset_valid_fastercnn.hdf5"
    )
    get_patch()

    # dataset = h5py.File('patch_dataset.hdf5', "r")
    # ids = list(dataset["patchs"].keys())
    # print(ids[0])
    # patch_img = dataset["patchs"][ids[0]][()]
    # patch_label = dataset["labels"][ids[0]][()]
    # print(patch_img.shape, type(patch_label), patch_label)
