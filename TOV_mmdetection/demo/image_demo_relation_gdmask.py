import asyncio
import json
import os
from argparse import ArgumentParser

from mmdet.apis import (async_inference_detector, inference_detector,
                        init_detector, show_result_pyplot)
import torch
from os.path import join
from mmdet.core.utils import mask2ndarray
from mmdet.core.visualization import imshow_det_bboxes
from mmdet.datasets.builder import build_dataset
import mmcv
from mmcv import Config, DictAction
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
import skimage.io as io

def retrieve_data_cfg(config_path, skip_type, cfg_options):
    cfg = Config.fromfile(config_path)
    if cfg_options is not None:
        cfg.merge_from_dict(cfg_options)
    # import modules from string list.
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])
    train_data_cfg = cfg.data.train
    train_data_cfg['pipeline'] = [
        x for x in train_data_cfg.pipeline if x['type'] not in skip_type
    ]
    val_data_cfg = cfg.data.val
    val_data_cfg['pipeline'] = [
        x for x in val_data_cfg.pipeline if x['type'] not in skip_type
    ]
    test_data_cfg = cfg.data.test
    test_data_cfg['pipeline'] = [
        x for x in test_data_cfg.pipeline if x['type'] not in skip_type
    ]

    return cfg

def browse_data(image_name, save_path, config_file):
    # 保存GroudTruth
    cfg = retrieve_data_cfg(config_file, skip_type=['DefaultFormatBundle', 'Normalize', 'Collect'], cfg_options=None)
    # 这里很遗憾检测和分类数据集有交叉
    print("waiting for finding the ground-truth")
    for dataset in [cfg.data.train, cfg.data.val, cfg.data.test]:
        ann_file = dataset['ann_file']
        img_prefix = dataset['img_prefix']
        # image_name --> image_id
        with open(ann_file + '_dict') as handles:
            context = json.load(handles)
        if image_name + '.jpg' in context.keys():
            img_id = context[image_name + '.jpg']
            print(img_id, image_name)
            coco = COCO(ann_file)
            img = coco.loadImgs(img_id)[0]
            I = io.imread('%s/%s' % (img_prefix, img['file_name']))
            # 加载和可视化instance标注信息
            catIds = []
            for ann in coco.dataset['annotations']:
                if ann['image_id'] == img_id:
                    catIds.append(ann['category_id'])
            plt.imshow(I)
            plt.axis('off')
            annIds = coco.getAnnIds(imgIds=img['id'], catIds=catIds, iscrowd=None)
            anns = coco.loadAnns(annIds)
            coco.showAnns(anns)
            plt.savefig(join(save_path, image_name + "_groundtruth.png"))
            return
coco_categories = [0, 1]
def to_one_hot(category_id, num_labels=2):
    """ Returns a one-hot encoded list for category_id (1-90) out of 80 classes
    First convert the category_id into the corresponding index (0-79), then create vector

    Args:
        cat_id: category_id of the class
        num_labels: number of categories (default: 80)
    Returns
        list
    """
    index = coco_categories.index(category_id)
    return [0 if i != index else 1 for i in range(num_labels)]

def Crop(img, boxes):
    img_crop = mmcv.imcrop(img, boxes)
    return img_crop

# 对返回结果进行排序
# crop_img用于提取patch得分和特征，bboxes, labels, scores用于获得空间特征
def get_result(result, image_name):
    bbox_result, segm_result = result
    bboxes = np.vstack(bbox_result)
    labels = [
        np.full(bbox.shape[0], i, dtype=np.int32)
        for i, bbox in enumerate(bbox_result)
    ]
    labels = np.concatenate(labels)
    # 根据置信度排序
    dets = []
    for i in range(len(bboxes)):
        tmp = defaultdict()
        tmp["image_id"] = image_name
        tmp["bbox"] = bboxes[i][:4]
        tmp["score"] = bboxes[i][4]
        tmp["category_id"] = labels[i]
        dets.append(tmp)
        # sort detections by confidence score
    dets.sort(key=lambda det: det["score"], reverse=True)

    # 封装成输入格式
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    image = mmcv.imread(image_name)
    H, W, _ = image.shape
    crops_list = []

    bboxes = []
    labels = []
    scores = []
    for det in dets:
        score = torch.tensor([det["score"]], dtype=torch.float, device=device)
        label = torch.tensor(to_one_hot(det["category_id"]), dtype=torch.float, device=device)
        x1, y1, x2, y2 = det["bbox"]

        x, y = x1, y1
        w, h = x2 - x1, y2 - y1
        xcenter = x + w // 2
        ycenter = y - h // 2

        crop_size = 128
        crop_x1 = max(0, xcenter - crop_size / 2)
        crop_x2 = min(W, xcenter + crop_size / 2)
        crop_y1 = max(0, ycenter - crop_size / 2)
        crop_y2 = min(H, ycenter + crop_size / 2)
        crop_box = np.array([crop_x1, crop_y1, crop_x2, crop_y2])
        crops_list.append(crop_box)

        bbox = [x / W, y / H, w / W, h / H]  # TODO: experiment different bbox parameterizations
        bbox = torch.tensor(bbox, dtype=torch.float, device=device)
        bboxes.append(bbox)
        labels.append(label)
        scores.append(score)
    crop_imgs = Crop(image, np.array(crops_list))
    print("\n")
    print(len(scores), len(labels), len(bboxes), len(crop_imgs))
    return crop_imgs, bboxes, labels, scores, dets

def Detector(img, config, checkpoint, save_path, config_file=None, score_thr=0.01, device='cuda:0'):
    """

    Args:
        img:
        config:
        checkpoint:
        save_path: 检测结果保存路径
        image_txt: img的图像级别标签
        score_thr:

    Returns:

    """
    model = init_detector(config, checkpoint, device=device)
    # test a single image
    image_name = os.path.basename(img).split('.')[0]
    result = inference_detector(model, img)
    show_result_pyplot(model, img, result, score_thr=score_thr,
                       font_size=0.1,
                       out_file=join(save_path, image_name+"_detect.png"))
    # 生成ground truth
    if config_file is not None:
        browse_data(image_name, save_path, config_file)
    return get_result(result, img)




if __name__ == '__main__':
    img = "data/DDR_CLS/valid/007-2621-100.jpg"
    config = "./configs2/TinyPerson/base/mask_rcnn_r50_fpn_2x_DDRMa_ImageCls_Albu.py"
    checkpoint = "../work_dirs/mask_rcnn_r50_fpn_2x_DDRMa_Albu/latest.pth"
    save_path = "./demo"

    config_file = "configs2/_base_/datasets/TinyPerson/DDR_ImgCls.py"

    Detector(img=img, config=config, checkpoint=checkpoint, save_path=save_path, config_file=config_file)
