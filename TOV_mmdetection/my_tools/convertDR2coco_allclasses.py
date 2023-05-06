import datetime
import json
import os
from os.path import join
import re
import fnmatch
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import mmcv
from pycococreatortools import pycococreatortools
from skimage.measure import label
from skimage.color import label2rgb
from tqdm import tqdm
import argparse
from multiprocessing import Pool

'''
单个病灶的mask标注转换为coco格式的标注
'''

INFO = {
    "description": "Leaf Dataset",
    "url": "https://github.com/waspinator/pycococreator",
    "version": "0.1.0",
    "year": 2017,
    "contributor": "Francis_Liu",
    "date_created": datetime.datetime.utcnow().isoformat(' ')
}

LICENSES = [
    {
        "id": 1,
        "name": "Attribution-NonCommercial-ShareAlike License",
        "url": "http://creativecommons.org/licenses/by-nc-sa/2.0/"
    }
]

# 根据自己的需要添加种类
CATEGORIES = [
    {
        'id': 0,
        'name': 'MA',
        'supercategory': 'MA',
    },
    {
        'id': 1,
        'name': 'HE',
        'supercategory': 'HE',
    },
    {
        'id': 2,
        'name': 'EX',
        'supercategory': 'EX',
    },
    {
        'id': 3,
        'name': 'SE',
        'supercategory': 'SE',
    }
]
# def rgb2masks(lbl, lbl_id, out_dir):
#     h, w = lbl.shape[:2]
#     leaf_dict = {}
#     idx = 0
#     white_mask = np.ones((h, w, 3), dtype=np.uint8) * 255
#     for i in range(h):
#         for j in range(w):
#             if tuple(lbl[i][j]) in leaf_dict or tuple(lbl[i][j]) == (0, 0, 0):
#                 continue
#             leaf_dict[tuple(lbl[i][j])] = idx
#             mask = (lbl == lbl[i][j]).all(-1)
#             leaf = np.where(mask[..., None], white_mask, 0)
#             # print(out_dir, lbl_id, idx)
#             mask_name = join(out_dir,  lbl_id.split('.')[0] + "_" + str(idx) + '.png')
#             print(mask_name)
#             cv2.imwrite(mask_name, leaf)
#             idx += 1

def label2masks(lbl, lbl_id, out_dir):
    """
    将label标记过的图像转化为binary mask
    :param lbl:
    :param lbl_id:
    :param out_dir:
    :return:
    """
    h, w = lbl.shape[:2]
    leaf_dict = {}
    idx = 0
    white_mask = np.ones((h, w), dtype=np.uint8) * 255
    for i in range(h):
        for j in range(w):
            if lbl[i][j] in leaf_dict or lbl[i][j] == 0:
                continue
            leaf_dict[lbl[i][j]] = idx
            mask = lbl == lbl[i][j]
            leaf = np.where(mask, white_mask, 0)
            mask_name = join(out_dir, lbl_id.split('.')[0] + "_" + str(idx) + '.png')
            print(mask_name)
            cv2.imwrite(mask_name, leaf)
            idx += 1

# 为了多线程方便调用，将输入改成一个元组
def binary2rgb(anno_dir_outdir):
    anno_dir, outdir = anno_dir_outdir
    image_list = [i for i in os.listdir(anno_dir) if i.endswith(".tif")]
    for image_name in image_list:
        image = np.asarray(Image.open(join(anno_dir, image_name))).astype(np.uint8)
        # print(np.unique(image))
        image_name = anno_dir.split('/')[-1]+'_'+image_name
        print(image_name)
        label_image = label(image)
        label2masks(label_image, image_name, outdir)


def filter_for_jpeg(root, files):
    file_types = ['*.jpeg', '*.jpg', '*.png']
    file_types = r'|'.join([fnmatch.translate(x) for x in file_types])
    files = [os.path.join(root, f) for f in files]
    files = [f for f in files if re.match(file_types, f)]
    return files


def filter_for_annotations(root, files, image_filename):
    file_types = ['*.png', "*.tif"]
    file_types = r'|'.join([fnmatch.translate(x) for x in file_types])
    basename_no_extension = os.path.splitext(os.path.basename(image_filename))[0]
    file_name_prefix = basename_no_extension + '.*'
    files = [os.path.join(root, f) for f in files]
    files = [f for f in files if re.match(file_types, f)]
    files = [f for f in files if re.match(file_name_prefix, os.path.splitext(os.path.basename(f).split('_')[1])[0])]
    return files


def main():
    coco_output = {
        "info": INFO,
        "licenses": LICENSES,
        "categories": CATEGORIES,
        "images": [],
        "annotations": []
    }

    image_id = 0
    segmentation_id = 0

    # filter for jpeg images
    for root, _, files in os.walk(IMAGE_DIR):
        image_files = filter_for_jpeg(root, files)
        # go through each image
        for image_filename in tqdm(image_files):
            image = Image.open(image_filename)
            image_info = pycococreatortools.create_image_info(
                image_id, os.path.basename(image_filename), image.size)
            coco_output["images"].append(image_info)
            print(image_filename)
            # filter for associated png annotations
            for root, _, files in os.walk(OutMask_DIR):
                # print(files)
                annotation_files = filter_for_annotations(root, files, image_filename)
                # go through each associated annotation
                for annotation_filename in annotation_files:
                    print(annotation_filename)
                    class_id = [x['id'] for x in CATEGORIES if x['name'] in annotation_filename][0]
                    category_info = {'id': class_id, 'is_crowd': 'crowd' in image_filename}
                    binary_mask = np.asarray(Image.open(annotation_filename)).astype(np.uint8)
                    # print(binary_mask.shape, np.unique(binary_mask))
                    annotation_info = pycococreatortools.create_annotation_info(
                        segmentation_id, image_id, category_info, binary_mask,
                        image.size, tolerance=2)

                    if annotation_info is not None:
                        coco_output["annotations"].append(annotation_info)

                    segmentation_id = segmentation_id + 1
            image_id = image_id + 1

    with open(OutJson_Name, 'w') as output_json_file:
        json.dump(coco_output, output_json_file)

# ROOT_DIR = '.'
# IMAGE_DIR = os.path.join(ROOT_DIR, "A. Segmentation/1. Original Images/b. Testing Set")
# ANNOTATION_DIR = os.path.join(ROOT_DIR, "A. Segmentation/2. All Segmentation Groundtruths/b. Testing Set", "1. Microaneurysms")
# OutMask_DIR = os.path.join(ROOT_DIR, "instance_test_mask")
# mmcv.mkdir_or_exist(OutMask_DIR)
# OutJson_Name = '{}/instances_MA_test2017.json'.format(ROOT_DIR)

def parse_args():
    parser = argparse.ArgumentParser(description='Browse a dataset')
    parser.add_argument('image_dir', help='img dir')
    parser.add_argument('annotation_dir', help='mask dir')
    parser.add_argument('maskout_dir', help='maskout dir')
    parser.add_argument('outjson_name', help='json_name')

    args = parser.parse_args()
    return args

'''
step1: 将所有tif格式转换为单实例的png文件
step2: 将所有的png文件生成coco格式的json文件
'''
if __name__ == "__main__":
    args = parse_args()
    IMAGE_DIR = args.image_dir
    OutMask_DIR = args.maskout_dir
    mmcv.mkdir_or_exist(OutMask_DIR)
    ANNOTATION_DIR = args.annotation_dir
    OutJson_Name = args.outjson_name
    # # 将多实例mask标注转换为单实例mask
    # annotation_dir = [join(ANNOTATION_DIR, i) for i in os.listdir(ANNOTATION_DIR)]
    # print(annotation_dir)
    # ANNOTATION_OutMask_DIR = [(item, OutMask_DIR) for item in annotation_dir]
    # pool = Pool(processes=8)
    # pool.map(binary2rgb, ANNOTATION_OutMask_DIR)
    # 转换成coco
    main()
