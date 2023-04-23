# @Time     :2021/11/8 上午11:22
# @Author   : jinxiaoqiang
# @Email    :18811610296@163.com
import torch
import numpy as np
from numpy import unravel_index
import seaborn as sns
import matplotlib.pyplot as plt
import time
import mmcv
import json
from collections import defaultdict
from os.path import join

def k_larget_index_argsort(a, k):
    idx = np.argsort(a.ravel())[:-k-1:-1]
    return np.column_stack(np.unravel_index(idx, a.shape))

def plot_headmap(filename, k=10):
    """
    绘制热力图
    Args:
        filename:
        k: 得分最高的k个boxes
    Returns:

    """
    content = torch.load(filename).cpu()
    content0 = content[0].detach().numpy()

    # 找出最大的元素
    # max_score_index = unravel_index(content0.argmax(), content0.shape)
    # 找出最大的k个元素
    max_score_index = k_larget_index_argsort(content0, k)
    max_score_index = max_score_index.flatten()

    cmap = sns.cubehelix_palette(start=1, rot=3, gamma=0.8, as_cmap=True)
    plt.figure()
    sns.heatmap(content0)

    return max_score_index

def plot_vit_headmap(filename, k=10):
    """
    绘制热力图
    Args:
        filename:
        k: 得分最高的k个boxes
    Returns:

    """
    content = torch.load(filename).cpu()
    max_score_list = []

    for i in range(content.size()[1]):
        content0 = content[0][i].detach().numpy()

        # 找出最大的k个元素
        max_score_index = k_larget_index_argsort(content0, k)
        max_score_index = max_score_index.flatten()

        cmap = sns.cubehelix_palette(start=1, rot=3, gamma=0.8, as_cmap=True)
        plt.figure()
        sns.heatmap(content0)

        max_score_list.append(max_score_index)

    return max_score_list

class load_attention_box:
    """
    加载关联性强的box
    """
    def __init__(self,detection_dataset,dataset="valset"):
        self.detection = self._load_detections(detection_dataset)
        self.image_list = self.load_image(dataset)
        self.image_path = "/media/victoria/9c3e912e-22e1-476a-ad55-181dbde9d785/" \
                     "jinxiaoqiang/Mura/DDR dataset/DDR-dataset/DR_grading/"

    def load_image(self, dataset):
        """
        根据image_idx对应到原来图像
        Args:
            image_idx:

        Returns:

        """
        annotations = join("..","data","annotations","instances_{}.json".format(dataset))
        with open(annotations) as handle:
            content = json.load(handle)
        image_list = content['images']
        return image_list

    def get_detbox(self, image_id, boxes_list, index=0, file_path=None):
        """
        返回需要的box
        Args:
            idx:

        Returns:
            box
        """
        image_dets = self.detections[str(image_id)]
    #     self.draw_box(image_id, image_dets, idx)
    # def draw_box(self, image_idx, image_dets, idx_list):

        # with open(join(image_path,"valid_hash.txt")) as handle:
        #     content = handle.readlines()
        # content = [item.strip() for item in content]
        # for item in content:
        #     image_name, label, idx = item.split(" ")
        #     if int(idx)==image_idx:
        #         break
        # image_path = join(image_path,"valid",image_name)
        image_name = self.image_list[image_id]["file_name"]
        image_path = join(self.image_path, image_name)
        boxes = []
        labels = []
        for i in set(boxes_list):
            if i == 100:
                continue
            det_box = image_dets[i]
            score, bbox, label = det_box['score'], det_box['bbox'], det_box['category_id']
            bbox = [float(i) for i in bbox]
            # 检测的结果是(x,y,w,h)
            x, y, w, h = bbox
            x1, y1, x2, y2 = x, y, x+w, y+h
            bbox = [x1, y1, x2, y2, float(score)]
            label = int(label)
            labels.append(label)
            boxes.append(bbox)

        image_name = image_name.split(".")[0] + "_{}".format(index) + ".jpg"
        if file_path is not None:
            image_name = join(file_path,image_name)
        mmcv.imshow_det_bboxes(
            image_path, np.array(boxes), np.array(labels), out_file=image_name, show=False)

    def _load_detections(self, path_dets):
        """
        加载检测的结果
        Args:
            path_dets:

        Returns:

        """
        # Load detections from json file with COCO results format
        start = time.time()
        with open(path_dets) as json_file:
            dets = json.load(json_file)
        self.detections = dets
        print("Loaded detections (t=%.1fs)" % (time.time() - start))

def sort_detection(path_dets, save_name):
    """
    排序数据集,使得和输入的顺序相同
    Args:
        detection_dataset:

    Returns:

    """
    # Load detections from json file with COCO results format
    start = time.time()
    with open(path_dets) as json_file:
        dets = json.load(json_file)

    detections = dict()
    for det in dets:
        id_ = det["image_id"]
        if id_ not in detections.keys():
            detections[id_] = list()
        detections[id_].append(det)
    print("Loaded detections (t=%.1fs)" % (time.time() - start))

    # 截取固定长度的box数目
    new_detections = dict()
    for id_ in detections.keys():
        dets = detections[id_]
        # sort detections by confidence score
        dets.sort(key=lambda det: det["score"], reverse=True)
        # 截取固定长度
        dets = dets[:100]
        # 添加到新的字典中去
        new_detections[id_] = dets
    with open(save_name, "w") as handle:
            handle.writelines(json.dumps(new_detections))

image_id = 49
if __name__=="__main__":
    ####################可视化分类依据,bbox#####################
    filename = "../logs/alpha.pt"
    max_score_index = plot_headmap(filename)

    detection_dataset = "../data/detections/detections_valset_sort_fcos.json"
    load_attention_box = load_attention_box(detection_dataset)
    load_attention_box.get_detbox(image_id, max_score_index)
    # plt.show()
    ##########################################################

    ##############将检测的结果转换为输入向量的顺序###################
    # detection_dataset = "../data/detections/detections_valset_fcos.json"
    # save_name = "../data/detections/detections_valset_sort_fcos.json"
    # sort_detection(detection_dataset,save_name)
    ##########################################################