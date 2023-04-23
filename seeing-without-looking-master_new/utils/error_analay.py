import os.path
import torch
import json
import random
import numpy as np
from time import time
from argparse import ArgumentParser
from datasets.dataset_pad import Dataset, PadCollate
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, cohen_kappa_score
from matplotlib import pyplot as plt
from collections import defaultdict
from preprocessing.helper_crop import Helper

class ErrorAnalay:
    def __init__(self, dataset, result, annotation_file):
        """
        分析分类的结果
        Args:
            dataset: 数据集[path]
            result: 预测的结果和真实标签[path]
        """
        self.dataset = dataset
        self.result = result
        self.target, self.pred = self.load(result)
        # 加载coco标注文件，获得文件名
        self.helper = Helper(path_anns=annotation_file)
        print("target nums={}, dataset nums={}".format(len(self.target), len(self.dataset)))


    def load(self, result):
        result = np.load(result)
        target = result["target"]
        pred = result["preds"]

        return target, pred

    def plot_confusion_maxrix(self):
        """
        绘制混淆矩阵
        Args:
            pred: 预测结果
            target: 真实结果

        Returns:
            绘制混淆矩阵
        """
        classes = list(set(self.target))
        classes.sort()
        # print("classes:{}".format(classes))
        # 对比,得到混淆矩阵
        confusion = confusion_matrix(y_true=self.target, y_pred=self.pred, normalize='true')
        # 绘制热力图
        plt.figure()
        plt.imshow(confusion, cmap=plt.cm.Blues)
        # tricks
        indices = range(len(confusion))
        plt.xticks(indices, classes)
        plt.yticks(indices, classes)
        plt.colorbar()
        # 坐标轴含义
        plt.title(os.path.splitext(self.result)[0])
        plt.xlabel("pred")
        plt.ylabel("target")

        ind_arry = np.arange(len(classes))
        x, y = np.meshgrid(ind_arry, ind_arry)
        for x_val, y_val in zip(x.flatten(), y.flatten()):
            c = round(confusion[y_val][x_val] * 100, 2)
            plt.text(x_val, y_val, c)
        plt.savefig(os.path.splitext(self.result)[0]+".png")
        print(os.path.splitext(self.result)[0]+".png")

    def metrics(self):
        # 分类指标
        kappa = cohen_kappa_score(self.target, self.pred, weights="quadratic")
        f1score = f1_score(self.target, self.pred, average="binary")
        acc = accuracy_score(self.target, self.pred)
        confusion = confusion_matrix(self.target, self.pred, normalize='true')
        per_class_acc = np.diagonal(confusion)
        per_class_acc = np.round(per_class_acc, 2)
        return acc, kappa, f1score, per_class_acc.tolist()

    def get_imgname(self):
        """
        查看单个类别的分类结果,对应image_name

        Returns:
            json文件
        """
        self.error_analay()
        print("error_analay done!")
        # 得到json文件
        for class_name in self.anlayresults.keys():
            for key in self.anlayresults[class_name].keys():
                for index, img_index in enumerate(self.anlayresults[class_name][key]):
                    img_id = self.dataset.get_id(img_index)
                    img_name = self.helper.images[img_id]["file_name"]
                    print(class_name, key, img_index, img_id, img_name)
                    self.anlayresults[class_name][key][index] = img_name

        acc, kappa, f1score, per_class_acc =self.metrics()
        self.anlayresults["acc"] = acc
        self.anlayresults["kappa"] = kappa
        self.anlayresults["f1score"] = f1score
        self.anlayresults["per_class_acc"] = per_class_acc

        # self.plot_confusion_maxrix()


        json_name = os.path.splitext(self.result)[0] + ".json"
        print(json_name)
        with open(json_name, "w") as handle:
            handle.writelines(json.dumps(self.anlayresults))

        pass

    def error_analay(self):
        """
        错误分析
        Args:
            pred: 预测结果 np.array(N)
            target: 真实标签 np.array(N)

        Returns:

        """
        num_class = list(set(self.target))
        # 是否预测正确
        iscorrect = self.pred == self.target
        # 每个类别的真实标签位置
        self.anlayresults = defaultdict()
        for i in range(len(num_class)):
            category = num_class[i]
            perclass = {"correct": [], "error": []}
            # 真实标签的位置
            index = np.where(self.target == category)[0].tolist()
            perclass_iscorrect = iscorrect[index].tolist()
            for _c, _index in zip(perclass_iscorrect, index):
                perclass["correct"].append(_index) \
                    if _c else perclass["error"].append(_index)
            self.anlayresults[i] = perclass
        pass


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("dataset", help="dataset")
    parser.add_argument("results", help="npz file")
    parser.add_argument("annotation_file", help="json file of coco_format")
    args = parser.parse_args()

    dataset = args.dataset

    dataset = Dataset("./data/preprocessed/preprocessed_{}_maskrcnnpatchesfeats.pt".format(dataset),
                          "./data/preprocessed/preprocessed_{}_maskrcnnpatchscores.pt".format(dataset), isshuffle=False)

    erranlay = ErrorAnalay(dataset=dataset, result=args.results, annotation_file=args.annotation_file)
    erranlay.get_imgname()
    pass

