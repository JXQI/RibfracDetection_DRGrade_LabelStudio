"""
author:jinxiaoqiang
function:
    生成新的数据集,解决不均衡的问题
"""
import json
import os
from os.path import join
from collections import Counter,defaultdict
import random

class Data:
    def __init__(self,dataset):
        self.path=os.path.dirname(dataset)
        self.basename=os.path.basename(dataset)
        self.basename=self.basename.split(".")[0]
        self.load(dataset)
    def load(self,dataset):
        with open(dataset) as handle:
            self.dataset_content = json.load(handle)
    def balance_dataset(self):
        """
        类别均衡采样
        Returns:
        new dataset
        """
        img_label=self.dataset_content['image_label']
        img_label_count=dict(Counter(img_label))
        min_count=min(img_label_count.values())
        img_label_dict=defaultdict(list)
        for i,value in enumerate(img_label):
            img_label_dict[value].append((i,value))
        # 每个类别挑选最少的数量,保证数据均衡
        for key,value in img_label_dict.items():
            img_label_dict[key]=random.choices(value,k=min_count)
            label_length=len(img_label_dict[key])

        # 只保留未删除的元素
        images=self.dataset_content["images"]
        new_images,new_image_labels=[],[]
        for key,value in img_label_dict.items():
            for index,label in value:
                print(index,images[index])
                new_images.append(images[index])
                new_image_labels.append(img_label[index])

        self.dataset_content['image_label'] = new_image_labels
        self.dataset_content["images"] = new_images

        with open(join(self.path,self.basename+"_balanced.json"),"w") as handle:
            handle.write(json.dumps(self.dataset_content))

        pass

if __name__=="__main__":
    dataset = ["trainset", "testset"]
    dataset_path = "../data/annotations/"
    dataset_file = [join(dataset_path, "instances_{}.json").format(i) for i in dataset]
    DataSet=Data(dataset_file[0])
    DataSet.balance_dataset()