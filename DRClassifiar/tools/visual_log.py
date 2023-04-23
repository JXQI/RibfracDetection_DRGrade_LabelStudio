"""
author:by jinxiaoqiang
function: 可视化数据集分布和训练曲线
"""
import json
import os
from os.path import join
from argparse import ArgumentParser

import torch
from matplotlib import pyplot as plt
from collections import Counter,defaultdict

class plt_curve:
    def __init__(self, log_file):
        self.log_file = log_file
        self.dir = os.path.dirname(log_file)
        self.load()

    def load(self):
        with open(self.log_file) as handle:
            self.content = json.load(handle)

    def plot_acc(self):
        train_acc = self.content['train_accuracy']
        train_loss = self.content['train_loss']
        val_acc = self.content['val_accuracy']
        val_loss = self.content['val_loss']
        learning_rate = self.content['learning_rate']
        plt.figure(figsize=(10, 10))
        plt.subplots_adjust(hspace=1)
        plt.subplot(3, 1, 1)
        plt.title("loss")
        plt.plot(range(len(train_loss)), train_loss, label="train_loss")
        plt.plot(range(len(val_loss)), val_loss, label="val_loss")
        plt.legend()
        plt.subplot(3, 1, 2)
        plt.title("acc")
        plt.plot(range(len(train_acc)), train_acc, label="train_acc")
        plt.plot(range(len(val_acc)), val_acc, label="val_acc")
        plt.legend()
        plt.subplot(3, 1, 3)
        plt.title("learning rate")
        plt.plot(range(len(learning_rate)), learning_rate, label="learning_rate")
        plt.legend()
        plt.savefig(join(self.dir, "acc.png"))
    def plot_kappa_f1socre(self):
        train_kappa = self.content['train_kappa']
        train_f1socre = self.content['train_f1score']
        val_kappa = self.content['val_kappa']
        val_f1score = self.content['val_f1score']
        plt.figure(figsize=(10, 10))
        plt.subplots_adjust(hspace=1)
        plt.subplot(2, 1, 1)
        plt.title("kappa")
        plt.plot(range(len(train_kappa)), train_kappa, label="train_kappa")
        plt.plot(range(len(val_kappa)), val_kappa, label="val_kappa")
        plt.legend()
        plt.subplot(2, 1, 2)
        plt.title("f1score")
        plt.plot(range(len(train_f1socre)), train_f1socre, label="train_f1socre")
        plt.plot(range(len(val_f1score)), val_f1score, label="val_f1score")
        plt.legend()
        plt.savefig(join(self.dir, "kappa_f1socre.png"))
    def plot_perclass(self):
        """
        每一类的准确率
        Returns:

        """
        all_class_train = defaultdict(list)
        all_class_val = defaultdict(list)
        per_class_train = self.content['per_class_train']
        per_class_val = self.content['per_class_val']
        for i in range(len(per_class_train)):
            one_epoch_train = per_class_train[i]
            one_epoch_val = per_class_val[i]
            for index in range(len(one_epoch_train)):
                all_class_train[index].append(one_epoch_train[index])
                all_class_val[index].append(one_epoch_val[index])
        # 绘制曲线
        plt.figure(figsize=(10, 10))
        plt.title("per class accuracy")
        for i, key in enumerate(all_class_train.keys()):
            plt.subplot(3, 2, i+1)
            acc_list_train = all_class_train[key]
            acc_list_val = all_class_val[key]
            plt.ylim((0, 1))
            plt.plot(range(len(acc_list_train)), acc_list_train, label=str(key)+"_train")
            plt.plot(range(len(acc_list_val)), acc_list_val, label=str(key)+"_val")
            plt.legend()
        plt.savefig(join(self.dir, "per_class.png"))
    def __call__(self, plot_acc=True, plot_perclass=True, plot_kappa_f1score=True, *args, **kwargs):
        if plot_acc:
            self.plot_acc()
        if plot_perclass:
            self.plot_perclass()
        if plot_kappa_f1score:
            self.plot_kappa_f1socre()




if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("log_file", help="File with networks parameters")
    args = parser.parse_args()
    log_file = args.log_file
    handle = plt_curve(log_file=log_file)
    handle()



