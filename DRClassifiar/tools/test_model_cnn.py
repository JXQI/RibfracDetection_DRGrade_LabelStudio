import os
from os.path import join
import random
import numpy as np
import torch
import json
import sys
import pprint
# pprint.pprint(sys.path)
from utils.loss import Loss_Function
from utils.config import Config
from utils.optimizer import Optimizer
from models.resnet_union import resnet
from argparse import ArgumentParser
from torchvision import transforms
from torch.utils.data import DataLoader
from dataset.DDR import DDR_DataSet, collate_fn
from utils.per_class import per_class
from utils.logger import Logger, LrScheduler
from utils.warmup import WarmUpLR
from utils.sampler import weight_sampler
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, confusion_matrix, roc_auc_score
from tqdm import tqdm
from models.get_rois import GetRoIs
import math

def metrics(all_pred, all_label, all_scores):
    # 分类指标
    kappa = cohen_kappa_score(all_label, all_pred, weights="quadratic")
    f1score = f1_score(all_label, all_pred, average="micro")
    acc = accuracy_score(all_label, all_pred)
    confusion = confusion_matrix(all_label, all_pred, normalize='true')
    per_class_acc = np.diagonal(confusion)
    per_class_acc = np.round(per_class_acc, 2)
    auc_roc = roc_auc_score(all_label, all_scores)
    return acc, kappa, f1score, auc_roc,per_class_acc.tolist()

def val_step(model, items, device):
    model.eval()
    with torch.no_grad():
        image, label, img_metas = items
        image = image.to(device)
        label = label.to(device)
        output = model(image)

        pred = torch.softmax(output, 1)
        score = pred[:, 1]
        _, pred_label = torch.max(pred, 1)

    return pred_label, label, score

def main(config, mode, checkpoint, save_dir):
    model_name = config.cfg.model.model_name
    # pretrained = config.cfg.model.pretrained
    model_config = config.cfg.model.config
    device = torch.device(device=config.cfg.device[0])
    model = resnet(model_name=model_name, pretrained=False, **model_config)
    model.load_state_dict(torch.load(checkpoint))
    model.to(device=device)

    val_transform = config.cfg.val_transfomer.transform
    val_dataset = DDR_DataSet(label_file=config.cfg.data.val_label, image_path=config.cfg.data.val_image_path,
                              **config.cfg.data.filepath, transform=val_transform, device=device)
    val_dataloader = DataLoader(dataset=val_dataset, **config.cfg.data.loader, collate_fn=collate_fn, shuffle=False)

    test_dataset = DDR_DataSet(label_file=config.cfg.data.test_label, image_path=config.cfg.data.test_image_path,
                              **config.cfg.data.filepath, transform=val_transform, device=device)
    test_dataloader = DataLoader(dataset=test_dataset, **config.cfg.data.loader, collate_fn=collate_fn, shuffle=False)

    num_rois = int(math.pow(config.cfg.model.config.vit_image_size, 2))
    get_rois = GetRoIs(model=model, num=num_rois)

    all_label, all_pred, all_scores =  [], [], []
    for i, items in enumerate(tqdm(val_dataloader)):
        if mode == "union":
            ###########CAM##########
            model.Joint = "cam"
            model.rois = get_rois(items[0], items[2])
            model.Joint = "union"
            ########################
        elif mode == "cnn":
            model.Joint = "cnn"
        pred, label, scores = val_step(model, items, device)
        all_pred.extend(pred.tolist())
        all_label.extend(label.tolist())
        all_scores.extend(scores.tolist())
    val_acc, val_kappa, val_f1score, roc_auc, per_class_val = metrics(all_pred, all_label, all_scores)
    print("Valing set: Acc: {:.2f}  Kappa: {:.2f}  f1score: {:.2f} roc_auc: {:.2f} PerClass_Acc: {}"
          .format(val_acc, val_kappa, val_f1score,roc_auc, per_class_val))
    # 保存预测结果
    target = np.array(all_label)
    pred = np.array(all_pred)
    scores = np.array(all_scores) 
    # save_dir = os.path.dirname(checkpoint)
    # np.savez_compressed(join(save_dir, "evaluate_results_{}.npz".format("val_{}".format(mode))),
    #                     target=target, pred=pred)
    # np.savez_compressed(join(save_dir, "evaluate_scores_results_{}.npz".format("val_{}".format(mode))),
    #                    target=target, scores=scores)
    # 清理内存
    # test
    all_label.clear()
    all_pred.clear()
    all_scores.clear()
    for i, items in enumerate(tqdm(test_dataloader)):
        if mode == "union":
            ###########CAM##########
            model.Joint = "cam"
            model.rois = get_rois(items[0], items[2])
            model.Joint = "union"
            ########################
        elif mode == "cnn":
            model.Joint = "cnn"
        pred, label, scores = val_step(model, items, device)
        all_pred.extend(pred.tolist())
        all_label.extend(label.tolist())
        all_scores.extend(scores.tolist())
    test_acc, test_kappa, test_f1score, roc_aur, per_class_test = metrics(all_pred, all_label, all_scores)
    print("Test set: Acc: {:.2f}  Kappa: {:.2f}  f1score: {:.2f} roc_auc: {:.2f} PerClass_Acc: {}"
          .format(test_acc, test_kappa, test_f1score, roc_auc, per_class_test))
    # 保存预测结果
    target = np.array(all_label)
    pred = np.array(all_pred)
    np.savez_compressed(join(save_dir, "evaluate_results_{}.npz".format("test_{}".format(mode))),
                        target=target, pred=pred)


if __name__=="__main__":
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    torch.multiprocessing.set_start_method('spawn', force=True)  # good solution !!!!

    parser = ArgumentParser()
    parser.add_argument("config", help="File with networks parameters")
    parser.add_argument("checkpoint", help="File with networks parameters")
    parser.add_argument("mode", help="test model,(cnn, union, vit)")
    args = parser.parse_args()

    config = Config(filename=args.config)
    # save dir
    save_dir = os.path.dirname(args.config)
    # logger
    # logger = Logger(args.config, config)

    main(config=config, checkpoint=args.checkpoint, mode=args.mode, save_dir=save_dir)



