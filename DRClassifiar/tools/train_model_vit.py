import os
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
from models.resnet_vit import resnet
from argparse import ArgumentParser
from torchvision import transforms
from torch.utils.data import DataLoader
from dataset.DDR import DDR_DataSet, collate_fn
from dataset.RoI_Vit import Vit_Dataset, PadCollate
from utils.per_class import per_class
from utils.logger import Logger, LrScheduler
from utils.warmup import WarmUpLR
from utils.sampler import weight_sampler, vit_weight_sampler
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, confusion_matrix
from tqdm import tqdm
from models.get_rois_prior import GetRoIs
import math
import h5py

def metrics(all_pred, all_label):
    # 分类指标
    kappa = cohen_kappa_score(all_label, all_pred, weights="quadratic")
    f1score = f1_score(all_label, all_pred, average="micro")
    acc = accuracy_score(all_label, all_pred)
    confusion = confusion_matrix(all_label, all_pred, normalize='true')
    per_class_acc = np.diagonal(confusion)
    per_class_acc = np.round(per_class_acc, 2)
    return acc, kappa, f1score, per_class_acc.tolist()

def train_step(model, optimizer, loss_function, items, device):
    model.train()
    # print(items[0].shape, items[1].shape)
    image, label, img_metas = items
    image = image.to(device)
    label = label.to(device)
    optimizer.zero_grad()
    output = model(image)
    # print(image.size(), len(label))
    loss = loss_function(output, label)
    loss.backward()
    optimizer.step()

    pred = torch.softmax(output, 1)
    _, pred_label = torch.max(pred, 1)

    return pred_label, label, loss


def val_step(model, loss_function, items, device):
    model.eval()
    with torch.no_grad():
        image, label, img_metas = items
        image = image.to(device)
        label = label.to(device)
        output = model(image)
        loss = loss_function(output, label)

        pred = torch.softmax(output, 1)
        _, pred_label = torch.max(pred, 1)

    return pred_label, label, loss

def save_roi_features(model, config, dataloader, device, datasetname):
    # 创建分组
    dataset_feats = h5py.File(datasetname, "w")
    roi_feats_group = dataset_feats.create_group("roi_features")
    cnn_pred_group = dataset_feats.create_group("cnn_pred")
    label_group = dataset_feats.create_group("label")
    # 提取roi特征
    num_rois = int(math.pow(config.cfg.model.config.vit_image_size, 2))
    target_layer = [model.layer2[-1]]
    get_rois = GetRoIs(model=model, num=num_rois, target_layer=target_layer, out_dir=datasetname+"_img")
    model.eval()
    for i, items in enumerate(tqdm(dataloader)):
        model.Joint = "cam"
        model.rois = get_rois(items[0], items[2])
        model.Joint = "save_roi"
        # print(len(model.rois))
        # model.Joint = True
        with torch.no_grad():
            image, label, img_metas = items
            image = image.to(device)
            output, roi_feats = model(image)
            # print(roi_feats[0].size())
        # 保存特征
        for index in range(len(img_metas)):
            roi_feats_group[img_metas[index]] = roi_feats[index].cpu().numpy()
            # print(output)
            cnn_pred_group[img_metas[index]] = output[index].cpu().numpy()
            label_group[img_metas[index]] = label[index]

def get_vit_dataloader(model, config, train_dataloader, val_dataloader, device, trainsetname, valsetname):
    if not os.path.exists(trainsetname):
        save_roi_features(model, config, train_dataloader, device, trainsetname)
    if not os.path.exists(valsetname):
        save_roi_features(model, config, val_dataloader, device, valsetname)

    vit_img_size = config.cfg.model.config.vit_image_size
    vit_channel = config.cfg.model.config.channel

    vit_valset = Vit_Dataset(path=valsetname, device=device)
    vit_val_dataloader = DataLoader(dataset=vit_valset, batch_size=16,
                collate_fn=PadCollate(shuffle_rate=0, imgsize=vit_img_size, channel=vit_channel), shuffle=False)
    vit_trainset = Vit_Dataset(path=trainsetname, device=device)

    sampler_weight = [1 / 3133, 1 / 315, 1 / 2238, 1 / 118, 1 / 456, 1 / 575]
    sampler = vit_weight_sampler(vit_trainset, sampler_weight)
    vit_train_dataloader = DataLoader(dataset=vit_trainset, batch_size=16,
                collate_fn=PadCollate(shuffle_rate=0.75, imgsize=vit_img_size, channel=vit_channel), sampler=sampler)

    return vit_train_dataloader, vit_val_dataloader


def main(config, logger):
    model_name = config.cfg.model.model_name
    checkpoint = config.cfg.model.pretrained
    model_config = config.cfg.model.config
    device = torch.device(device=config.cfg.device[0])
    model = resnet(model_name=model_name, pretrained=checkpoint, **model_config)
    # model = resnet(model_name=model_name, pretrained=False, **model_config)
    # model.load_state_dict(torch.load(checkpoint))
    model.to(device=device)

    loss_function_handler = Loss_Function(weight=config.cfg.loss[0].weight)  # 为什么呢？明明是字典，读进来确实元组
    loss_function = getattr(loss_function_handler, config.cfg.loss[0].loss)

    val_transform = config.cfg.val_transfomer.transform
    val_dataset = DDR_DataSet(label_file=config.cfg.data.val_label, image_path=config.cfg.data.val_image_path,
                              **config.cfg.data.filepath, transform=val_transform, device=device)
    val_dataloader = DataLoader(dataset=val_dataset, **config.cfg.data.loader, collate_fn=collate_fn, shuffle=False)

    train_dataset = DDR_DataSet(label_file=config.cfg.data.train_label, image_path=config.cfg.data.train_image_path,
                              **config.cfg.data.filepath, transform=val_transform, device=device)
    train_dataloader = DataLoader(dataset=train_dataset, **config.cfg.data.loader, collate_fn=collate_fn, shuffle=False)

    import torch.optim as optim
    optimizer = optim.SGD(model.parameters(), **config.cfg.optimizer.params)

    # warm_epoch = config.cfg.train_strategy.warm_epoch
    # warmup_scheduler = WarmUpLR(optimizer, len(train_dataloader) * warm_epoch)
    scheduler = LrScheduler(optimizer)

    trainsetname, valsetname = "data/train_roifeats_512_box64", "data/val_roifeats_512_box64"
    vit_train_dataloader, vit_val_dataloader = \
        get_vit_dataloader(model, config, train_dataloader, val_dataloader, device, trainsetname, valsetname)

    # resume
    begin_epoch = 0
    if config.cfg.model.resume_from:
        resume_states = torch.load(config.cfg.model.resume_from)
        model.load_state_dict(resume_states['model'])
        optimizer.load_state_dict(resume_states['optimizer'])
        begin_epoch = resume_states["epoch"]
    for epoch in range(begin_epoch, config.cfg.train_strategy.vit_epoch):
        # print(model.Joint_Factor)
        # train
        all_label, all_pred = [], []
        train_loss, val_loss = 0, 0
        for i, items in enumerate(tqdm(vit_train_dataloader)):
            model.Joint = "vit"
            pred, label, batch_loss = train_step(model, optimizer, loss_function, items, device)
            # # warm up
            # if warm_epoch > epoch:
            #     warmup_scheduler.step()

            all_pred.extend(pred.tolist())
            all_label.extend(label.tolist())
            train_loss += batch_loss
        train_loss = float(train_loss / (i + 1))
        train_acc, train_kappa, train_f1score, per_class_train = metrics(all_pred, all_label)
        # val
        all_label.clear()
        all_pred.clear()
        for i, items in enumerate(tqdm(vit_val_dataloader)):
            # ###########CAM##########
            # model.Joint = False
            # model.rois = get_rois(items[0], items[2])
            # model.Joint = True
            # ########################
            pred, label, batch_loss = val_step(model, loss_function, items, device)
            all_pred.extend(pred.tolist())
            all_label.extend(label.tolist())
            val_loss += batch_loss
        val_loss = float(val_loss/(i+1))
        val_acc, val_kappa, val_f1score, per_class_val = metrics(all_pred, all_label)

        # Dynamic learing rate
        model.eval()
        if config.cfg.train_strategy.lr_scheduler:
            scheduler.step(val_loss)

        # Logging and early stopping
        logger.epoch(model, optimizer, epoch, train_loss, train_acc, train_kappa, train_f1score, per_class_train,
                     val_loss, val_acc, val_kappa, val_f1score, per_class_val,
                     optimizer.param_groups[0]["lr"])
    logger.close()

if __name__=="__main__":
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    torch.multiprocessing.set_start_method('spawn', force=True)  # good solution !!!!

    parser = ArgumentParser()
    parser.add_argument("config", help="File with networks parameters")
    args = parser.parse_args()

    config = Config(filename=args.config)
    # logger
    logger = Logger(args.config, config)

    main(config=config, logger=logger)



