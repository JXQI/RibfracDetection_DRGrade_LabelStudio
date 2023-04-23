import random
import numpy as np
import torch
import json
# import sys
# import pprint
# pprint.pprint(sys.path)
from utils.loss import Loss_Function
from utils.config import Config
from utils.optimizer import Optimizer
from models.resnet import resnet
from argparse import ArgumentParser
from torchvision import transforms
from torch.utils.data import DataLoader
from dataset.DDR import DDR_DataSet, collate_fn
from utils.per_class import per_class
from utils.logger import Logger, LrScheduler
from utils.warmup import WarmUpLR
from utils.sampler import weight_sampler
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, confusion_matrix
from tqdm import tqdm
from models.get_rois import GetRoIs
import math

def metrics(all_pred, all_label):
    # 分类指标
    kappa = cohen_kappa_score(all_label, all_pred, weights="quadratic")
    f1score = f1_score(all_label, all_pred, average="micro")
    acc = accuracy_score(all_label, all_pred)
    confusion = confusion_matrix(all_label, all_pred, normalize='true')
    confusion = np.around(confusion, decimals=4)
    per_class_acc = np.diagonal(confusion)
    return acc, kappa, f1score, per_class_acc.tolist()

def pred_result(output):
    # 输出预测的标签
    pred = torch.softmax(output, 1)
    _, pred_label = torch.max(pred, 1)
    return pred_label

def train_step(model, optimizer, loss_group, items, device):
    model.train()
    image, label, img_metas = items
    image = image.to(device)
    label = label.to(device)
    optimizer.zero_grad()
    cnn_out, vit_out, union_out = model(image)

    loss, loss1, loss2, loss3 = 0, 0, 0, 0
    if model.Joint:
        if model.Joint == "union":
            loss1 = loss_group["cnn_loss"](cnn_out, label)
            loss2 = loss_group["vit_loss"](vit_out, label)
            loss3 = loss_group["union_loss"](union_out, label)
            loss = loss1 + loss2 + loss3
        elif model.Joint == "vit":
            loss2 = loss_group["vit_loss"](vit_out, label)
            loss = loss2
    else:
        loss1 = loss_group["cnn_loss"](cnn_out, label)
        loss = loss1

    loss.backward()
    optimizer.step()

    cnn_pred_label = pred_result(cnn_out)
    vit_pred_label = pred_result(vit_out)
    union_out_label = pred_result(union_out)

    pred_label = {"cnn": cnn_pred_label, "vit": vit_pred_label,
                  "union": union_out_label, "label": label}
    loss = {"cnn": loss1, "vit": loss2, "union": loss3, "loss": loss}

    return pred_label, loss


def val_step(model, loss_group, items, device):
    model.eval()
    with torch.no_grad():
        image, label, img_metas = items
        image = image.to(device)
        label = label.to(device)
        cnn_out, vit_out, union_out = model(image)

        loss, loss1, loss2, loss3 = 0, 0, 0, 0
        if model.Joint:
            if model.Joint == "union":
                loss1 = loss_group["cnn_loss"](cnn_out, label)
                loss2 = loss_group["vit_loss"](vit_out, label)
                loss3 = loss_group["union_loss"](union_out, label)
                loss = loss1 + loss2 + loss3
            elif model.Joint == "vit":
                loss2 = loss_group["vit_loss"](vit_out, label)
                loss = loss2
        else:
            loss1 = loss_group["cnn_loss"](cnn_out, label)
            loss = loss1

        cnn_pred_label = pred_result(cnn_out)
        vit_pred_label = pred_result(vit_out)
        union_out_label = pred_result(union_out)

        pred_label = {"cnn": cnn_pred_label, "vit": vit_pred_label,
                      "union": union_out_label, "label": label}
        loss = {"cnn": loss1, "vit": loss2, "union": loss3, "loss": loss}

    return pred_label, loss

def main(config, logger):
    model_name = config.cfg.model.model_name
    pretrained = config.cfg.model.pretrained
    model_config = config.cfg.model.config
    device = torch.device(device=config.cfg.device[0])
    model = resnet(model_name=model_name, pretrained=pretrained, **model_config)
    model.to(device=device)
    # model.Joint = config.cfg.Joint.Joint
    # model.Joint_Factor = torch.tensor(config.cfg.Joint.Joint_Factor)

    loss_function_handler = Loss_Function(weight=config.cfg.loss[0].weight)  # 为什么呢？明明是字典，读进来确实元组
    cnn_loss = getattr(loss_function_handler, config.cfg.loss[0].loss)
    vit_loss = getattr(loss_function_handler, config.cfg.loss[0].loss)
    union_loss = getattr(loss_function_handler, config.cfg.loss[0].loss)
    loss_group = {"cnn_loss": cnn_loss, "vit_loss": vit_loss, "union_loss": union_loss}

    train_transform = config.cfg.train_transfomer.transform
    train_dataset = DDR_DataSet(label_file=config.cfg.data.train_label, image_path=config.cfg.data.train_image_path,
                                **config.cfg.data.filepath, transform=train_transform, device=device)
    # sampler
    sampler_weight = config.cfg.data.sampler_weight
    shuffle_data = True
    sampler = None
    if sampler_weight:
        sampler = weight_sampler(train_dataset, sampler_weight)
        shuffle_data = False
    train_dataloader = DataLoader(dataset=train_dataset, **config.cfg.data.loader, collate_fn=collate_fn,
                                  shuffle=shuffle_data, sampler=sampler)
    val_transform = config.cfg.val_transfomer.transform
    val_dataset = DDR_DataSet(label_file=config.cfg.data.val_label, image_path=config.cfg.data.val_image_path,
                              **config.cfg.data.filepath, transform=val_transform, device=device)
    val_dataloader = DataLoader(dataset=val_dataset, **config.cfg.data.loader, collate_fn=collate_fn, shuffle=False)

    # # TODO:补充优化器
    # optimizer_handler = Optimizer(model_parameters=model.parameters(), **config.cfg.optimizer.params)
    # optimizer = getattr(optimizer_handler, config.cfg.optimizer.type)
    # print(optimizer)
    import torch.optim as optim
    optimizer = optim.SGD(model.parameters(), **config.cfg.optimizer.params)

    warm_epoch = config.cfg.train_strategy.warm_epoch
    warmup_scheduler = WarmUpLR(optimizer, len(train_dataloader) * warm_epoch)
    scheduler = LrScheduler(optimizer)

    # resume
    begin_epoch = 0
    if config.cfg.model.resume_from:
        resume_states =  torch.load(config.cfg.model.resume_from)
        model.load_state_dict(resume_states['model'])
        optimizer.load_state_dict(resume_states['optimizer'])
        begin_epoch = resume_states["epoch"]
    # CAM
    num_rois = int(math.pow(config.cfg.model.config.vit_image_size, 2))
    get_rois = GetRoIs(model=model, num=num_rois)
    for epoch in range(begin_epoch, config.cfg.train_strategy.resnet_epoch):
        print(model.Joint_Factor)
        # train
        all_label, all_pred = [], []
        train_loss, val_loss = 0, 0
        for i, items in enumerate(tqdm(train_dataloader)):
            ###########CAM##########
            model.Joint = None
            model.rois = get_rois(items[0], items[2])
            model.Joint = "union"
            ########################
            pred, batch_loss = train_step(model, optimizer, loss_group, items, device)
            # warm up
            if warm_epoch > epoch:
                warmup_scheduler.step()

            all_pred.extend(pred["cnn"].tolist())
            all_label.extend(pred["label"].tolist())
            train_loss += batch_loss["loss"]
        train_loss = float(train_loss / (i + 1))
        train_acc, train_kappa, train_f1score, per_class_train = metrics(all_pred, all_label)
        # val
        all_label.clear()
        all_pred.clear()
        for i, items in enumerate(tqdm(val_dataloader)):
            ###########CAM##########
            model.Joint = None
            model.rois = get_rois(items[0], items[2])
            model.Joint = "union"
            ########################
            pred, batch_loss = val_step(model, loss_group, items, device)
            all_pred.extend(pred["cnn"].tolist())
            all_label.extend(pred["label"].tolist())
            val_loss += batch_loss["loss"]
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



