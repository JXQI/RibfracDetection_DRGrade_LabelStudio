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
from dataset.KaggleDR import KaggleDR_DataSet, collate_fn
from utils.per_class import per_class
from utils.logger import Logger, LrScheduler
from utils.warmup import WarmUpLR
from utils.sampler import weight_sampler
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, confusion_matrix
from tqdm import tqdm
import time
from models.get_rois import GetRoIs
import math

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
    image, label, img_metas = items
    image = image.to(device)
    label = label.to(device)
    optimizer.zero_grad()
    output = model(image)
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

def main(config, logger):
    model_name = config.cfg.model.model_name
    pretrained = config.cfg.model.pretrained
    model_config = config.cfg.model.config
    device = torch.device(device=config.cfg.device[0])
    # model = resnet(model_name=model_name, pretrained=pretrained, **model_config)
    model = resnet(model_name=model_name, pretrained=False, **model_config)
    model.load_state_dict(torch.load(pretrained))
    model.to(device=device)
    # model.Joint = config.cfg.Joint.Joint
    # model.Joint_Factor = torch.tensor(config.cfg.Joint.Joint_Factor)

    loss_function_handler = Loss_Function(weight=config.cfg.loss[0].weight)  # 为什么呢？明明是字典，读进来确实元组
    loss_function = getattr(loss_function_handler, config.cfg.loss[0].loss)

    train_transform = config.cfg.train_transfomer.transform
    train_dataset = KaggleDR_DataSet(label_file=config.cfg.data.train_label, image_path=config.cfg.data.train_image_path,
                                **config.cfg.data.filepath, transform=train_transform)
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
    val_dataset = KaggleDR_DataSet(label_file=config.cfg.data.val_label, image_path=config.cfg.data.val_image_path,
                              **config.cfg.data.filepath, transform=val_transform)
    val_dataloader = DataLoader(dataset=val_dataset, **config.cfg.data.loader, collate_fn=collate_fn, shuffle=False)

    import torch.optim as optim
    optimizer = optim.SGD(model.parameters(), **config.cfg.optimizer.params)

    warm_epoch = config.cfg.train_strategy.warm_epoch
    warmup_scheduler = WarmUpLR(optimizer, len(train_dataloader) * warm_epoch)
    scheduler = LrScheduler(optimizer)

    # resume
    begin_epoch = 0
    if config.cfg.model.resume_from:
        resume_states = torch.load(config.cfg.model.resume_from)
        model.load_state_dict(resume_states['model'])
        optimizer.load_state_dict(resume_states['optimizer'])
        begin_epoch = resume_states["epoch"]
    # # CAM
    # num_rois = int(math.pow(config.cfg.model.config.vit_image_size, 2))
    # get_rois = GetRoIs(model=model, num=num_rois)
    start_time = time.time()
    for epoch in range(begin_epoch, config.cfg.train_strategy.resnet_epoch):
        # print(model.Joint_Factor)
        # train
        all_label, all_pred = [], []
        train_loss, val_loss = 0, 0
        model.Joint = "cnn"
        for i, items in enumerate(tqdm(train_dataloader)):
            # ###########CAM##########
            # model.Joint = False
            # model.rois = get_rois(items[0], items[2])
            # model.Joint = True
            # ########################
            pred, label, batch_loss = train_step(model, optimizer, loss_function, items, device)
            # warm up
            if warm_epoch > epoch:
                warmup_scheduler.step()

            all_pred.extend(pred.tolist())
            all_label.extend(label.tolist())
            train_loss += batch_loss
        train_loss = float(train_loss / (i + 1))
        train_acc, train_kappa, train_f1score, per_class_train = metrics(all_pred, all_label)

        # 节省时间，5个epoch验证一次
        if epoch % 5 != 0:
            print("---------- epoch %d completed ---------- t=%.1fm" % (epoch, (time.time() - start_time) / 60))
            print("Training set: Loss: {:.2f}  Acc: {:.2f}  Kappa: {:.2f}  f1score: {:.2f}  PerClass_Acc: {}"
                  .format(train_loss, train_acc, train_kappa, train_f1score, per_class_train))
        else:
            # val
            all_label.clear()
            all_pred.clear()
            for i, items in enumerate(tqdm(val_dataloader)):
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



