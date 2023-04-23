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
from torchvision.datasets import cifar, CIFAR10
from torch.utils.data import DataLoader
from dataset.DDR import DDR_DataSet, collate_fn
from utils.per_class import per_class
from utils.logger import Logger, LrScheduler
from utils.warmup import WarmUpLR
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score
from tqdm import tqdm


def train_step(train_dataloader, model, optimizer, loss_function, per_class_train,
               warmup_scheduler, warm_epoch, epoch):
    model.train()
    epoch_loss = 0
    all_label, all_pred = [], []
    for i, items in enumerate(tqdm(train_dataloader)):
        image, label, img_metas = items
        optimizer.zero_grad()
        output = model(image)
        loss = loss_function(output, label)
        loss.backward()
        optimizer.step()

        # warm up
        if warm_epoch > epoch:
            warmup_scheduler.step()

        pred = torch.softmax(output, 1)
        _, pred_label = torch.max(pred, 1)

        # 统计每个类别的准确率
        per_class_train.single_batch_per_class_accuary(pred_label, label)
        epoch_loss += loss
        all_pred.extend(pred_label.tolist())
        all_label.extend(label.tolist())
    # 分类指标
    kappa = cohen_kappa_score(all_label, all_pred, weights="quadratic")
    f1score = f1_score(all_label, all_pred, average="micro")
    acc = accuracy_score(all_label, all_pred)
    return epoch_loss/(i+1), acc, kappa, f1score


def val_step(val_dataloader, model, loss_function, per_class_val):
    model.eval()
    epoch_loss = 0
    all_label, all_pred = [], []
    with torch.no_grad():
        for i, items in enumerate(tqdm(val_dataloader)):
            image, label, img_metas = items
            output = model(image)
            loss = loss_function(output, label)

            pred = torch.softmax(output, 1)
            _, pred_label = torch.max(pred, 1)

            # 统计每个类别的准确率
            per_class_val.single_batch_per_class_accuary(pred_label, label)
            epoch_loss += loss
            all_pred.extend(pred_label.tolist())
            all_label.extend(label.tolist())
    # 分类指标
    kappa = cohen_kappa_score(all_label, all_pred, weights="quadratic")
    f1score = f1_score(all_label, all_pred, average="micro")
    acc = accuracy_score(all_label, all_pred)
    return epoch_loss/(i+1), acc, kappa, f1score


def main(config, logger):
    model_name = config.cfg.model.model_name
    pretrained = config.cfg.model.pretrained
    model_config = config.cfg.model.config
    device = torch.device(device=config.cfg.device[0])
    model = resnet(model_name=model_name, pretrained=pretrained, **model_config)
    if config.cfg.model.load_from:
        model.load_state_dict(torch.load(config.cfg.model.load_from))
    model.to(device=device)
    model.Joint = config.cfg.Joint.Joint
    model.Joint_Factor = torch.tensor(config.cfg.Joint.Joint_Factor, device=device)

    loss_function_handler = Loss_Function()
    loss_function = getattr(loss_function_handler, config.cfg.loss[0])

    train_transform = config.cfg.train_transfomer.transform
    train_dataset = DDR_DataSet(label_file=config.cfg.data.train_label, image_path=config.cfg.data.train_image_path,
                                **config.cfg.data.filepath, transform=train_transform, device=device,
                                imgsize=config.cfg.data.imgsize)
    train_dataloader = DataLoader(dataset=train_dataset, **config.cfg.data.loader, collate_fn=collate_fn, shuffle=True)
    val_transform = config.cfg.val_transfomer.transform
    val_dataset = DDR_DataSet(label_file=config.cfg.data.val_label, image_path=config.cfg.data.val_image_path,
                              **config.cfg.data.filepath, transform=val_transform, device=device,
                              imgsize=config.cfg.data.imgsize)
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

    for epoch in range(config.cfg.train_strategy.resnet_epoch):
        # 计算每类的准确率
        per_class_train = per_class()
        per_class_val = per_class()
        # train
        train_loss, train_acc, train_kappa, train_f1score = train_step(train_dataloader, model, optimizer, loss_function,
                                           per_class_train, warmup_scheduler, warm_epoch, epoch)
        # val
        val_loss, val_acc, val_kappa, val_f1score = val_step(val_dataloader, model, loss_function, per_class_val)

        # Dynamic learing rate
        model.eval()
        if config.cfg.train_strategy.lr_scheduler:
            scheduler.step(val_loss)

        # Logging and early stopping
        logger.epoch(model, train_loss, train_acc, train_kappa, train_f1score, per_class_train.get_results(),
                     val_loss, val_acc, val_kappa, val_f1score, per_class_val.get_results(),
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



