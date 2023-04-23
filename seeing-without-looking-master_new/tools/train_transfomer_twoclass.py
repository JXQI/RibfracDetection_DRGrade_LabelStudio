import torch
import json
import random
import numpy as np
from time import time
from argparse import ArgumentParser

from datasets.dataset_pad import Dataset, PadCollate
from utils.logger import EarlyStopping, Logger, LrScheduler
from mmcv import ProgressBar
from vit_pytorch import ViT
from sklearn.metrics import cohen_kappa_score, accuracy_score, \
    f1_score, confusion_matrix, roc_auc_score
from losses.label_smooth_loss import LabelSmoothLoss

def metrics(all_pred, all_label, all_scores):
    # 分类指标
    kappa = cohen_kappa_score(all_label, all_pred, weights="quadratic")
    f1score = f1_score(all_label, all_pred, average="micro")
    acc = accuracy_score(all_label, all_pred)
    confusion = confusion_matrix(all_label, all_pred, normalize='true')
    per_class_acc = np.diagonal(confusion)
    per_class_acc = np.round(per_class_acc, 2)
    auc_roc = roc_auc_score(all_label, all_scores)
    # auc_roc = 0
    return acc, kappa, f1score, auc_roc, per_class_acc.tolist()

def training_step(model, optimizer, criterion, input_img, img_label):
    model.train()
    optimizer.zero_grad()
    input_img = input_img.permute(0, 3, 1, 2)
    pred = model.forward(input_img)
    ################by jinxiaoqiang####################
    loss = criterion(pred, img_label)
    ###################################################
    # print('\n',loss)
    loss.backward()
    optimizer.step()

    ######by jinxiaoqiang ###########
    # Count statistics
    pred = torch.softmax(pred, 1)
    score = pred[:, 1]
    _, pred_label = torch.max(pred,1)

    return pred_label, img_label, loss, score

def val_step(model, criterion, input_img, img_label):
    model.eval()
    with torch.no_grad():
        input_img = input_img.permute(0, 3, 1, 2)
        pred = model.forward(input_img)
        ################by jinxiaoqiang####################
        loss = criterion(pred, img_label)
        ###################################################
        pred = torch.softmax(pred, 1)
        score = pred[:, 1]
        _, pred_label = torch.max(pred,1)

    return pred_label, img_label, loss, score


def main(config, params, dataset):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 读取数据加载的参数
    input_length = params['input_size'] * params['input_size']
    input_channel = params['channel']

    start = time()
    print("Loading train dataset...")
    train_dataset = Dataset("./data/preprocessed/preprocessed_train_{}.pt".format(dataset),
                            input_length=input_length)
    torch.cuda.empty_cache()

    print("Loading validation set...")
    val_dataset = Dataset("./data/preprocessed/preprocessed_valid_{}.pt".format(dataset),
                          input_length=input_length)
    torch.cuda.empty_cache()
    print("Loaded validation set. (t=%.1f seconds)" % (time() - start))

    val_params = {
        "batch_size": params["val_batch_size"],
        "collate_fn": PadCollate(input_length=input_length, channel=input_channel)
        }
    train_params = {
        "batch_size": params["batch_size"],
        "shuffle": True,
        "collate_fn": PadCollate(shuffle_rate=params["shuffle_rate"],
                                 input_length=input_length, channel=input_channel)
    }
    # sampler_weight = [1/3133, 1/315] 
    # sampler = weight_sampler(train_dataset, sampler_weight)
    sampler = None
    train_dataloader = torch.utils.data.DataLoader(train_dataset, **train_params, sampler=sampler)
    val_dataloader = torch.utils.data.DataLoader(val_dataset, **val_params)

    # Train loop
    model = ViT(
        image_size=params['input_size'],
        patch_size=1,
        num_classes=params['num_classes'],
        dim=1024,
        depth=params['depth'],  # 6
        heads=params['heads'],  # 16
        mlp_dim=2048,
        dropout=params['dropout'],
        emb_dropout=params['emb_dropout'],
        channels=params['channel']
    )
    model.to(device)
    weight = torch.tensor(params['weight'], device="cuda:0")
    criterion = torch.nn.CrossEntropyLoss(weight=weight)
    # criterion = LabelSmoothLoss(0.2)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    scheduler = LrScheduler(optimizer)
    logger = Logger(config, params, dataset=dataset)

    for epoch in range(params["n_epochs"]):
        loss = 0

        all_label, all_pred, all_scores = [], [], []
        prog_bar = ProgressBar(len(train_dataloader))
        for i, (input_batch, target_batch, img_label_batch, lengths) in enumerate(train_dataloader):  # add by jinxiaoqiang
            input_batch = input_batch.reshape(-1, params['input_size'], params['input_size'], params['channel'])
            pred, label, batch_loss, scores = training_step(
                model, optimizer, criterion, input_batch, img_label_batch)

            all_pred.extend(pred.tolist())
            all_label.extend(label.tolist())
            all_scores.extend(scores.tolist())
            loss += batch_loss
            prog_bar.update()

        train_acc, train_kappa, train_f1score, train_auc_roc, per_class_train = metrics(all_pred, all_label, all_scores)
        loss = float(loss / (i + 1))

        all_label.clear()
        all_pred.clear()
        all_scores.clear()
        val_loss = 0
        for i, (input_batch, target_batch, img_label_batch, lengths) in enumerate(val_dataloader):
            input_batch = input_batch.reshape(-1, params['input_size'], params['input_size'], params['channel'])
            pred, label, batch_loss, scores = val_step(model, criterion, input_batch, img_label_batch)
            all_pred.extend(pred.tolist())
            all_label.extend(label.tolist())
            all_scores.extend(scores.tolist())
            val_loss += batch_loss
        val_loss = float(val_loss / (i + 1))
        val_acc, val_kappa, val_f1score, val_auc_roc, per_class_val = metrics(all_pred, all_label, all_scores)

        ########### by jinxiaoqiang##############
        # Evaluate the AP on the validation set
        model.eval()
        if params["lr_scheduler"]:
            scheduler.step(val_loss)

        # Logging and early stopping
        logger.epoch(model, loss, train_auc_roc, per_class_train,
                     val_loss, val_auc_roc, per_class_val,
                     optimizer.param_groups[0]["lr"])

    logger.close()
    print(config)


if __name__ == "__main__":    
    # Set random seeds
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)

    parser = ArgumentParser()
    parser.add_argument("config", help="File with networks parameters in .cfg format")
    parser.add_argument("dataset", help="dataset name")

    args = parser.parse_args()

    with open(args.config) as json_file:
        params = json.load(json_file)

    main(args.config, params, args.dataset)
