import torch
import json
import random
import numpy as np
from time import time
from argparse import ArgumentParser

from datasets.dataset_pad_union import Dataset, PadCollate
from utils.logger import EarlyStopping, Logger, LrScheduler
from mmcv import ProgressBar
from models.relationNet import ViT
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
    per_class_acc = np.round(per_class_acc, 4)
    auc_roc = roc_auc_score(all_label, all_scores)
    return acc, kappa, f1score, auc_roc, per_class_acc.tolist()


def training_step(model, optimizer, criterion1, criterion2, input_img1, input_img2, img_label):
    model.train()
    optimizer.zero_grad()

    input_img1 = input_img1.permute(0, 3, 1, 2)
    input_img2 = input_img2.permute(0, 3, 1, 2)
    # print(input_img1.size(), input_img2.size())
    # print("--------")
    # print(input_img1.size(), img_label.size())
    pred, pred2 = model.forward((input_img1, input_img2))
    ################by jinxiaoqiang####################
    loss1 = criterion1(pred, img_label)
    img_label_mse = img_label.unsqueeze(dim=-1).float()
    loss2 = criterion2(pred2, img_label_mse)
    loss = loss1 + 0.2*loss2
    loss.backward()
    optimizer.step()

    ######by jinxiaoqiang ###########
    # Count statistics
    pred = torch.softmax(pred, 1)
    score = pred[:, 1]
    _, pred_label = torch.max(pred, 1)

    return pred_label, img_label, loss, score

def val_step(model, criterion1, criterion2, input_img1, input_img2, img_label):
    model.eval()
    with torch.no_grad():
        input_img1 = input_img1.permute(0, 3, 1, 2)
        input_img2 = input_img2.permute(0, 3, 1, 2)

        pred, pred2 = model.forward((input_img1, input_img2))
        ################by jinxiaoqiang####################
        loss1 = criterion1(pred, img_label)
        img_label_mse = img_label.unsqueeze(dim=-1).float()
        loss2 = criterion2(pred2, img_label_mse)
        loss = loss1 + loss2
        ###################################################
        pred = torch.softmax(pred, 1)
        score = pred[:, 1]
        _, pred_label = torch.max(pred, 1)

    return pred_label, img_label, loss, score


def main(config, params, dataset, detector):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    input_length = params['input_size'] * params['input_size']
    input_channel1 = params['channel']
    input_channel2 = params['channel2']

    start = time()
    print("Loading train dataset...")
    train_dataset = Dataset("./data/preprocessed/preprocessed_train_{}_coco_{}patchesfeats.pt".format(dataset, detector),
                            "./data/preprocessed/preprocessed_train_{}_coco_{}patchscores.pt".format(dataset, detector),
                            input_length=input_length
                            )
    torch.cuda.empty_cache()

    print("Loading validation set...")
    val_dataset = Dataset("./data/preprocessed/preprocessed_valid_{}_coco_{}patchesfeats.pt".format(dataset, detector),
                          "./data/preprocessed/preprocessed_valid_{}_coco_{}patchscores.pt".format(dataset, detector),
                          input_length=input_length
                          )
    torch.cuda.empty_cache()
    print("Loaded validation set. (t=%.1f seconds)" % (time() - start))

    val_params = {
        "batch_size": params["val_batch_size"],
        "collate_fn": PadCollate(input_length=input_length, channel1=input_channel1, channel2=input_channel2)
    }
    val_dataloader = torch.utils.data.DataLoader(val_dataset, **val_params)

    train_params = {
        "batch_size": params["batch_size"],
        "shuffle": True,
        "collate_fn": PadCollate(shuffle_rate=params["shuffle_rate"], input_length=input_length,
                                 channel1=input_channel1, channel2=input_channel2),
    }
    sampler = None
    train_dataloader = torch.utils.data.DataLoader(train_dataset, **train_params, sampler=sampler)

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
        channels=params['channel'],
        channels2=params['channel2']
    )
    model.to(device)
    weight = torch.tensor(params['weight'], device="cuda:0")
    criterion1 = torch.nn.CrossEntropyLoss(weight=weight)
    # criterion1 = LabelSmoothLoss(0.2)
    criterion2 = torch.nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    scheduler = LrScheduler(optimizer)
    logger = Logger(config, params, dataset=dataset)

    for epoch in range(params["n_epochs"]):
        loss = 0
        all_label, all_pred, all_scores = [], [], []
        prog_bar = ProgressBar(len(train_dataloader))
        for i, (input_batch, img_label_batch) in enumerate(train_dataloader):  # add by jinxiaoqiang
            input_img1 = input_batch[0].reshape(-1, params['input_size'], params['input_size'], params['channel'])
            input_img2 = input_batch[1].reshape(-1, params['input_size'], params['input_size'], params['channel2'])
            pred, label, batch_loss, scores = \
                training_step(model, optimizer, criterion1, criterion2, input_img1, input_img2, img_label_batch)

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
        for i, (input_batch, img_label_batch) in enumerate(val_dataloader):
            input_img1 = input_batch[0].reshape(-1, params['input_size'], params['input_size'], params['channel'])
            input_img2 = input_batch[1].reshape(-1, params['input_size'], params['input_size'], params['channel2'])
            pred, label, batch_loss, scores = \
                val_step(model, criterion1, criterion2, input_img1, input_img2, img_label_batch)
            all_pred.extend(pred.tolist())
            all_label.extend(label.tolist())
            all_scores.extend(scores.tolist())

            val_loss += batch_loss
        # print(sum(all_label))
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
    parser.add_argument("detector", help="Architecture")

    args = parser.parse_args()

    with open(args.config) as json_file:
        params = json.load(json_file)

    main(args.config, params, args.dataset, args.detector)
