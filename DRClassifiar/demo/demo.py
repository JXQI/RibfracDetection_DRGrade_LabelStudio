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
from models.get_rois_prior import GetRoIs
import math
import cv2

def val_step(model, img, device):
    model.eval()
    with torch.no_grad():
        image = img.to(device)
        output = model(image)
        pred = torch.softmax(output, 1)
        _, pred_label = torch.max(pred, 1)
    return output, pred_label

def main(config, checkpoint, img_file):
    model_name = config.cfg.model.model_name
    model_config = config.cfg.model.config
    device = torch.device(device=config.cfg.device[0])
    model = resnet(model_name=model_name, pretrained=False, **model_config)
    model.load_state_dict(torch.load(checkpoint))
    model.to(device=device)

    val_transform = config.cfg.val_transfomer.transform
    img = cv2.imread(img_file)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    transformed = val_transform(image=img)
    img = transformed["image"]
    img = torch.unsqueeze(img, dim=0)  # (B, C, H , W)

    target_layer = [model.layer2[-1]]
    num_rois = int(math.pow(config.cfg.model.config.vit_image_size, 2))
    get_rois = GetRoIs(model=model, target_layer=target_layer, num=num_rois, show=False, out_dir="demo")
    model.Joint = "cam"
    model.rois = get_rois(img, [img_file.split("/")[-1]])

    model.Joint = "cnn"
    cnn_ouput, cnn_pred = val_step(model, img, device)

    model.Joint = "union"
    union_ouput, union_pred = val_step(model, img, device)

    print(model.Joint_Factor)
    print("cnn: {} , union: {}".format(cnn_ouput, union_ouput))
    print("cnn_pred: {}, union_pred: {}".format(cnn_pred, union_pred))



if __name__=="__main__":
    torch.multiprocessing.set_start_method('spawn', force=True)  # good solution !!!!

    parser = ArgumentParser()
    parser.add_argument("config", help="File with networks parameters")
    parser.add_argument("checkpoint", help="checkpoint file")
    parser.add_argument("img", help="img file")
    args = parser.parse_args()

    config = Config(filename=args.config)

    main(config=config, checkpoint=args.checkpoint, img_file=args.img)



