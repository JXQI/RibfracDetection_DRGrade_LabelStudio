import torch
import time
import os
import argparse
import sys
from helper_crop import Helper
from mmcv import ProgressBar
import numpy as np
from os.path import join
import mmcv
from test_model_twoclasses_patches_feats import PatchScores

# coco_categories = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]
#########by jinxiaoqiang##########
coco_categories = [0, 1, 2, 3]
#################################

def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess a set of detections in JSON format into a dict of input/target tensor pairs")
    parser.add_argument("--dataset", help="which dataset to preprocess: val2017, train2017 or test-dev2017", type=str)
    parser.add_argument("architecture", help="architecture of the baseline model", type=str)
   
    parser.add_argument("checkpoint", help="checkpoint")
    
    args = parser.parse_args()
	
    return args


def to_one_hot(category_id, num_labels=4):
    """ Returns a one-hot encoded list for category_id (1-90) out of 80 classes
    First convert the category_id into the corresponding index (0-79), then create vector

    Args: 
        cat_id: category_id of the class
        num_labels: number of categories (default: 80)
    Returns
        list
    """
    index = coco_categories.index(category_id)
    return [0 if i != index else 1 for i in range(num_labels)]


def get_tensors(img_id, helper, device, method='gt', target_confidence='iou'):
    input_ = input_tensor(img_id, helper, device)    
    ############by jin###################
    target=helper.get_label(img_id)
    target=torch.tensor(int(target))
    #####################################
    # target = rescoring(
    #     helper.get_detections(img_id),
    #     helper.get_annotations(img_id),
    #     method,
    #     target_confidence,
    # )
    # global no_tps, w_tps
    # global tps, fps
    # if (target.sum() == 0):
    #     no_tps += 1
    # else:
    #     w_tps += 1
    # tps += (target != 0).sum()
    # fps += (target == 0).sum()
    return input_, target


def get_tensors_no_target(img_id, helper, device,i=0):
    input_ = input_tensor(img_id, helper, device)
    if isinstance(input_, torch.Tensor):
        target = torch.zeros((input_.size(0), 1), device=device)
        ################by jinxiaoqiang##############
        if input_.size(0)==1: # 没有检测到,补充的box
            target.fill_(-1)
        #############################################
    else:
        target = None
    ############by jin###################
    image_label = helper.getImageLabel_ById(img_id)
    # image_label = helper.get_img_label(i)  # TODO 平衡后的数据根据索引获取标签(需要在生成标注的时候就注明img_id
    # 现在这种方式,i和img_id不一定是对应的,因为检测的顺序不一定是固定的,也可能是乱序的# )
    image_label = torch.tensor(int(image_label))
    #####################################
    return input_, target, image_label


def Crop(img, boxes, device):
    img_crop = mmcv.imcrop(img, boxes)
    return img_crop


def input_tensor(img_id, helper, device, dtype=torch.float):
    """ Generates the input tensor for all detections in an image.
    
    For each bbox, the input tensor is the concatenation of the bbox 
    confidence score, the predicted label (one-hot encoded) and the bbox
    coordinates
    
    Args:
        img_id: id of the image.
        helper:
        device:
    
    Returns:
        A tensor of shape (n_detections, 85)      
    """
    dets = helper.get_detections(img_id)
    if len(dets) == 0:
        ##########by jinxiaoqiang################
        # 默认值,-1,为了和类别不冲突
        dets=[{"image_id":img_id,"bbox":[0,0,0,0],"score":0,"category_id":-1}]
        print(img_id)
        #########################################
        # return
        
    # sort detections by confidence score
    dets.sort(key=lambda det: det["score"], reverse=True)

    W, H = helper.images[img_id]["width"], helper.images[img_id]["height"]
    imgpath = "/home/u2018170040/jinxiaoqiang/data/MyMessidor"
    imgname = helper.images[img_id]["file_name"]
    image_array = mmcv.imread(join(imgpath, imgname))
    crops_list = []

    inputs = []
    bboxes = []
    labels = []
    scores = []
    for det in dets:
        score = torch.tensor([det["score"]], dtype=dtype, device=device)
        label = torch.tensor(to_one_hot(det["category_id"]), dtype=dtype, device=device)
        x, y, w, h = det["bbox"]
        
        xcenter = x+w//2
        ycenter = y-h//2
        # print(x, y, w ,h, xcenter, ycenter)
        crop_size=128
        crop_x1 = max(0, xcenter-crop_size/2)
        crop_x2 = min(W, xcenter+crop_size/2)
        crop_y1 = max(0, ycenter-crop_size/2)
        crop_y2 = min(H, ycenter+crop_size/2)
        crop_box = np.array([crop_x1, crop_y1, crop_x2, crop_y2])
        crops_list.append(crop_box)
         
        bbox = [x / W, y / H, w / W, h / H]  # TODO: experiment different bbox parameterizations
        bbox = torch.tensor(bbox, dtype=dtype, device=device)
        bboxes.append(bbox)
        labels.append(label)
        scores.append(score)

    crop_imgs = Crop(image_array, np.array(crops_list), device)
    # print("\n")
    # print(len(scores), len(labels), len(bboxes), len(crop_imgs))
    
    for i in range(len(crop_imgs)):
        patch_score, avg_feats = patch_scores(crop_imgs[i])
        # input_ = torch.cat((scores[i], labels[i], bboxes[i], patch_score))
        input_ = avg_feats.view(-1)
        # print(input_.size())
        inputs.append(input_)
    # stack inputs
    inputs = torch.stack(inputs)
    # print(inputs.size())

    return inputs


if __name__ == "__main__":
    args = parse_args()
    path_dets = "data/detections/detections_" + args.dataset + "_" + args.architecture + ".json"
    path_anns = "data/annotations/instances_" + args.dataset + ".json"
    outfile = "data/preprocessed/preprocessed_" + args.dataset + "_" + args.architecture + "patchesfeats.pt"

    assert os.path.exists(path_dets), "Detections path {} does not exist".format(path_dets)
    if os.path.exists(outfile):
        print("Outfile {} already exists. Overwrite? (y/n): ".format(outfile))
        reply = str(input()).lower().strip()
        if reply[0] == 'y':
            pass
        else:
            print("Aborting.")
            sys.exit(0)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    helper = Helper(path_anns=path_anns, path_dets=path_dets)

    # 配置renset50来对patch打分
    global patch_scores
    patch_scores = PatchScores(args.checkpoint, device)


    inputs, targets,img_labels = {}, {},{}

    prog_bar = ProgressBar(len(helper.detections))
    for i, img_id in enumerate(helper.detections):
        # print("--{}---{}".format(i,img_id))
        input_, target, img_label = get_tensors_no_target(img_id, helper, device, i)
        # only add if there are any detections
        if isinstance(input_, torch.Tensor):
            inputs[img_id] = input_
            targets[img_id] = target
            img_labels[img_id] = img_label

        prog_bar.update()

    print("\nPreprocessing done. Stats:")
    im = len(helper.images)
    dt = len(helper.detections)
    print("Images with no detections: {} out of {}. Percentage: {:.2f}%".format(im - dt, im, (im - dt) / im * 100))

    print("Saving tensors...")
    torch.save((inputs, targets, img_labels), outfile)  # add by jinxiaoqiang
    print("Done. Saved tensors to {}".format(outfile))
