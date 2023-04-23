import asyncio
import os
from argparse import ArgumentParser

from mmdet.apis import (async_inference_detector, inference_detector,
                        init_detector, show_result_pyplot)
import mmcv
import torch
from os.path import join
from mmdet.apis.test_getfeats import Get_RoiFeats

def Detector(img, config, checkpoint, save_path, image_txt, score_thr=0.05, device='cuda:0'):
    """

    Args:
        img:
        config:
        checkpoint:
        save_path: 检测结果保存路径
        image_txt: img的图像级别标签
        score_thr:

    Returns:

    """
    model = init_detector(config, checkpoint, device=device)
    # test a single image
    image_name = os.path.basename(img).split('.')[0]
    output, data = inference_detector(model, img)
    result, feats = output
    show_result_pyplot(model, img, result[0], score_thr=score_thr,
                       out_file=join(save_path, image_name+"_detect.png"), show=True)
    # 保存检测结果
    get_roi_handle = Get_RoiFeats(output_file=join(save_path, image_name+".hdf5"), image_txt=image_txt, test=True)
    get_roi_handle.get_feats(data=data, results=result, feats=feats)


if __name__ == '__main__':
    img = "./demo/007-5803-300.jpg"
    config = "./configs2/TinyPerson/base/fcos_r50_caffe_fpn_gn-head_1x_TinyPerson640_ma.py"
    checkpoint = "./work_dirs/fcos_r50_caffe_fpn_gn-head_1x_TinyPerson640_ma/latest.pth"
    save_path = "./demo"
    image_txt = "/media/victoria/9c3e912e-22e1-476a-ad55-181dbde9d785/jinxiaoqiang/Mura/DDRdataset/DDR-dataset/DR_grading/valid.txt"

    Detector(img=img, config=config, checkpoint=checkpoint, save_path=save_path, image_txt=image_txt)
