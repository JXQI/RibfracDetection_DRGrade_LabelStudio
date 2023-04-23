import numpy as np

from mmdet.datasets.cocofmt_segment import CocoFmtSegmentDataset
import mmcv
from pycocotools.cocoeval import COCOeval as _COCOeval
from tqdm import tqdm
COCOeval = _COCOeval



if __name__=="__main__":
    anno = "/Users/jinxiaoqiang/Desktop/TOV_mmdetection/data/tiny_set/instances_MA_test2017.json"
    result_files = "work_dirs/mask_rcnn_r50_fpn_2x_Ma/detection_results.segm.json"
    img_norm_cfg = dict(
        mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
    test_pipeline = [
        dict(type='LoadImageFromFile'),
        dict(
            type='MultiScaleFlipAug',
            # img_scale=(4288, 2848),
            # type='CroppedTilesFlipAug',
            # tile_shape=(640, 640),  # sub image size by cropped
            # tile_shape=size,  # sub image size by cropped
            # tile_overlap=overlap,
            scale_factor=[1.0],

            flip=False,
            transforms=[
                dict(type='Resize', keep_ratio=True),
                dict(type='RandomFlip'),
                dict(type='Normalize', **img_norm_cfg),
                dict(type='Pad', size_divisor=32),
                dict(type='ImageToTensor', keys=['img']),
                dict(type='Collect', keys=['img']),
            ])
    ]
    dataset = CocoFmtSegmentDataset(anno, pipeline=test_pipeline)
    predictions = mmcv.load(result_files)
    for x in predictions:
        x.pop('bbox')
    cocoGt = dataset.coco
    cocoDt = cocoGt.loadRes(predictions)
    mask = []
    dmask = []
    # 单张图像
    # for imgid in cocoGt.getImgIds():
    #     imgname = cocoGt.dataset["images"][imgid]["file_name"]
    #     anns = cocoGt.getAnnIds(imgIds=imgid)
    #     # 学习map的用法
    #     for annid in anns:
    #         ann = cocoGt.loadAnns(annid)[0]
    #         ann_mask = cocoGt.annToMask(ann)
    #         mask.append(ann_mask[..., None])
    #     print(imgname)
    #     danns = cocoDt.getAnnIds(imgIds=imgid)
    #     for annid in danns:
    #         dann = cocoDt.loadAnns(annid)[0]
    #         dann_mask = cocoDt.annToMask(dann)
    #         dmask.append(dann_mask[..., None])
    #     break
    # mask = np.concatenate(mask, axis=2)
    # dmask = np.concatenate(dmask, axis=2)
    # print(mask.shape, dmask.shape)
    # mask = np.sum(mask, axis=2)
    # dmask = np.sum(dmask, axis=2)
    # print(mask.shape, dmask.shape)
    #
    # tp = (mask*dmask).sum()
    # fp = dmask.sum() - tp
    # fn = mask.sum() - tp
    # ppv = tp / (tp + fp)
    # sensitivity = tp / (tp + fn)
    # # specificity = tn / (tn + fp)
    # dice = (2 * tp) / (2 * tp + fp + fn)
    # print("ppv={},sensitivity={}, dice={}".format(ppv, sensitivity, dice))
    # # save mask
    # mask[mask > 0] = 255
    # dmask[dmask > 0] = 255
    # mmcv.imwrite(mask, "{}_mask.png".format(imgname.split(".")[0]))
    # mmcv.imwrite(dmask, "{}_segm.png".format(imgname.split('.')[0]))
    # # cocoEval = COCOeval(cocoGt, cocoDt, "segm")

    # 整体
    tp_ = 0
    fp_ = 0
    fn_ = 0
    dices_ = []
    for imgid in tqdm(cocoGt.getImgIds()):
        imgname = cocoGt.dataset["images"][imgid]["file_name"]
        anns = cocoGt.getAnnIds(imgIds=imgid)
        ann = cocoGt.loadAnns(anns)
        mask = sum(map(cocoGt.annToMask, ann))

        danns = cocoDt.getAnnIds(imgIds=imgid)
        dann = cocoDt.loadAnns(danns)
        dmask = sum(map(cocoDt.annToMask, dann))
        print(dmask.shape, imgname)

        tp = (mask * dmask).sum()
        fp = dmask.sum() - tp
        fn = mask.sum() - tp
        tp_ += tp
        fp_ += fp
        fn_ += fn
        dices_.append(2*tp/(2*tp+fp+fn))

        # b保存生成的mask
        # mask[mask > 0] = 255
        # mmcv.imwrite(mask, "{}_mask.png".format(imgname.split(".")[0]))
        # break

    re = dict(all_pixel_dice = 2*tp_/(2*tp_+fp_+fn_), mean_dice=np.mean(dices_))
    print(re)
