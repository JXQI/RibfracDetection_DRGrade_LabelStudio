dataset_type = 'CocoFmtDataset'
data_root = 'data/tiny_set/'
size = (640, 640)  # sub size
overlap = (100, 100)
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    # dict(type='Resize', img_scale=(1333, 800), keep_ratio=True),
    # dict(type='Albu', transforms=albu_transformer),
    dict(type='Resize', scale_factor=[1.0], keep_ratio=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels', 'gt_bboxes_ignore', 'gt_masks']),
]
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
            # dict(type='Albu', transforms=albu_transformer),
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='Pad', size_divisor=32),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ])
]
data = dict(
    samples_per_gpu=8,
    workers_per_gpu=1,
    train=dict(
            type=dataset_type,
            # ann_file=data_root + 'SignleImage.json',
            ann_file=data_root + 'instances_MA_train2017.json',
            img_prefix=data_root + 'A. Segmentation/1. Original Images/a. Training Set_preprocess',
            pipeline=train_pipeline,
            # add here
            corner_kwargs=dict(
                max_tile_size=size,
                tile_overlap=overlap,
                # bbox's area in sub image >= area_keep_ratio will keep
                area_keep_ratio=0.3,
                # cliped bbox's size and area > th will keep
                size_th=2,
                area_th=4
            ),
            # train_ignore_as_bg=False,
        ),
    val=dict(
        type=dataset_type,
        # ann_file=data_root + 'SignleImage.json',
        ann_file=data_root + 'instances_MA_test2017.json',
        img_prefix=data_root + 'A. Segmentation/1. Original Images/b. Testing Set_preprocess',
        pipeline=test_pipeline,
    ),
    test=dict(
        type=dataset_type,
        ann_file=data_root + 'instances_MA_test2017.json',
        img_prefix=data_root + 'A. Segmentation/1. Original Images/b. Testing Set_preprocess',
        pipeline=test_pipeline))

check = dict(stop_while_nan=True)  # add by hui

# origin coco eval
# evaluation = dict(interval=4, metric='bbox')

# tiny bbox eval with IOD
evaluation = dict(
    interval=1, metric=['bbox', 'segm'],
    iou_thrs=[0.25, 0.5, 0.75],  # set None mean use 0.5:1.0::0.05
    proposal_nums=[1000],
    cocofmt_kwargs=dict(
        ignore_uncertain=True,
        use_ignore_attr=True,
        use_iod_for_ignore=True,
        iod_th_of_iou_f="lambda iou: iou",  #"lambda iou: (2*iou)/(1+iou)",
        cocofmt_param=dict(
            evaluate_standard='tiny',  # or 'coco'
            # iouThrs=[0.25, 0.5, 0.75],  # set this same as set evaluation.iou_thrs
            # maxDets=[200],              # set this same as set evaluation.proposal_nums
        )
    )
)
