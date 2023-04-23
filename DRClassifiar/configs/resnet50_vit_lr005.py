import torch
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2

model = dict(
    model_name="resnet50",
    pretrained="weights/resnet50-19c8e357.pth",
    resume_from=None,
    config=dict(
          num_classes=6,
          vit_image_size=1,
          channel=512,
          depth=1,
          head=1,
          joint_factor=None,
          joint=None,
          rois=None,
          shuffle_rate=0.75,
          roi_output_size=1,
          spatial_scale=1.0/8,
          sampling_ratio=0
        )
)
Joint = dict(
    Joint=False,
    Joint_Factor=[0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
)

mean = [123.675, 116.28, 103.53],  # 这里通过__dict__调用之后会变成(mean,), 所以后边调用先用mean[0]保证程序通过
std = [58.395, 57.12, 57.375],
get_roi = dict(
    rois_number=4,
    mean=mean[0],
    std=std[0],
    cam="LayerCAM",
    target_layer=2,
    show=False,
    out_dir="./img_cam",
    threshold=0.1,
    area_thread=20
)

device = "cuda:0",
loss = dict(
    loss="ce_loss",
    weight=None
),
optimizer = dict(
    type="sgd",
    params=dict(
        lr=0.005, momentum=0.9, weight_decay=0.001
    )
)

train_transfomer = dict(
    transform=A.Compose([
        A.Resize(256, 256),
        A.RandomResizedCrop(224, 224),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Blur(p=0.3),
        A.CLAHE(p=0.3),
        A.ColorJitter(p=0.3),
        A.CoarseDropout(max_holes=12, max_height=20, max_width=20, p=0.3),
        A.IAAAffine(shear=30, rotate=0, p=0.2, mode="constant"),
        A.Normalize(),
        ToTensorV2
    ])
)
val_transfomer = dict(
    transform=A.Compose([
        A.Resize(224, 224),
        A.Normalize(),
        ToTensorV2
    ])
)
# train_transfomer = \
#     transforms.Compose([
#         # transforms.RandomResizedCrop(size=224, scale=(0.7, 1.0)),
#         # transforms.Resize(self.image_size, interpolation=2),
#         # transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), \
#         # transforms.ColorJitter(brightness=32. / 255., saturation=0.5, hue=0.01),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=mean[0], std=std[0])
#         ])
# val_transfomer = \
#     transforms.Compose([
#         # transforms.RandomResizedCrop(size=224, scale=(0.7, 1.0)),
#         # transforms.Resize(self.image_size, interpolation=2),
#         # transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), \
#         # transforms.ColorJitter(brightness=32. / 255., saturation=0.5, hue=0.01),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=mean[0], std=std[0])
#         ])

data = dict(
    filepath=dict(
        data_prefix="./data/DDR",
    ),
    imgsize=(256, 256),
    train_image_path="train_1024",
    val_image_path="valid_1024",
    test_image_path="test_1024",
    train_label="train.txt",
    val_label="valid.txt",
    test_label="test.txt",

    loader=dict(
        batch_size=64,
        num_workers=4,
        pin_memory=True
    ),
    sampler_weight=[1/3133, 1/315, 1/2238, 1/118, 1/456, 1/575]
)

train_strategy = dict(
    resnet_epoch=100,
    vit_epoch=10,
    union_epoch=10,
    warm_epoch=5,  # warm up
    lr_scheduler=True  # Dynamic learing rate
)
