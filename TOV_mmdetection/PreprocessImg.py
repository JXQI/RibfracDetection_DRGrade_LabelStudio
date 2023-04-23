import os

import albumentations as A
import cv2
from os.path import join
import mmcv
from tqdm import tqdm
# Declare an augmentation pipeline
transform = A.Compose([
    A.CLAHE(clip_limit=2, tile_grid_size=(8, 8), p=1)
])

image_dir = 'data/tiny_set/' \
            'A. Segmentation/1. Original Images/a. Training Set'
new_image_dir = image_dir+"_preprocess"
mmcv.mkdir_or_exist(new_image_dir)

for img in tqdm(os.listdir(image_dir)):
    if img.endswith('.jpg'):
        imgname = img
        img = join(image_dir, img)
        # Read an image with OpenCV and convert it to the RGB colorspace
        image = cv2.imread(img)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Augment an image
        transformed = transform(image=image)
        transformed_image = transformed["image"]
        cv2.imwrite(join(new_image_dir, imgname), transformed_image)
