import sys

import numpy as np
import torch
from argparse import ArgumentParser
from resnet import resnet50
import albumentations as A
from albumentations.pytorch import ToTensorV2

class PatchScores():
    def __init__(self, checkpoint, device):
        self.model = resnet50(num_classes=2)
        state_dict = torch.load(checkpoint)
        keys = list(state_dict.keys())
        for key in keys:
            if "tranfomer" in key:
                state_dict.pop(key)
            if "Joint_Factor" in key:
                state_dict.pop(key)
        self.model.load_state_dict(state_dict)
        self.device = torch.device(device=device)
        self.model.to(device=self.device)

        self.val_transform = A.Compose([
                A.Resize(128, 128),
                A.Normalize(),
                ToTensorV2(),
            ])

    def val_step(self, image):
        self.model.eval()
        with torch.no_grad():
            image = image.to(self.device)
            output, avg_feats = self.model(image)
            pred = torch.softmax(output, 1)
            score = pred[:, 1]

        return score, avg_feats
    def __call__(self, patch_img):
        patch_transformed = self.val_transform(image=patch_img)
        patch_img = patch_transformed["image"]
        patch_img = torch.unsqueeze(patch_img, dim=0)
        scores, avg_feats = self.val_step(patch_img)
        # print(scores)
        return scores, avg_feats

if __name__=="__main__":

    parser = ArgumentParser()
    parser.add_argument("checkpoint", help="checkpoint")
    args = parser.parse_args()

    patch_scores = PatchScores(args.checkpoint, device="cpu")
    img = np.zeros((128, 128, 3))
    patch_scores(img)


