from torchvision.ops import RoIAlign
import torch

class Get_RoIFeats:
    def __init__(self, output_size=1, spatial_scale=1.0/8, sampling_ratio=0):
        self.RoIAlign = RoIAlign(output_size=output_size, spatial_scale=spatial_scale, sampling_ratio=sampling_ratio)
    def __call__(self, feats, rois):
        """
        对每个batch得到ROI特征
        :param feats:
        :param rois:
        :return:
        """
        batch_rois_feat = []
        for index in range(len(feats)):
            feat = torch.unsqueeze(feats[index], dim=0).cuda()
            roi_feat = self.RoIAlign(feat, rois[index])
            batch_rois_feat.append(roi_feat)
        return batch_rois_feat