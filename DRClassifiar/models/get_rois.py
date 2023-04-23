import copy

from pytorch_grad_cam import LayerCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import cv2
import numpy as np
import torch
from skimage.measure import label, regionprops
import mmcv
import os

class GetRoIs:
    def __init__(self, model, target_layer=None, num=1, show=False, out_dir=None):
        if target_layer is None:
            target_layer = [model.layer2[-1]]
        self.cam = LayerCAM(model=model, target_layers=target_layer, use_cuda=True)
        self.num = num
        self.show = show
        self.out_dir = out_dir

    def __call__(self, input, image_name):
        grayscale_cams = self.cam(input_tensor=input)
        rgb_img = mmcv.tensor2imgs(input, mean=(123.675, 116.28, 103.53), std=(58.395, 57.12, 57.375))
        batch_boxes = []
        for index in range(len(grayscale_cams)):
            grayscale_cam = grayscale_cams[index]
            boxes, mask = self.get_boxes_from_mask(grayscale_cam, rgb_img[index])
            # 只选择面积最大的50个(1.最显著的区域, 2.提高ROI速度, 3.补齐时候避免出错)
            boxes = boxes[:self.num]
            select_boxes = copy.deepcopy(boxes)
            # [(x1,y1,x2,y2,area)->(area,x1,y1,x2,y2)]
            # print(boxes.shape)
            # print(image_name[index])
            select_boxes[:, [0, 1, 2, 3, 4]] = select_boxes[:, [4, 0, 1, 2, 3]]
            select_boxes[:, 0] = 0
            tensor_boxes = torch.tensor(select_boxes, dtype=torch.float32).cuda()
            batch_boxes.append(tensor_boxes)  # list(list(ndarry))
            # show
            self.show_cam(rgb_img=rgb_img[index]/255, grayscale_cam=grayscale_cam, boxes=boxes, img_name=image_name[index],
                      mask=mask, show=self.show, out_dir=self.out_dir)
        return batch_boxes

    def show_cam(self, rgb_img, grayscale_cam, boxes, img_name, mask, out_dir="test", show=False):
        visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=False)
        imgwithbox = mmcv.imshow_bboxes(rgb_img, boxes, show=False)
        if show:
            cv2.imshow("{}_cam".format(img_name), visualization)
            cv2.imshow("{}_box".format(img_name), imgwithbox)
            cv2.imshow("{}_mask".format(img_name), mask)
            cv2.waitKey()
        if out_dir:
            if not os.path.exists(out_dir):
                os.mkdir(out_dir)
            out_img = np.vstack([visualization, imgwithbox])
            cv2.imwrite(os.path.join(out_dir, img_name), out_img)

    def get_boxes_from_mask(self, mask, img, threshold=0.2):
        """
        从生成的显著图mask得到boxes
        Args:
            img: RGB
            mask: RGB

        Returns:
            ndarry: (k, 5)-----(xmin, ymin, xmax, ymax, mask_area)
        """
        gray_mask = np.uint8(255 * mask)

        threshold = threshold
        mask_threshold = np.copy(gray_mask)
        max_pixelVal = np.max(mask_threshold * threshold)
        mask_threshold[mask_threshold >= max_pixelVal] = 255
        mask_threshold[mask_threshold < max_pixelVal] = 0

        # get boxes
        boxes = []
        label_image = label(mask_threshold, connectivity=1)
        probs = regionprops(label_image)
        for prob in probs:
            xmin, ymin, xmax, ymax = prob.bbox
            # 过滤特别低质量框和黑框
            if (xmax - xmin) < 5 or (ymax - ymin) < 5:
                continue
            bbox = np.array([ymin, xmin, ymax, xmax, prob.area])
            img_area_box = img[xmin:xmax, ymin:ymax, :]
            # if np.max(img_area_box) <= 20:
            #     continue
            boxes.append(bbox)
        boxes.sort(key=lambda x: x[-1], reverse=True)
        boxes = np.array(boxes)
        return boxes, mask_threshold
