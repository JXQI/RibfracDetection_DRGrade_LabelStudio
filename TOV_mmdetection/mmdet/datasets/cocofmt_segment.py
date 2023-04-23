import sys
# print(sys.path)
from .api_wrappers import COCO, COCOeval
from .builder import DATASETS
from .cocofmt import CocoFmtDataset
import itertools
import logging
import os.path as osp
import warnings
from collections import OrderedDict

import mmcv
import numpy as np
from mmcv.utils import print_log
from terminaltables import AsciiTable

from huicv.evaluation.expand_cocofmt_eval import COCOExpandEval
from huicv.evaluation.location_evaluation import LocationEvaluator
from functools import partial

def caluate_dice(cocoGt, cocoDt):
    mask = []
    dmask = []
    # 整体
    tp_ = 0
    fp_ = 0
    fn_ = 0
    dices_ = []
    for imgid in cocoGt.getImgIds():
        imgname = cocoGt.dataset["images"][imgid]["file_name"]
        anns = cocoGt.getAnnIds(imgIds=imgid)
        ann = cocoGt.loadAnns(anns)
        mask = sum(map(cocoGt.annToMask, ann))

        danns = cocoDt.getAnnIds(imgIds=imgid)
        dann = cocoDt.loadAnns(danns)
        dmask = sum(map(cocoDt.annToMask, dann))
        # print(dmask.shape, imgname)

        tp = (mask * dmask).sum()
        fp = dmask.sum() - tp
        fn = mask.sum() - tp
        tp_ += tp
        fp_ += fp
        fn_ += fn
        dices_.append(2 * tp / (2 * tp + fp + fn))

        # b保存生成的mask
        # mask[mask > 0] = 255
        # mmcv.imwrite(mask, "{}_mask.png".format(imgname.split(".")[0]))
        # break
    re = dict(all_pixel_dice=2 * tp_ / (2 * tp_ + fp_ + fn_), mean_dice=np.mean(dices_))
    print(re)
    return re

@DATASETS.register_module()
class CocoFmtSegmentDataset(CocoFmtDataset):
    def evaluate(self,
                 results,
                 metric='bbox',
                 logger=None,
                 jsonfile_prefix=None,
                 classwise=False,
                 proposal_nums=(100, 300, 1000),
                 iou_thrs=None,
                 metric_items=None,
                 cocofmt_kwargs={}, use_location_metric=False, location_kwargs={}):  # add by hui
        """Evaluation in COCO protocol.

        Args:
            results (list[list | tuple]): Testing results of the dataset.
            metric (str | list[str]): Metrics to be evaluated. Options are
                'bbox', 'segm', 'proposal', 'proposal_fast'.
            logger (logging.Logger | str | None): Logger used for printing
                related information during evaluation. Default: None.
            jsonfile_prefix (str | None): The prefix of json files. It includes
                the file path and the prefix of filename, e.g., "a/b/prefix".
                If not specified, a temp file will be created. Default: None.
            classwise (bool): Whether to evaluating the AP for each class.
            proposal_nums (Sequence[int]): Proposal number used for evaluating
                recalls, such as recall@100, recall@1000.
                Default: (100, 300, 1000).
            iou_thrs (Sequence[float], optional): IoU threshold used for
                evaluating recalls/mAPs. If set to a list, the average of all
                IoUs will also be computed. If not specified, [0.50, 0.55,
                0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95] will be used.
                Default: None.
            metric_items (list[str] | str, optional): Metric items that will
                be returned. If not specified, ``['AR@100', 'AR@300',
                'AR@1000', 'AR_s@1000', 'AR_m@1000', 'AR_l@1000' ]`` will be
                used when ``metric=='proposal'``, ``['mAP', 'mAP_50', 'mAP_75',
                'mAP_s', 'mAP_m', 'mAP_l']`` will be used when
                ``metric=='bbox' or metric=='segm'``.

        Returns:
            dict[str, float]: COCO style evaluation metric.
        """

        metrics = metric if isinstance(metric, list) else [metric]
        allowed_metrics = ['bbox', 'segm', 'proposal', 'proposal_fast']
        for metric in metrics:
            if metric not in allowed_metrics:
                raise KeyError(f'metric {metric} is not supported')
        if iou_thrs is None:
            iou_thrs = np.linspace(
                .5, 0.95, int(np.round((0.95 - .5) / .05)) + 1, endpoint=True)
        if metric_items is not None:
            if not isinstance(metric_items, list):
                metric_items = [metric_items]

        result_files, tmp_dir = self.format_results(results, jsonfile_prefix)

        eval_results = OrderedDict()
        cocoGt = self.coco
        for metric in metrics:
            msg = f'Evaluating {metric}...'
            if logger is None:
                msg = '\n' + msg
            print_log(msg, logger=logger)

            if metric == 'proposal_fast':
                ar = self.fast_eval_recall(
                    results, proposal_nums, iou_thrs, logger='silent')
                log_msg = []
                for i, num in enumerate(proposal_nums):
                    eval_results[f'AR@{num}'] = ar[i]
                    log_msg.append(f'\nAR@{num}\t{ar[i]:.4f}')
                log_msg = ''.join(log_msg)
                print_log(log_msg, logger=logger)
                continue

            iou_type = 'bbox' if metric == 'proposal' else metric
            if metric not in result_files:
                raise KeyError(f'{metric} is not in results')
            try:
                # add by hui ######################################################
                merge_after_infer_kwargs = self.merge_after_infer_kwargs
                if merge_after_infer_kwargs is not None:  # merge result before eval
                    from huicv.evaluation.evaluate_tiny import merge_det_result
                    merge_gt_file = merge_after_infer_kwargs.get("merge_gt_file")
                    merge_nms_th = merge_after_infer_kwargs.get("merge_nms_th", 0.5)
                    cocoGt, result_files[metric] = merge_det_result(result_files[metric], self.ann_file, merge_gt_file,
                                                                    merge_nms_th)
                ###################################################################
                predictions = mmcv.load(result_files[metric])
                # add by hui ######################################################
                import shutil
                shutil.copy(result_files[metric], './exp/latest_result.json')
                ######################################################
                if iou_type == 'segm':
                    # Refer to https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/coco.py#L331  # noqa
                    # When evaluating mask AP, if the results contain bbox,
                    # cocoapi will use the box area instead of the mask area
                    # for calculating the instance area. Though the overall AP
                    # is not affected, this leads to different
                    # small/medium/large mask AP results.
                    for x in predictions:
                        x.pop('bbox')
                    warnings.simplefilter('once')
                    warnings.warn(
                        'The key "bbox" is deleted for more accurate mask AP '
                        'of small/medium/large instances since v2.12.0. This '
                        'does not change the overall mAP calculation.',
                        UserWarning)
                cocoDt = cocoGt.loadRes(predictions)
            except IndexError:
                print_log(
                    'The testing results of the whole dataset is empty.',
                    logger=logger,
                    level=logging.ERROR)
                break

            # add by hui for location evaluation ####################################
            if use_location_metric:
                location_eval = LocationEvaluator(**location_kwargs)
                print(location_eval.__dict__)
                LocationEvaluator.add_center_from_bbox_if_no_point(cocoDt)
                res_set = location_eval(cocoDt, cocoGt)
                location_eval.summarize(res_set, cocoGt, print_func=partial(print_log, logger=logger))
                continue
            # ########################################################################

            iou_type = 'bbox' if metric == 'proposal' else metric
            # change by hui ##################################################
            # cocoEval = COCOeval(cocoGt, cocoDt, iou_type)
            cocoEval = COCOExpandEval(cocoGt, cocoDt, iou_type, **cocofmt_kwargs)
            param_kwargs = cocofmt_kwargs['cocofmt_param'] if 'cocofmt_param' in cocofmt_kwargs else {}
            if 'cat_ids' not in param_kwargs: cocoEval.params.catIds = self.cat_ids
            if 'img_ids' not in param_kwargs: cocoEval.params.imgIds = self.img_ids
            if 'maxDets' not in param_kwargs: cocoEval.params.maxDets = list(proposal_nums)
            if 'iouThrs' not in param_kwargs: cocoEval.params.iouThrs = np.array(iou_thrs)
            print(cocoEval.__dict__)
            print({k:v for k, v in cocoEval.params.__dict__.items() if k not in ['imgIds']})
            ###################################################################
            #####add by jinxiaoqiang ######
            ###############################
            re = caluate_dice(cocoGt,cocoDt)
            # mapping of cocoEval.stats
            coco_metric_names = {
                'mAP': 0,
                'mAP_50': 1,
                'mAP_75': 2,
                'mAP_s': 3,
                'mAP_m': 4,
                'mAP_l': 5,
                'AR@100': 6,
                'AR@300': 7,
                'AR@1000': 8,
                'AR_s@1000': 9,
                'AR_m@1000': 10,
                'AR_l@1000': 11
            }
            if metric_items is not None:
                for metric_item in metric_items:
                    if metric_item not in coco_metric_names:
                        raise KeyError(
                            f'metric item {metric_item} is not supported')

            if metric == 'proposal':
                cocoEval.params.useCats = 0
                cocoEval.evaluate()
                cocoEval.accumulate()
                cocoEval.summarize()
                if metric_items is None:
                    metric_items = [
                        'AR@100', 'AR@300', 'AR@1000', 'AR_s@1000',
                        'AR_m@1000', 'AR_l@1000'
                    ]

                for item in metric_items:
                    val = float(
                        f'{cocoEval.stats[coco_metric_names[item]]:.3f}')
                    eval_results[item] = val
            else:
                cocoEval.evaluate()
                cocoEval.accumulate()
                cocoEval.summarize()
                cocoEval.summarize(print_func=partial(print_log, logger=logger))   # add by hui
                if classwise:  # Compute per-category AP
                    # Compute per-category AP
                    # from https://github.com/facebookresearch/detectron2/
                    precisions = cocoEval.eval['precision']
                    # precision: (iou, recall, cls, area range, max dets)
                    assert len(self.cat_ids) == precisions.shape[2]

                    results_per_category = []
                    for idx, catId in enumerate(self.cat_ids):
                        # area range index 0: all area ranges
                        # max dets index -1: typically 100 per image
                        nm = self.coco.loadCats(catId)[0]
                        precision = precisions[:, :, idx, 0, -1]
                        precision = precision[precision > -1]
                        if precision.size:
                            ap = np.mean(precision)
                        else:
                            ap = float('nan')
                        results_per_category.append(
                            (f'{nm["name"]}', f'{float(ap):0.3f}'))

                    num_columns = min(6, len(results_per_category) * 2)
                    results_flatten = list(
                        itertools.chain(*results_per_category))
                    headers = ['category', 'AP'] * (num_columns // 2)
                    results_2d = itertools.zip_longest(*[
                        results_flatten[i::num_columns]
                        for i in range(num_columns)
                    ])
                    table_data = [headers]
                    table_data += [result for result in results_2d]
                    table = AsciiTable(table_data)
                    print_log('\n' + table.table, logger=logger)

                if metric_items is None:
                    metric_items = [
                        'mAP', 'mAP_50', 'mAP_75', 'mAP_s', 'mAP_m', 'mAP_l'
                    ]

                for metric_item in metric_items:
                    key = f'{metric}_{metric_item}'
                    val = float(
                        f'{cocoEval.stats[coco_metric_names[metric_item]]:.3f}'
                    )
                    eval_results[key] = val
                ap = cocoEval.stats[:6]
                eval_results[f'{metric}_mAP_copypaste'] = (
                    f'{ap[0]:.3f} {ap[1]:.3f} {ap[2]:.3f} {ap[3]:.3f} '
                    f'{ap[4]:.3f} {ap[5]:.3f}')
        if tmp_dir is not None:
            tmp_dir.cleanup()
        return eval_results
