import numpy as np
from collections import defaultdict
from dataset_feats import Dataset
import json

class ErrorAnalay:
    def __init__(self, dataset, result):
        """
        分析分类的结果
        Args:
            dataset: 数据集[path]
            result: 预测的结果和真实标签[path]
        """
        self.dataset = Dataset(path=dataset)
        self.result = result
        self.target, self.pred = self.load(result)

    def load(self, result):
        result = np.load(result)
        target = result["target"]
        pred = result["pred"]

        return target, pred

    def get_imgname(self):
        """
        查看单个类别的分类结果,对应image_name

        Returns:
            json文件
        """
        self.error_analay()
        # 得到json文件
        for class_name in self.anlayresults.keys():
            for key in self.anlayresults[class_name].keys():
                for index, img_id in enumerate(self.anlayresults[class_name][key]):
                    img_name = self.dataset.get_id(img_id)
                    self.anlayresults[class_name][key][index] = img_name
        json_name = self.result.split(".")[0] + ".json"
        with open(json_name, "w") as handle:
            handle.writelines(json.dumps(self.anlayresults))

        pass

    def error_analay(self):
        """
        错误分析
        Args:
            pred: 预测结果 np.array(N)
            target: 真实标签 np.array(N)

        Returns:

        """
        num_class = list(set(self.target))
        # 是否预测正确
        iscorrect = self.pred == self.target
        # 每个类别的真实标签位置
        self.anlayresults = defaultdict()
        for i in range(len(num_class)):
            category = num_class[i]
            perclass = {"correct": [], "error": []}
            # 真实标签的位置
            index = np.where(self.target == category)[0].tolist()
            perclass_iscorrect = iscorrect[index].tolist()
            for _c, _index in zip(perclass_iscorrect, index):
                perclass["correct"].append(_index) \
                    if _c else perclass["error"].append(_index)
            self.anlayresults[i] = perclass
        pass


if __name__=="__main__":
    result = "evaluate_results_test.npz"
    dataset = "/home/victoria/train_data_jinxiaoqiang/TOV_mmdetection-main/FCOS_ROI1_C256_test.hdf5"
    erranlay = ErrorAnalay(dataset=dataset, result=result)
    erranlay.get_imgname()
    pass

