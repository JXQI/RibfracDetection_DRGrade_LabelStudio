from collections import defaultdict

class per_class:
    def __init__(self):
        """
        计算每个epoch预测的结果
        """
        self.per_class = defaultdict(tuple)

    def per_class_accuary(self):
        for key, value in self.class_dict.items():
            per_class_value = self.per_class[key]
            if per_class_value:
                # 判断当前类别是否已经出现,如果出现将结果累加,没有直接赋值
                # per_class_value[0] += value[0]
                # per_class_value[1] += value[1]
                # 元组的值不能修改,因此使用临时变量
                value0, value1 = value
                per_class_value0, per_class_value1 = per_class_value
                per_class_value0 += value0
                per_class_value1 += value1
                self.per_class[key] = (per_class_value0, per_class_value1)  # 更新当前类别
            else:
                self.per_class[key] = value

    def single_batch_per_class_accuary(self, pred, target):
        """
        计算每个batch预测的结果
        Args:
            pred: 预测结果
            target: 标签

        Returns:

        """
        class_dict = defaultdict(tuple)
        for i in range(len(pred)):
            singal_target = target[i].item()  # 将tensor转换为python scalar
            singal_pred = pred[i].item()

            value = class_dict[singal_target]
            if value:
                total, correct = value
            else:
                total, correct = 0, 0
            if singal_pred == singal_target:
                correct += 1
            class_dict[singal_target] = (total + 1, correct)

        self.class_dict = class_dict
        self.per_class_accuary()


    def get_results(self):
        """
        就是每个epoch结束后,各个类的准确率
        Returns:
            dict()
        """
        per_class_acc = defaultdict(float)
        for key, value in self.per_class.items():
            acc = value[1] / value[0] * 100
            per_class_acc[key] = round(acc, 2)
        # 对字典排序,统一输出的顺序,方便打印 # TODO
        # dict_key, dict_value = per_class_acc.keys(), per_class_acc.values()
        per_class_acc = dict(sorted(per_class_acc.items(), key=lambda x: x[0]))
        # average acc
        average_acc = sum(per_class_acc.values())/len(per_class_acc.values())
        return per_class_acc, round(average_acc, 2)
