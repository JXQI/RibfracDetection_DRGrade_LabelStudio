# @Time     :2021/11/11 上午11:30
# @Author   : jinxiaoqiang
# @Email    :18811610296@163.com
from sklearn.metrics import confusion_matrix
from sklearn.metrics import recall_score
import matplotlib.pyplot as plt
import numpy as np

def plot_confusion_maxrix(pred, target, figurename="confusion"):
    """
    绘制混淆矩阵
    Args:
        pred: 预测结果
        target: 真实结果

    Returns:
        绘制混淆矩阵
    """
    classes = list(set(target))
    classes.sort()
    # print("classes:{}".format(classes))
    # 对比,得到混淆矩阵
    confusion = confusion_matrix(y_true=target, y_pred=pred, normalize='true')
    # 绘制热力图
    plt.figure()
    plt.imshow(confusion, cmap=plt.cm.Blues)
    # tricks
    indices = range(len(confusion))
    plt.xticks(indices, classes)
    plt.yticks(indices, classes)
    plt.colorbar()
    # 坐标轴含义
    plt.title(figurename)
    plt.xlabel("pred")
    plt.ylabel("target")

    ind_arry = np.arange(len(classes))
    x, y = np.meshgrid(ind_arry, ind_arry)
    for x_val, y_val in zip(x.flatten(), y.flatten()):
        c = round(confusion[y_val][x_val]*100, 2)
        plt.text(x_val, y_val, c)


if __name__=="__main__":
    # pred = [0, 2, 0, 1, 1, 1, 2, 2, 2]
    # target = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    # pred = [1, 0, 1, 2, 1, 0, 1, 0, 1, 0]
    # target = [0, 1, 0, 1, 2, 1, 0, 1, 0, 1]
    pred = [1, 1, 1, 2]
    target = [0, 0, 1, 2]
    plot_confusion_maxrix(pred=pred, target=target)
    plt.show()