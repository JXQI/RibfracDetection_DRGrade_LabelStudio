import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from matplotlib import pyplot as plt


def caculate_auc(path, label):
    val_results = np.load(path)
    targets = val_results["target"]
    scores = val_results['scores']
    roc_auc = roc_auc_score(targets, scores)
    fpr, tpr, thresholds = roc_curve(targets, scores)
    plt.plot(fpr, tpr, label=label+" auc={}".format(np.round(roc_auc, 4)))
    return roc_auc

def caculate_pr(path, label):
    val_results = np.load(path)
    targets = val_results["target"]
    scores = val_results['scores']
    print(scores)
    precision, recall, thresholds = precision_recall_curve(targets, scores)
    plt.plot(recall, precision, label=label)


def weight_scores(cnn_val_results, vit_val_results):
    cnn_val_results = np.load(cnn_val_results)
    cnn_targets = cnn_val_results["target"]
    cnn_scores = cnn_val_results['scores']

    vit_val_results = np.load(vit_val_results)
    vit_targets = vit_val_results["target"]
    vit_scores = vit_val_results['scores']

    cnn_scores = np.round(np.array(cnn_scores), 4)
    plt.figure()
    plt.hist(cnn_scores, bins=40, facecolor="blue", edgecolor="black", alpha=0.7, label="resnet50")

    vit_scores = np.round(np.array(vit_scores), 4)
    plt.figure()
    plt.hist(vit_scores, bins=40, facecolor="blue", edgecolor="black", alpha=0.7, label="relationNet")


cnn_512_results = "/Users/jinxiaoqiang/Desktop/论文发表/视网膜病灶检测/AddPicture/resnet50_512.npz"
cnn_224_results = "/Users/jinxiaoqiang/Desktop/论文发表/视网膜病灶检测/AddPicture/resnet50_224.npz"
vit_val_results = "/Users/jinxiaoqiang/Desktop/论文发表/视网膜病灶检测/AddPicture/relation4.npz"
# weight_scores(cnn_512_results, vit_val_results)
plt.figure()
for item in map(caculate_auc, [cnn_512_results, cnn_224_results, vit_val_results],
                ["ResNet50-512", "ResNet50-224", "Ours"]):
    print(item)
plt.title("ROC")
plt.xlabel("fpr")
plt.ylabel("tpr")
plt.legend(loc='lower right')
plt.savefig("/Users/jinxiaoqiang/Desktop/auc_valset.png")

plt.figure()
for item in map(caculate_pr, [cnn_512_results, cnn_224_results, vit_val_results],
                ["ResNet50-512", "ResNet50-224", "Ours"]):
    print(item)
plt.title("PR")
plt.xlabel("presion")
plt.ylabel("recall")
plt.legend(loc='upper right')
plt.show()
plt.savefig("/Users/jinxiaoqiang/Desktop/auc_valset.png")

