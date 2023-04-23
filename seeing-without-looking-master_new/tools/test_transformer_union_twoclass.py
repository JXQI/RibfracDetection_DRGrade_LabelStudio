import torch
import json
import random
import numpy as np
from time import time
from argparse import ArgumentParser

from datasets.dataset_pad_union import Dataset, PadCollate
from model.relationNet import ViT
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score, cohen_kappa_score

def validate(dataloader, model, params):
    preds = []
    pred_scores = []
    targets = []
    model.eval()
    for i, (input_batch, img_label_batch) in enumerate(dataloader):
        with torch.no_grad():
            input_img1 = input_batch[0].reshape(-1, params['input_size'], params['input_size'], params['channel'])
            input_img2 = input_batch[1].reshape(-1, params['input_size'], params['input_size'], params['channel2'])

            input_img1 = input_img1.permute(0, 3, 1, 2)
            input_img2 = input_img2.permute(0, 3, 1, 2)

            pred, pred2 = model.forward((input_img1, input_img2))
            #######by jinxiaoqiang#################
            pred = torch.softmax(pred, 1)
            score = pred[:, 1]
            _, pred_label = torch.max(pred, 1)

            pred_scores.extend(score.cpu().tolist())
            preds.extend(pred_label.cpu().tolist())
            targets.extend(img_label_batch.cpu().tolist())
            # print(targets)
    acc = accuracy_score(targets, preds)
    f1score = f1_score(targets, preds)
    confusion = confusion_matrix(targets, preds, normalize='true')
    per_class_acc = np.diagonal(confusion)
    auc_roc = roc_auc_score(targets, pred_scores)
    kappa = cohen_kappa_score(targets, preds)
    targets = np.array(targets)
    scores = np.array(pred_scores)
    preds = np.array(preds)
    np.savez_compressed("evaluate_scores_results_vit.npz", target=targets, scores=scores, preds=preds)
    return acc, auc_roc, f1score, kappa, per_class_acc.tolist()


def main(checkpoint, params, dataset, detector):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    input_length = params['input_size'] * params['input_size']
    input_channel1 = params['channel']
    input_channel2 = params['channel2']

    start = time()
    print("Loading validation set...")
    val_dataset = Dataset("./data/preprocessed/preprocessed_valid_{}_coco_{}patchesfeats.pt".format(dataset, detector),
                          "./data/preprocessed/preprocessed_valid_{}_coco_{}patchscores.pt".format(dataset, detector),
                          input_length=input_length, isshuffle=False)
    torch.cuda.empty_cache()
    print("Loaded validation set. (t=%.1f seconds)" % (time() - start))

    val_params = {
        "batch_size": params["val_batch_size"],
        "collate_fn": PadCollate(input_length=input_length, channel1=input_channel1, channel2=input_channel2)
    }
    val_dataloader = torch.utils.data.DataLoader(val_dataset, **val_params)

    # Train loop
    model = ViT(
        image_size=params['input_size'],
        patch_size=1,
        num_classes=params['num_classes'],
        dim=1024,
        depth=params['depth'],  # 6
        heads=params['heads'],  # 16
        mlp_dim=2048,
        dropout=params['dropout'],
        emb_dropout=params['emb_dropout'],
        channels=params['channel'],
        channels2=params['channel2']
    )
    model.load_state_dict(torch.load(checkpoint))
    model.to(device)
    acc, auc_roc, f1score, kappa, per_class_acc = validate(val_dataloader, model, params)
    print("acc={}, auc_roc={}, f1score={}, kappa={}, per_class_acc={}".format(acc, auc_roc, f1score, kappa, per_class_acc))



if __name__ == "__main__":
    # Set random seeds
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)

    parser = ArgumentParser()
    parser.add_argument("config", help="File with networks parameters in .cfg format")
    parser.add_argument("checkpoint", help="checkpoint")
    parser.add_argument("dataset", help="dataset name")
    parser.add_argument("detector", help="Architecture")

    args = parser.parse_args()

    with open(args.config) as json_file:
        params = json.load(json_file)

    main(args.checkpoint, params, args.dataset, args.detector)
