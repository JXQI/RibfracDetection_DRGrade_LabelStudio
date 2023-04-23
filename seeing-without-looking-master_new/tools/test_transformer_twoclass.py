import torch
import json
import random
import numpy as np
from argparse import ArgumentParser

from datasets.dataset_pad import Dataset, PadCollate
from vit_pytorch import ViT
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score, cohen_kappa_score

def validate(dataloader, model, params):
    preds = []
    pred_scores = []
    targets = []
    model.eval()
    for i, (input_img, target_tensor, img_label_tensor, lengths) in enumerate(dataloader):
        with torch.no_grad():
            input_img = input_img.reshape(-1, params['input_size'], params['input_size'], params['channel'])
            input_img = input_img.permute(0, 3, 1, 2)
            predictions = model.forward(input_img)
            #######by jinxiaoqiang#################
            pred = torch.softmax(predictions, 1)
            scores = pred[:,1]
            _, pred_label = torch.max(pred, 1)
            pred_scores.extend(scores.cpu().tolist())
            preds.extend(pred_label.cpu().tolist())
            targets.extend(img_label_tensor.cpu().tolist())
            # print(targets)
    acc = accuracy_score(targets, preds)
    kappa = cohen_kappa_score(targets, preds)
    f1score = f1_score(targets, preds)
    confusion = confusion_matrix(targets, preds, normalize='true')
    per_class_acc = np.diagonal(confusion)
    auc_roc = roc_auc_score(targets, pred_scores)
    targets = np.array(targets)
    scores = np.array(pred_scores)
    np.savez_compressed("evaluate_scores_results_vit.npz", target=targets, scores=scores)
    return acc, auc_roc, f1score, kappa, per_class_acc.tolist()


def main(checkpoint, params, dataset):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # 读取数据加载的参数
    input_length = params['input_size'] * params['input_size']
    input_channel = params['channel']

    print("Loading {} dataset...".format(dataset))
    val_dataset = Dataset("./data/preprocessed/preprocessed_{}.pt".format(dataset),
                          input_length=input_length, isshuffle=False)
    torch.cuda.empty_cache()

    val_params = {
        "batch_size": params["val_batch_size"],
        "collate_fn": PadCollate(input_length=input_length, channel=input_channel)
    }
    val_dataloader = torch.utils.data.DataLoader(val_dataset, **val_params)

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
        channels=params['channel']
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

    args = parser.parse_args()

    with open(args.config) as json_file:
        params = json.load(json_file)

    main(args.checkpoint, params, args.dataset)
