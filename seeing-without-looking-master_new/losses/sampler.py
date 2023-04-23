import torch
from torch.utils.data import WeightedRandomSampler

def weight_sampler(dataset, weight):
    # target = [dataset[i][1].item() for i in range(len(dataset))]
    # sample_weight = torch.tensor([weight[i] for i in target])
    sample_weight = torch.tensor([weight[dataset.img_labels[i]] for i in dataset.ids])
    sampler = WeightedRandomSampler(sample_weight, len(sample_weight), replacement=True)

    return sampler

def vit_weight_sampler(dataset, weight):
    target = [dataset[i][1].item() for i in range(len(dataset))]
    sample_weight = torch.tensor([weight[i] for i in target])
    sampler = WeightedRandomSampler(sample_weight, len(sample_weight), replacement=True)

    return sampler
