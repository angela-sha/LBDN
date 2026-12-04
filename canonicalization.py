#!/usr/bin/env python3

import argparse
import copy
import csv
import torch
import numpy as np
from torch import nn
from pathlib import Path

from dataset import getDataLoader
from model import getModel
from utils import *

def split(config):
    model = getModel(config).cuda()
    criterion = getLoss(config)
    Lr = config.lr
    opt = torch.optim.Adam(model.parameters(), lr=Lr, weight_decay=0)
    ckpt_path = f"{config.train_dir}/model.ckpt"
    print(ckpt_path)
    split_dir = config.split_data + f"/Toy-{config.layer}-small-gamma1.0-w128-d2-xent__model.npz"
    split_data = np.load(split_dir)
    ckpt = torch.load(ckpt_path, map_location='cuda', weights_only=False)
    if isinstance(ckpt, dict) and 'model' in ckpt:
        model.load_state_dict(ckpt['model'])
        opt.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
    else: # backwards compatibility
        model.load_state_dict(ckpt)
    split_model = split_inner(model, split_data)
    trainLoader, testLoader = getDataLoader(config)
    with torch.no_grad():
        for batch_idx, batch in enumerate(testLoader):
            x, y = batch[0].cuda(), batch[1].cuda()
            yh = split_model(x)
            Loss += criterion(yh, y).item() * y.size(0)
            n += y.size(0)
            correct = yh.max(1)[1] == y
            acc = correct.sum().item()
            Acc += acc

def split_toy(config):
    model = getModel(config).cuda()
    orig_model = copy.deepcopy(model)
    print(model.width, model.depth, model.model)
    criterion = getLoss(config)
    Lr = config.lr
    opt = torch.optim.Adam(model.parameters(), lr=Lr, weight_decay=0)
    ckpt_path = f"{config.train_dir}/model.ckpt"
    print(ckpt_path)
    split_dir = config.split_data + f"/Toy-{config.layer}-small-gamma1.0-w128-d2-xent__model.npz"
    split_data = np.load(split_dir)
    ckpt = torch.load(ckpt_path, map_location='cuda', weights_only=False)
    if isinstance(ckpt, dict) and 'model' in ckpt:
        model.load_state_dict(ckpt['model'])
        opt.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
    else: # backwards compatibility
        model.load_state_dict(ckpt)
    print(model.width, model.depth, model.model)
    split_model = split_inner(model, split_data)
    print(model.width, model.depth, model.model)
    trainLoader, testLoader = getDataLoader(config)
    n, Loss, Acc, OLoss, OAcc, Delta = 0, 0.0, 0.0, 0.0, 0.0, 0.0
    Size, NewSize = 0.0, 0.0
    with torch.no_grad():
        for batch_idx, batch in enumerate(testLoader):
            x, y = batch[0].cuda(), batch[1].cuda()
            x = x.view(x.shape[0], -1)
            yh = split_model(x)
            yorig = model(x)
            ydelta = (torch.linalg.vector_norm(yh - yorig, axis=1)).sum(axis=0)
            Size += torch.linalg.vector_norm(yorig, axis=1).sum(axis=0).item()
            NewSize += torch.linalg.vector_norm(yh, axis=1).sum(axis=0).item()
            Loss += criterion(yh, y).item() * y.size(0)
            OLoss += criterion(yorig, y).item() * y.size(0)
            n += y.size(0)
            correct = yh.max(1)[1] == y
            correct_orig = yorig.max(1)[1] == y
            acc = correct.sum().item()
            Acc += acc
            OAcc += correct_orig.sum().item()
            Delta += ydelta.item()
    print(Loss, Acc)
    print(OLoss, OAcc)
    print(NewSize, NewSize/n)
    print(Size, Size/n)
    print(Delta, Delta/n)

def split_inner(model, splits):
    with torch.no_grad():
        previous_duplicated_indices = None
        layer_counter = 1

        i = np.where(splits["pcts"] == 80)[0][0]
        j = np.where(np.isclose(splits["eps"], 0.05))[0][0]

        n = {k: splits[k][i, j] for k in splits.files if k.startswith("n_")}

        module_count = len(list(model.named_modules()))
        
        for i, (name, module) in enumerate(model.named_modules()):
            if isinstance(module, nn.Linear):
                is_last = i == module_count - 1
                npz_key = f"n_L{layer_counter}"
                if npz_key not in n and not is_last:
                    layer_counter += 1
                    continue

                is_parameterized = hasattr(module, "parametrizations") and "weight" in module.parametrizations
                raw_weight = module.parametrizations.weight.original if is_parameterized else module.weight

                save_weights_csv(raw_weight, f"tensors_{type(module).__name__}_{npz_key}_pre.csv")

                repeats = torch.full(size=(raw_weight.shape[0],), fill_value=1) if is_last else torch.tensor(n[npz_key], dtype=torch.long)

                if previous_duplicated_indices is not None:
                    raw_weight = raw_weight[:, previous_duplicated_indices]
                    module.in_features = raw_weight.shape[1]

                num_rows = raw_weight.shape[0]
                if len(repeats) != num_rows:
                    print(repeats.shape, raw_weight.shape)
                    raise ValueError(f"{len(repeats)} != {num_rows}")
                
                duplicate_indices = torch.repeat_interleave(torch.arange(num_rows), repeats)
                normed_weight = raw_weight / repeats.unsqueeze(1).to(raw_weight.device)
                raw_weight = normed_weight[duplicate_indices, :]

                save_weights_csv(raw_weight, f"tensors_{type(module).__name__}_{npz_key}_post.csv")
                
                if is_parameterized:
                    del module.parametrizations.weight
                    module.weight = nn.Parameter(raw_weight)
                    orthogonal(module, name="weight")  # Recompute orthogonal projection space
                else:
                    module.weight = nn.Parameter(raw_weight)
                
                if module.bias is not None:
                    module.bias = nn.Parameter(module.bias[duplicate_indices])
                
                module.out_features = module.weight.shape[0]
                previous_duplicated_indices = duplicate_indices
                layer_counter += 1

            elif isinstance(module, nn.Conv2d):
                npz_key = f"n_L{layer_counter}"
                if npz_key not in n:
                    layer_counter += 1
                    continue
                
                repeats = torch.tensor(n[npz_key], dtype=torch.long)
                is_parameterized = hasattr(module, "parametrizations") and "weight" in module.parametrizations
                raw_weight = module.parametrizations.weight.original if is_parameterized else module.weight

                if previous_duplicated_indices is not None:
                    raw_weight = raw_weight[:, previous_duplicated_indices, :, :]
                    module.in_channels = raw_weight.shape[1]

                num_channels = raw_weight.shape[0]
                if len(repeats) != num_channels:
                    raise ValueError
                
                duplicate_indices = torch.repeat_interleave(torch.arange(num_channels), repeats)
                raw_weight = raw_weight[duplicate_indices, :, :, :]
                
                if is_parameterized:
                    del module.parametrizations.weight
                    module.weight = nn.Parameter(raw_weight)
                    orthogonal(module, name="weight")
                else:
                    module.weight = nn.Parameter(raw_weight)

                if module.bias is not None:
                    module.bias = nn.Parameter(module.bias[duplicate_indices])
                
                module.out_channels = module.weight.shape[0]
                previous_duplicated_indices = duplicate_indices
                layer_counter += 1
                
    return model


def save_weights_csv(tensor, file):
    array = tensor.cpu().detach().numpy()
    np.savetxt(file, array, delimiter=",")
