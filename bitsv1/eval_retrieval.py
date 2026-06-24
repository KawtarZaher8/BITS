import warnings
warnings.filterwarnings("ignore")

import os
import argparse
from pathlib import Path
from tqdm import tqdm
import re
from collections import defaultdict
import random
import json

random.seed(42)

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, Subset
import torch.nn.functional as F
from torchvision.datasets import CIFAR10, ImageFolder

import vision_transformer as vits
from utils_retrieval import *


def extract(encoder, support_loader, query_loader, args):
    encoder.eval()

    support_dict = {}
    for info in ["features", "labels"]:
        support_dict[info] = []
    with torch.no_grad():
        for images, labels in tqdm(support_loader, desc="Extracting support features"):
            features = encoder(images.to(args.device))["x_norm_clstoken"]
            support_dict["features"].append(features.cpu())
            support_dict["labels"].append(labels)
    for info in ["features", "labels"]:
        support_dict[info] = torch.cat(support_dict[info], dim=0)
    
    if args.perform_head_based_retrieval:
        for info in ["logits", "codes"]:
            support_dict[info] = []
        loader = DataLoader(TensorDataset(support_dict["features"]), batch_size=args.batch_size, shuffle=False, num_workers=4, drop_last=False)
        for (f, ) in tqdm(loader, desc="Extracting support codes"):
            logits = encoder.forward_binarize(f.to(args.device))["x_binarized_clstoken"]
            support_dict["logits"].append(logits.cpu())
            codes = (logits > 0.0).to(dtype=logits.dtype)
            support_dict["codes"].append(codes.cpu())
        for info in ["logits", "codes"]:
            support_dict[info] = torch.cat(support_dict[info], dim=0)
 
    query_dict = {}
    for info in ["features", "labels"]:
        query_dict[info] = []
    with torch.no_grad():
        for images, labels in tqdm(query_loader, desc="Extracting query features"):
            features = encoder(images.to(args.device))["x_norm_clstoken"]
            query_dict["features"].append(features.cpu())
            query_dict["labels"].append(labels)
    for info in ["features", "labels"]:
        query_dict[info] = torch.cat(query_dict[info], dim=0)

    if args.perform_head_based_retrieval:
        for info in ["logits", "codes"]:
            query_dict[info] = []
        loader = DataLoader(TensorDataset(query_dict["features"]), batch_size=args.batch_size, shuffle=False, num_workers=4, drop_last=False)
        for (f, ) in tqdm(loader, desc="Extracting query codes"):
            logits = encoder.forward_binarize(f.to(args.device))["x_binarized_clstoken"]
            query_dict["logits"].append(logits.cpu())
            codes = (logits > 0.0).to(dtype=logits.dtype)
            query_dict["codes"].append(codes.cpu())
        for info in ["logits", "codes"]:
            query_dict[info] = torch.cat(query_dict[info], dim=0)

    return support_dict, query_dict


def get_retrieved_ids(support_dict, query_dict, retrieval_type, map_k):
        
    if retrieval_type == "cont":
        sim = F.normalize(query_dict["features"], dim=1) @ F.normalize(support_dict["features"], dim=1).T
        dist = -sim
    
    elif retrieval_type == "hamming":
        dist = torch.cdist(query_dict["codes"].float(), support_dict["codes"].float(), p=1)
    
    elif retrieval_type == "asym-hamming":
        dist = torch.cdist(torch.sigmoid(query_dict["logits"]), support_dict["codes"].float(), p=1)
    
    elif retrieval_type == "bce":
            dist = - torch.log( torch.sigmoid(query_dict["logits"]) ) @ support_dict["codes"].float().T
            dist += - torch.log( 1 - torch.sigmoid(query_dict["logits"]) ) @ (1 - support_dict["codes"].float()).T

    retrieved_ids = torch.argsort(dist, descending=False, axis=1)
    if map_k != -1: retrieved_ids = retrieved_ids[:, : map_k]
    return retrieved_ids


def compute_MAP(support_labels, query_labels, retrieved_ids, map_k):
    n_queries = query_labels.shape[0]
    APx = {"one": [], "all": []}
    for i in range(n_queries):
        label = query_labels[i].clone()
        idx = retrieved_ids[i]
        for common_obj in ["one", "all"]:
            if common_obj == "one": # one common label
                if support_labels.dim() == 1: # single class per image
                    imatch = support_labels[idx] == label
                else: # multi-class per image
                    imatch = (support_labels[idx] * label).sum(dim=1) > 0  
            elif common_obj == "all": # all query labels are present
                if support_labels.dim() == 1:
                    APx[common_obj].append(0.0)
                    break
                else:
                    imatch = (support_labels[idx] >= label).all(dim=1)  
            relevant_num = imatch.sum().item()
            if relevant_num != 0:
                Lx = torch.cumsum(imatch, dim=0)
                if map_k == -1: map_k = len(Lx)
                Px = Lx.float() / torch.arange(1, map_k+1).float()
                APx[common_obj].append((Px * imatch.float()).sum().item() / relevant_num)
            else:
                APx[common_obj].append(0.0)
    return torch.tensor(APx["one"]).mean().item(), torch.tensor(APx["all"]).mean().item()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda", help="device to use (cpu or cuda)")
    parser.add_argument("--arch", default="vit_base", type=str, help="Architecture")
    parser.add_argument("--patch_size", default=16, type=int, help="Patch resolution of the model.")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--pretrained_model", type=str, default="", help="path to pretrained checkpoint")
    parser.add_argument("--perform_head_based_retrieval", action="store_true",
        help="For BITS models, we may want to use the head output features to perform retrieval.")
    parser.add_argument("--batch_size", type=int, default=512)
    args = parser.parse_args()

    # === Load Model ===
    print("Init model and load weights ...")
    WEIGHTS_PATH = args.pretrained_model

    encoder = vits.__dict__[args.arch](patch_size=args.patch_size, num_classes=0)
    IN_DIM = {"vit_small": 384, "vit_base": 768, "vit_large": 1024}
    in_dim = IN_DIM[args.arch]

    ### for DINO head-based retrieval for BITS models (retrieve with logits instead of continous features)
    if args.perform_head_based_retrieval:
        head = vits.DINOHead(in_dim=in_dim, out_dim=None, nlayers=3, hidden_dim=2048, bottleneck_dim=256, train_recipe="bits")
        encoder = VitwithDINOHead(encoder, head)
    
    state_dict = torch.load(WEIGHTS_PATH)["teacher"]
    
    state_dict = {k.removeprefix(f"_orig_mod."): v for k, v in state_dict.items() if k.startswith("_orig_mod.")}
    # state_dict = {k.removeprefix(f"module."): v for k, v in state_dict.items() if k.startswith("module.")}
    state_dict = {k.replace("head.", "dino_head."): v for k, v in state_dict.items()}
    state_dict = {k.replace(f".head{args.use_head}.", "."): v for k, v in state_dict.items()}

    def remap_key(k):
        return re.sub(r"blocks\.\d+\.(?=\d+)", "blocks.", k)
    state_dict = {remap_key(k): v for k, v in state_dict.items()}
    
    encoder.load_state_dict(state_dict, strict=False)
    encoder = encoder.to(args.device)
    print("... done !")


    # === Load Data ===
    print("Load data ...")
    support_list_path = Path(args.data_dir) / "database.txt"
    query_list_path = Path(args.data_dir) / "test.txt"

    if any(dset in args.data_dir.lower() for dset in ["imagenet", "cub", "birds", "aircraft", "food", "cars", "inaturalist"]):
        try:
            val_set = ImageFolder(root=Path(args.data_dir) / "val", transform=image_test())
        except:
            val_set = ImageFolder(root=Path(args.data_dir) / "test", transform=image_test())
        class_to_indices = defaultdict(list)
        for idx, (_, label) in enumerate(val_set.samples):
            class_to_indices[label].append(idx)
        support_indices, query_indices = [], []
        for label, indices in class_to_indices.items():
            #random.shuffle(indices)
            if len(indices) == 1:
                support_indices.extend(indices)
            else:
                if any(dset in args.data_dir.lower() for dset in ["birds", "inaturalist"]):
                    n_q = 1
                else: 
                    n_q = 5
                support_indices.extend(indices[n_q:])
                query_indices.extend(indices[:n_q])
        
    elif "plantnet" in args.data_dir.lower():
        val_set = ImageFolder(root=Path(args.data_dir) / "val", transform=image_test())
        class_to_indices = defaultdict(list)
        for idx, (_, label) in enumerate(val_set.samples):
            class_to_indices[label].append(idx)
        support_indices, query_indices = [], []
        for label, indices in class_to_indices.items():
            if len(indices) == 1:
                support_indices.extend(indices)
            else:
                n_q = max(1, int(0.1*len(indices)))
                query_indices.extend(indices[:n_q])
                support_indices.extend(indices[n_q:])
    
    print(f"Number of support images = {len(support_indices)}, Number of query images = {len(query_indices)}")

    if "cifar" in args.data_dir.lower():
        support_set = CIFAR10(root=args.data_dir, transform=image_test(), train=True)
        query_set = CIFAR10(root=args.data_dir, transform=image_test(), train=False)
    elif any(dset in args.data_dir.lower() for dset in ["imagenet", "plantnet", "cub", "birds", "aircraft", "food", "cars", "inaturalist"]):
        support_set = Subset(val_set, support_indices)
        query_set = Subset(val_set, query_indices)
    else:
        support_set = ImageList(open(support_list_path).readlines(), transform=image_test())
        query_set = ImageList(open(query_list_path).readlines(), transform=image_test())
    support_loader = DataLoader(support_set, batch_size=args.batch_size, shuffle=False, num_workers=4, drop_last=False)
    query_loader = DataLoader(query_set, batch_size=args.batch_size, shuffle=False, num_workers=4, drop_last=False)
    
    print("... done !")


    # === Extract Features, Labels, Logits, and Codes for Support and Query ===
    support_dict, query_dict = extract(encoder, support_loader, query_loader, args)


    # === Compute MAP ===
    if any(dset in args.data_dir.lower() for dset in ["coco", "flickr25k", "nuswide"]):
        map_k = 5000
    elif "cifar" in args.data_dir.lower():
        map_k = 1000
    elif any(dset in args.data_dir.lower() for dset in ["imagenet", "plantnet", "cub", "birds", "aircraft", "food", "cars", "inaturalist"]):
        map_k = -1

    
    results = {}

    ### Retrieval using cont features
    retrieved_ids = get_retrieved_ids(support_dict, query_dict, "cont", map_k, args)
    map_one, map_all = compute_MAP(support_dict["labels"], query_dict["labels"], retrieved_ids, map_k)
    res = f"{args.data_dir.split('/')[-1]} - continuous - MAP@{map_k} (one common object) = {round(map_one*100, 2)} - MAP@{map_k} (all objects) = {round(map_all*100, 2)}"
    print(res)
    results["continous"] = res

    ### Retrieval using head features
    if args.perform_head_based_retrieval:
        for retrieval_type in [
            "hamming",
            "asym-hamming",
            "bce",
        ]:
            # for n_bits in [8, 16, 32, 64, 128, 256]:
            for n_bits in [256]:
                map_one_lst, map_all_lst = [], []
                # for _ in range(10):
                for _ in range(1):
                    selected_bits = random.sample(range(256), n_bits)
                    support_dict_copy = {k: v.clone() for k, v in support_dict.items()}
                    query_dict_copy = {k: v.clone() for k, v in query_dict.items()}
                    for key in ["logits", "codes"]:
                        support_dict_copy[key] = support_dict_copy[key][:, selected_bits]
                        query_dict_copy[key]   = query_dict_copy[key][:, selected_bits]
                    retrieved_ids = get_retrieved_ids(support_dict_copy, query_dict_copy, retrieval_type, map_k, args)
                    map_one_, map_all_ = compute_MAP(support_dict["labels"], query_dict["labels"], retrieved_ids, map_k)
                    map_one_lst.append(map_one_)
                    map_all_lst.append(map_all_)
                map_one, map_all = np.mean(map_one_lst), np.mean(map_all_lst)
                map_one_std, map_all_std = np.std(map_one_lst), np.std(map_all_lst)
                res = f" ### Using {n_bits} bits ...\n"
                res += f"{args.data_dir.split('/')[-1]} - {retrieval_type} - MAP@{map_k} (one common object) = {round(map_one*100, 2)}\u00B1{round(map_one_std*100, 2)}"
                print(res)
                results[retrieval_type] = res

    results_path, epoch = args.pretrained_weights.rsplit("/", 1)
    epoch = epoch.replace(".pth", "")
    with open(os.path.join(results_path, f"retrieval_{args.data_dir.split('/')[-1]}_{epoch}.json"), "a") as f:
        for k, v in results.items():
            f.write(json.dumps({k: v}) + "\n")