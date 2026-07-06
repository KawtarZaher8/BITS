# Copyright (c) Facebook, Inc. and its affiliates.
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import builtins
import os
import sys
import datetime
import itertools
import time
import math
import json
from pathlib import Path

from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.distributed.nn as dist_nn
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision import models as torchvision_models

import random
import utils
import vision_transformer as vits
from vision_transformer import DINOHead
import wandb

torchvision_archs = sorted(name for name in torchvision_models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(torchvision_models.__dict__[name]))

def get_args_parser():
    parser = argparse.ArgumentParser('DINO', add_help=False)

    # Model parameters
    parser.add_argument('--arch', default='vit_small', type=str,
        choices=['vit_tiny', 'vit_small', 'vit_base', 'vit_large', 'xcit', 'deit_tiny', 'deit_small'] \
                + torchvision_archs,
        help="""Name of architecture to train. For quick experiments with ViTs,
        we recommend using vit_tiny or vit_small.""")
    parser.add_argument('--patch_size', default=16, type=int, help="""Size in pixels
        of input square patches - default 16 (for 16x16 patches). Using smaller
        values leads to better performance but requires more memory. Applies only
        for ViTs (vit_tiny, vit_small and vit_base). If <16, we recommend disabling
        mixed precision training (--use_fp16 false) to avoid unstabilities.""")
    parser.add_argument('--out_dim', default=65536, type=int, help="""Dimensionality of
        the DINO head output. For complex and large datasets large values (like 65k) work well.""")
    parser.add_argument('--norm_last_layer', default=True, type=utils.bool_flag,
        help="""Whether or not to weight normalize the last layer of the DINO head.
        Not normalizing leads to better performance but can make the training unstable.
        In our experiments, we typically set this paramater to False with vit_small and True with vit_base.""")
    parser.add_argument('--momentum_teacher', default=0.996, type=float, help="""Base EMA
        parameter for teacher update. The value is increased to 1 during training with cosine schedule.
        We recommend setting a higher value with small batches: for example use 0.9995 with batch size of 256.""")
    parser.add_argument('--use_bn_in_head', default=False, type=str,
        help="Whether to use batch normalizations in projection head (Default: False)")
    parser.add_argument('--z_dim', default=256, type=int, 
                        help="""Dimensionality of the DINO head bottleneck dim (default: 256).""")
    parser.add_argument('--hidden_dim', default=2048, type=int, 
                        help="""Dimensionality of the DINO head hidden dim (default: 2048).""")
    parser.add_argument('--train_recipe', default="bits", type=str, choices=['dino', 'simdino', 'bits', 'contrastive'],
        help="Which training recipe to use.")
    parser.add_argument('--drop_path_rate', type=float, default=0.1, help="stochastic depth rate")
    
    # Others
    parser.add_argument('--batch_size_per_gpu', default=256, type=int, help='Per-GPU batch-size : number of distinct images loaded on one GPU.')

    # Misc
    parser.add_argument('--data_path', default='/lustre/fsn1/projects/rech/oyu/ufm82pm/plantnet300kv2/', type=str,
        help='Please specify path to the ImageNet training data.')
    parser.add_argument('--output_dir', default=".", type=str, help='Path to save logs and checkpoints.')
    parser.add_argument('--seed', default=0, type=int, help='Random seed.')
    parser.add_argument('--num_workers', default=10, type=int, help='Number of data loading workers per GPU.')
    parser.add_argument("--dist_url", default="env://", type=str, help="""url used to set up
        distributed training; see https://pytorch.org/docs/stable/distributed.html""")
    parser.add_argument("--local_rank", default=0, type=int, help="Please ignore and do not set this argument.")
    parser.add_argument("--track_wandb", action='store_true', help='logging with wandb')
    parser.add_argument("--track_swan", action='store_true', help='log with swanlab')

    # INIT FOR FINETUNING
    parser.add_argument('--hamming_radius', type=int, default=2, help='Radius for merging nearby hash codes.')
    parser.add_argument('--init_weights', type=str, default=None, help='Initialization weights for finetuning.')

    # Hashing
    parser.add_argument('--n_tables', default=8, type=int, help='Number of hashing tables.')
    parser.add_argument('--bits_per_table', default=12, type=int, help='Number of bits per table.')
    parser.add_argument('--corr_penalty', default=0.3, type=float, help='Bit correlation penalty.')
    parser.add_argument('--usage_penalty', default=0.2, type=float, help='Bit usage penalty.')

    return parser


class Augmentation(object):
    def __init__(self):

        self.transfo = transforms.Compose([
            transforms.Resize((256, 256), interpolation=Image.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.442, 0.469, 0.326), (0.235, 0.221, 0.232)), #PN300K stats
        ])

    def __call__(self, image):
        return self.transfo(image)


class PlantNet300KDataset(torch.utils.data.Dataset):

    def __init__(self, df, image_root, class_to_idx, transform=None):

        self.df = df
        self.image_root = image_root
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        species_id = int(row["species_id"])
        split = row["split"]
        pn_hash = row["PN_hash"]

        species_folder = f"{species_id:04d}"

        img_path = os.path.join(self.image_root, split, species_folder, f"{pn_hash}.jpg")

        image = Image.open(img_path).convert("RGB")
        label = self.class_to_idx[species_id]

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


def eval_bits(args):
    utils.init_distributed_mode(args)
    utils.fix_random_seeds(args.seed)
    cudnn.benchmark = True
    if utils.is_main_process():
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(args.output_dir, "args.log"), "w") as f:
            f.write(" ".join(sys.argv) + "\n")
            f.write(str(vars(args)))
        import shutil
        # shutil.copyfile("main_dino.py", f"{args.output_dir}/main.py")
        shutil.copyfile(__file__, f"{args.output_dir}/main.py")
    print_ = builtins.print
    log_file = Path(args.output_dir, "output.log")
    def print(*args, **kwargs):
        print_(*args, **kwargs)
        if 'file' not in kwargs:
            with open(log_file, "a") as f:
                print_(*args, **kwargs, file=f)
    builtins.print = print
    print("git:\n  {}\n".format(utils.get_sha()))
    print("\n".join("%s: %s" % (k, str(v)) for k, v in sorted(dict(vars(args)).items())))
    
    assert not(args.track_wandb and args.track_swan), "Please do not use both tracking methods simultaneously."
    # ============ setup wandb ============
    if args.track_wandb and utils.is_main_process():
        runname = args.output_dir.rstrip('/').split('/')[-1]
        # wandb.init(project="SimDINOwithHashing", entity="kzaher-inria", name=runname, id="4g9jo75c", resume="must")
        wandb.init(project="SimDINOwithHashing", entity="kzaher-inria", name=runname)
        wandb.config.update(args)
    
    # ============ setup swanlab ============
    if args.track_swan and utils.is_main_process():
        import swanlab
        runname = args.output_dir.rstrip('/').split('/')[-1]
        swanlab.sync_wandb()
        wandb.init(project="simdinov1", name=runname, mode='offline')
        wandb.config.update(args)
    args.enable_logging = utils.is_main_process() and (args.track_wandb or args.track_swan)

    # ============ preparing data ... ============
    transform = Augmentation()
    metadata_path = os.path.join(args.data_path, "plantnet300K_metadata.csv")
    image_root = os.path.join(args.data_path, "images")
    df = pd.read_csv(metadata_path)

    train_species = sorted(df[df["split"] == "train"]["species_id"].unique())
    class_to_idx = {int(species_id): idx for idx, species_id in enumerate(train_species)}

    df_train = df[df["split"] == "train"]
    dataset = PlantNet300KDataset(df_train, image_root, class_to_idx, transform)

    sampler = torch.utils.data.DistributedSampler(dataset, shuffle=True)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=args.batch_size_per_gpu,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    print(f"Data loaded: there are {len(dataset)} images.")

    # ============ building student and teacher networks ... ============
    # we changed the name DeiT-S for ViT-S to avoid confusions
    args.arch = args.arch.replace("deit", "vit")
    # if the network is a Vision Transformer (i.e. vit_tiny, vit_small, vit_base)
    if args.arch in vits.__dict__.keys():
        student = vits.__dict__[args.arch](
            patch_size=args.patch_size,
            drop_path_rate=args.drop_path_rate,  # stochastic depth
        )
        teacher = vits.__dict__[args.arch](patch_size=args.patch_size)
        embed_dim = student.embed_dim
    elif args.arch in torchvision_models.__dict__.keys():
        student = torchvision_models.__dict__[args.arch]()
        teacher = torchvision_models.__dict__[args.arch]()
        embed_dim = student.fc.weight.shape[1]
    else:
        print(f"Unknow architecture: {args.arch}")

    model = utils.MultiCropWrapper(
    vits.__dict__[args.arch](patch_size=args.patch_size),
        DINOHead(
            embed_dim,
            args.out_dim,
            args.use_bn_in_head,
            args.norm_last_layer,
            hidden_dim=args.hidden_dim,
            bottleneck_dim=args.z_dim,
            train_recipe=args.train_recipe,
        ),
    ).cuda()


    state_dict = torch.load(args.init_weights, map_location="cpu", weights_only=False)
    state_dict = state_dict.get("teacher", state_dict)

    state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict)
    model.eval()

    tables, all_codes, all_labels = eval(model, data_loader, args)

    budget = 10000

    print("\nRandom baseline")
    idx = sample_random(budget, len(all_labels))
    evaluate_subset(idx, all_labels)
    compare_to_dataset(idx, all_labels)

    print("\nSingle-table sampling")
    idx = sample_uniform_table(tables[0], budget)
    evaluate_subset(idx, all_labels)
    compare_to_dataset(idx, all_labels)

    print("\nMulti-table sampling")
    idx = sample_multi_tables(tables, budget)
    evaluate_subset(idx, all_labels)
    compare_to_dataset(idx, all_labels)


def compute_bit_statistics(codes):
    """
    codes: [N, B] binary tensor (0/1)
    returns:
        bit_entropy: [B]
        corr: [B, B]
    """

    X = codes.float()
    N, B = X.shape

    # ---- entropy per bit ----
    p = X.mean(dim=0).clamp(1e-6, 1 - 1e-6)

    bit_entropy = -(p * torch.log2(p) +
                    (1 - p) * torch.log2(1 - p))

    # ---- correlation matrix ----
    Xc = X - X.mean(0, keepdim=True)
    Xc = Xc / (Xc.std(0, keepdim=True) + 1e-6)

    corr = (Xc.T @ Xc) / (N - 1)
    corr = corr.abs()

    return bit_entropy, corr


def select_bits(bit_entropy,
                corr,
                usage,
                bits_per_table=12,
                corr_penalty=0.3,
                usage_penalty=0.2):

    B = len(bit_entropy)

    selected = []
    remaining = list(range(B))

    # first bit
    scores = bit_entropy - usage_penalty * usage
    first = torch.argmax(scores).item()

    selected.append(first)
    remaining.remove(first)
    usage[first] += 1

    while len(selected) < bits_per_table:

        best_score = -1e9
        best_bit = None

        for b in remaining:

            corr_pen = corr[b, selected].max()   # IMPORTANT FIX

            score = (
                bit_entropy[b]
                - corr_penalty * corr_pen
                - usage_penalty * usage[b]
            )

            if score > best_score:
                best_score = score
                best_bit = b

        selected.append(best_bit)
        remaining.remove(best_bit)
        usage[best_bit] += 1

    return torch.tensor(selected)


def build_table(codes, selected_bits):

    buckets = defaultdict(list)

    for i, code in enumerate(codes):
        key = tuple(code[selected_bits].tolist())
        buckets[key].append(i)

    return buckets


def build_entropy_tables(
        codes,
        bit_entropy,
        corr,
        n_tables=8,
        bits_per_table=12,
        corr_penalty=0.3,
        usage_penalty=0.2,
        seed=0):

    torch.manual_seed(seed)

    B = codes.shape[1]
    usage = torch.zeros(B)

    tables = []

    for t in range(n_tables):

        selected_bits = select_bits(
            bit_entropy=bit_entropy,
            corr=corr,
            usage=usage,
            bits_per_table=bits_per_table,
            corr_penalty=corr_penalty,
            usage_penalty=usage_penalty,
        )

        buckets = build_table(codes, selected_bits)

        tables.append({
            "bits": selected_bits,
            "buckets": buckets
        })

    return tables


@torch.no_grad()
def eval(model, data_loader, args):

    import utils

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = "Eval"

    model.eval()

    all_codes = []
    all_labels = []

    # -------------------------
    # encode dataset
    # -------------------------
    for images, labels in metric_logger.log_every(data_loader, 1, header):

        images = images.cuda(non_blocking=True)

        output = model(images)

        codes = (output > 0).int().cpu()

        all_codes.append(codes)
        all_labels.append(labels.cpu())

    all_codes = torch.cat(all_codes)
    all_labels = torch.cat(all_labels)

    # -------------------------
    # exact hash stats
    # -------------------------
    exact = defaultdict(list)

    for i, c in enumerate(all_codes):
        exact[tuple(c.tolist())].append(i)

    sizes = np.array([len(v) for v in exact.values()])

    print("\n=== Exact Hash ===")
    print("samples:", len(all_codes))
    print("buckets:", len(exact))
    print("avg size:", sizes.mean())
    print("median:", np.median(sizes))
    print("max:", sizes.max())
    print("singletons:", (sizes == 1).sum())

    # -------------------------
    # BIT STATISTICS (ONCE)
    # -------------------------
    bit_entropy, corr = compute_bit_statistics(all_codes)

    print("\n=== Bit Stats ===")
    print("mean entropy:", bit_entropy.mean().item())
    print("max entropy:", bit_entropy.max().item())

    # -------------------------
    # MULTI-PROBE TABLES
    # -------------------------
    tables = build_entropy_tables(
        codes=all_codes,
        bit_entropy=bit_entropy,
        corr=corr,
        n_tables=args.n_tables,
        bits_per_table=args.bits_per_table,
        corr_penalty=args.corr_penalty,
        usage_penalty=args.usage_penalty,
    )

    print("\n=== Multi-Probe Tables ===")

    for t, table in enumerate(tables):

        buckets = table["buckets"]
        bits = table["bits"]

        bucket_sizes = np.array([len(v) for v in buckets.values()])

        probs = bucket_sizes / bucket_sizes.sum()
        ent = -(probs * np.log2(probs)).sum()

        print(f"\nTable {t}")
        print("bits:", bits.tolist())
        print("buckets:", len(buckets))
        print("avg size:", bucket_sizes.mean())
        print("median:", np.median(bucket_sizes))
        print("max:", bucket_sizes.max())
        print("entropy:", ent)

    return tables, all_codes, all_labels


#################### Sampling ####################


def sample_random(n_samples, n_dataset): # random sampling baseline

    return random.sample(range(n_dataset), n_samples)


# def sample_uniform_table(table, n_samples): # one table sampling

#     bucket_keys = list(table["buckets"].keys())

#     random.shuffle(bucket_keys)

#     selected = set()

#     while len(selected) < n_samples:

#         progress = False

#         for key in bucket_keys:

#             idx = random.choice(table["buckets"][key])

#             selected.add(idx)

#             progress = True

#             if len(selected) == n_samples:
#                 break

#         if not progress:
#             break

#     return list(selected)


def sample_uniform_table(table, budget): # one table sampling

    # Copy buckets so we don't modify the originals
    buckets = []

    for bucket in table["buckets"].values():
        bucket = bucket.copy()
        random.shuffle(bucket)
        buckets.append(bucket)

    pointers = [0] * len(buckets)

    selected = []

    while len(selected) < budget:

        progress = False

        for i, bucket in enumerate(buckets):

            if pointers[i] >= len(bucket):
                continue

            selected.append(bucket[pointers[i]])
            pointers[i] += 1
            progress = True

            if len(selected) == budget:
                break

        if not progress:
            break

    return selected


# def sample_multi_tables(tables, n_samples): # sampling across tables

#     selected = set()

#     while len(selected) < n_samples:

#         progress = False

#         for table in tables:

#             bucket_keys = list(table["buckets"].keys())
#             random.shuffle(bucket_keys)

#             for key in bucket_keys:

#                 idx = random.choice(table["buckets"][key])

#                 if idx not in selected:
#                     selected.add(idx)
#                     progress = True

#                 if len(selected) == n_samples:
#                     break

#             if len(selected) == n_samples:
#                 break

#         if not progress:
#             break

#     return list(selected)


def sample_multi_tables(tables, budget): # sampling across tables

    processed_tables = []

    for table in tables:

        buckets = []

        for bucket in table["buckets"].values():
            bucket = bucket.copy()
            random.shuffle(bucket)
            buckets.append(bucket)

        processed_tables.append({
            "buckets": buckets,
            "ptr": [0] * len(buckets)
        })

    selected = set()

    while len(selected) < budget:

        progress = False

        for table in processed_tables:

            for i, bucket in enumerate(table["buckets"]):

                ptr = table["ptr"][i]

                if ptr >= len(bucket):
                    continue

                idx = bucket[ptr]
                table["ptr"][i] += 1

                if idx not in selected:
                    selected.add(idx)
                    progress = True

                if len(selected) == budget:
                    break

            if len(selected) == budget:
                break

        if not progress:
            break

    return list(selected)


def evaluate_subset(indices, labels):

    subset_labels = labels[indices].numpy()

    counts = Counter(subset_labels)

    n_classes = int(labels.max()) + 1

    hist = np.zeros(n_classes)

    for c, v in counts.items():
        hist[c] = v

    probs = hist / hist.sum()

    entropy = -(probs[probs > 0] *
                np.log2(probs[probs > 0])).sum()

    represented = np.sum(hist > 0)

    print("=" * 60)
    print(f"Subset size           : {len(indices)}")
    print(f"Represented classes   : {represented}/{n_classes}")
    print(f"Class entropy         : {entropy:.3f}")
    print(f"Largest class         : {hist.max():.0f}")
    print(f"Smallest non-zero     : {hist[hist>0].min():.0f}")
    print("=" * 60)

    return hist


def compare_to_dataset(indices, labels):

    subset = labels[indices].numpy()

    n_classes = int(labels.max()) + 1

    full_hist = np.bincount(labels.numpy(), minlength=n_classes)
    subset_hist = np.bincount(subset, minlength=n_classes)

    full_prob = full_hist / full_hist.sum()
    subset_prob = subset_hist / subset_hist.sum()

    tv = 0.5 * np.abs(full_prob - subset_prob).sum()

    kl = np.sum(
        subset_prob *
        np.log((subset_prob + 1e-12) /
               (full_prob + 1e-12))
    )

    print(f"TV distance : {tv:.4f}")
    print(f"KL divergence: {kl:.4f}")



if __name__ == '__main__':
    parser = argparse.ArgumentParser('DINO', parents=[get_args_parser()])
    args = parser.parse_args()
    eval_bits(args)