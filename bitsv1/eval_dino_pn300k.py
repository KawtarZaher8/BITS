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
import time
import math
import json
from pathlib import Path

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
    parser.add_argument('--reset', default=False, type=utils.bool_flag,
        help="False for BITS-fixed, True for BITS-reset.")
    parser.add_argument('--resethead_epoch_freq', default=10, type=int, 
        help="Reset frequency (every reset_epoch_freq epochs).")
    parser.add_argument('--resethead_epoch_start', default=0, type=int, 
        help="Epoch to start resetting.")

    # Temperature teacher parameters
    parser.add_argument('--warmup_teacher_temp', default=0.04, type=float,
        help="""Initial value for the teacher temperature: 0.04 works well in most cases.
        Try decreasing it if the training loss does not decrease.""")
    parser.add_argument('--teacher_temp', default=0.07, type=float, help="""Final value (after linear warmup)
        of the teacher temperature. For most experiments, anything above 0.07 is unstable. We recommend
        starting with the default value of 0.04 and increase this slightly if needed.""")
    parser.add_argument('--warmup_teacher_temp_epochs', default=30, type=int,
        help='Number of warmup epochs for the teacher temperature (Default: 30).')

    # Training/Optimization parameters
    parser.add_argument('--compile', type=utils.bool_flag, default=True, help="""Whether or not compile model.""")
    parser.add_argument('--use_fp16', type=utils.bool_flag, default=True, help="""Whether or not
        to use half precision for training. Improves training time and memory requirements,
        but can provoke instability and slight decay of performance. We recommend disabling
        mixed precision if the loss is unstable, if reducing the patch size or if training with bigger ViTs.""")
    parser.add_argument('--weight_decay', type=float, default=0.04, help="""Initial value of the
        weight decay. With ViT, a smaller value at the beginning of training works well.""")
    parser.add_argument('--weight_decay_end', type=float, default=0.4, help="""Final value of the
        weight decay. We use a cosine schedule for WD and using a larger decay by
        the end of training improves performance for ViTs.""")
    parser.add_argument('--clip_grad', type=float, default=3.0, help="""Maximal parameter
        gradient norm if using gradient clipping. Clipping with norm .3 ~ 1.0 can
        help optimization for larger ViT architectures. 0 for disabling.""")
    parser.add_argument('--batch_size_per_gpu', default=64, type=int,
        help='Per-GPU batch-size : number of distinct images loaded on one GPU.')
    parser.add_argument('--epochs', default=100, type=int, help='Number of epochs of training.')
    parser.add_argument('--freeze_last_layer', default=1, type=int, help="""Number of epochs
        during which we keep the output layer fixed. Typically doing so during
        the first epoch helps training. Try increasing this value if the loss does not decrease.""")
    parser.add_argument("--lr", default=0.0005, type=float, help="""Learning rate at the end of
        linear warmup (highest LR used during training). The learning rate is linearly scaled
        with the batch size, and specified here for a reference batch size of 256.""")
    parser.add_argument("--warmup_epochs", default=10, type=int,
        help="Number of epochs for the linear learning-rate warm up.")
    parser.add_argument('--min_lr', type=float, default=1e-6, help="""Target LR at the
        end of optimization. We use a cosine LR schedule with linear warmup.""")
    parser.add_argument('--optimizer', default='adamw', type=str,
        choices=['adamw', 'sgd', 'lars'], help="""Type of optimizer. We recommend using adamw with ViTs.""")
    parser.add_argument('--drop_path_rate', type=float, default=0.1, help="stochastic depth rate")

    # Multi-crop parameters
    parser.add_argument('--global_crops_scale', type=float, nargs='+', default=(0.4, 1.),
        help="""Scale range of the cropped image before resizing, relatively to the origin image.
        Used for large global view cropping. When disabling multi-crop (--local_crops_number 0), we
        recommand using a wider range of scale ("--global_crops_scale 0.14 1." for example)""")
    parser.add_argument('--local_crops_number', type=int, default=8, help="""Number of small
        local views to generate. Set this parameter to 0 to disable multi-crop training.
        When disabling multi-crop we recommend to use "--global_crops_scale 0.14 1." """)
    parser.add_argument('--local_crops_scale', type=float, nargs='+', default=(0.05, 0.4),
        help="""Scale range of the cropped image before resizing, relatively to the origin image.
        Used for small local view cropping of multi-crop.""")

    # Misc
    parser.add_argument('--data_path', default='/lustre/fsn1/projects/rech/oyu/ufm82pm/plantnet300kv2/', type=str,
        help='Please specify path to the ImageNet training data.')
    parser.add_argument('--output_dir', default=".", type=str, help='Path to save logs and checkpoints.')
    parser.add_argument('--saveckp_freq', default=10, type=int, help='Save checkpoint every x epochs.')
    parser.add_argument('--seed', default=0, type=int, help='Random seed.')
    parser.add_argument('--num_workers', default=10, type=int, help='Number of data loading workers per GPU.')
    parser.add_argument("--dist_url", default="env://", type=str, help="""url used to set up
        distributed training; see https://pytorch.org/docs/stable/distributed.html""")
    parser.add_argument("--local_rank", default=0, type=int, help="Please ignore and do not set this argument.")
    parser.add_argument("--track_wandb", action='store_true', help='logging with wandb')
    parser.add_argument("--track_swan", action='store_true', help='log with swanlab')

    # MCR
    parser.add_argument('--coeff', type=float, default=1,
                        help='coefficient of cosine similarity / BCE loss')
    parser.add_argument('--eps', type=float, default=0.05,
                    help='eps for TCR')
    parser.add_argument('--mcr_coeff', type=float, default=1,
                        help='coefficient of TCR')
    parser.add_argument('--reduce_cov', type=int, default=1, help="""Whether or not all_reduce covariance matrices across gpus.""")
    parser.add_argument('--expa_type', type=int, default=1, help="""Whether or not apply smoothing in expansion_term.""")

    # INIT FOR FINETUNING
    parser.add_argument('--init_weights', type=str, default=None, help='Initialization weights for finetuning')
    return parser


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

    # # multi-crop wrapper handles forward with inputs of different resolutions
    # student = utils.MultiCropWrapper(
    #     student, 
    #     DINOHead(embed_dim, args.out_dim, args.use_bn_in_head, args.norm_last_layer, hidden_dim=args.hidden_dim, bottleneck_dim=args.z_dim, train_recipe=args.train_recipe)
    # )
    # teacher = utils.MultiCropWrapper(
    #     teacher,
    #     DINOHead(embed_dim, args.out_dim, args.use_bn_in_head, hidden_dim=args.hidden_dim, bottleneck_dim=args.z_dim, train_recipe=args.train_recipe),
    # )
    # # move networks to gpu
    # student, teacher = student.cuda(), teacher.cuda()
    # # synchronize batch norms (if any)
    # if utils.has_batchnorms(student):
    #     student = nn.SyncBatchNorm.convert_sync_batchnorm(student)
    #     teacher = nn.SyncBatchNorm.convert_sync_batchnorm(teacher)

    #     # we need DDP wrapper to have synchro batch norms working...
    #     teacher = nn.parallel.DistributedDataParallel(teacher, device_ids=[args.gpu])
    #     teacher_without_ddp = teacher.module
    # else:
    #     # teacher_without_ddp and teacher are the same thing
    #     teacher_without_ddp = teacher
    # student = nn.parallel.DistributedDataParallel(student, device_ids=[args.gpu])
    # # teacher and student start with the same weights
    # teacher_without_ddp.load_state_dict(student.module.state_dict())
    # # if args.compile:
    # #     teacher = torch.compile(teacher)
    # #     student = torch.compile(student)
    # # there is no backpropagation through the teacher, so no need for gradients  
    
    # print(f"Student and Teacher are built: they are both {args.arch} network.")

    # # ============ load initialization weights when finetuning ... ============
    # if args.init_weights:
    #     state_dict = torch.load(args.init_weights, weights_only=False)
    #     if "teacher" in state_dict.keys():
    #         state_dict = state_dict["teacher"]
    #     state_dict = {k.removeprefix(f"_orig_mod."): v for k, v in state_dict.items() if k.startswith("_orig_mod.")}
    #     state_dict = {k: v for k, v in state_dict.items() if "last_layer" not in k}
    #     student._orig_mod.module.load_state_dict(state_dict)
    #     teacher_without_ddp.load_state_dict(state_dict)

    eval_stats = eval(model, data_loader, args)


def eval(model, data_loader, args):
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Eval'
    for it, (images, labels) in enumerate(metric_logger.log_every(data_loader, 1, header)):

        # move images to gpu
        images = images.cuda(non_blocking=True)
        output = model(images)
        
        print(output.shape)
        quit()


        # logging
        torch.cuda.synchronize()
        metric_logger.update(loss=loss.item())

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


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


if __name__ == '__main__':
    parser = argparse.ArgumentParser('DINO', parents=[get_args_parser()])
    args = parser.parse_args()
    eval_bits(args)
  