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


# class PlantCLEFDataset(torch.utils.data.Dataset):

#     def __init__(self, root, split, transform=None):
#         self.root = root
#         self.transform = transform

#         csv_path = os.path.join(
#             root,
#             "PlantCLEF2024singleplanttrainingdata.csv"
#         )

#         # PlantCLEF CSV uses ';' as separator
#         df = pd.read_csv(
#             csv_path,
#             sep=";",
#             low_memory=False,
#         )

#         # Keep requested split
#         df = df[df["learn_tag"] == split]

#         # ---------------------------------------------------------
#         # Create a consistent species_id -> contiguous label mapping
#         # ---------------------------------------------------------
#         #
#         # IMPORTANT:
#         # The mapping must be the same for train/val/test.
#         # Therefore we build it from the complete CSV, not just
#         # the current split.
#         #
#         all_species_ids = sorted(
#             pd.read_csv(
#                 csv_path,
#                 sep=";",
#                 usecols=["species_id"],
#                 low_memory=False,
#             )["species_id"]
#             .dropna()
#             .unique()
#         )

#         self.label_map = {
#             int(species_id): idx
#             for idx, species_id in enumerate(all_species_ids)
#         }

#         # ---------------------------------------------------------
#         # Build samples
#         # ---------------------------------------------------------
#         self.samples = []

#         for _, row in df.iterrows():

#             species_id = int(row["species_id"])

#             self.samples.append(
#                 (
#                     row["image_name"],
#                     self.label_map[species_id],
#                 )
#             )

#         print(f"Loaded {len(self.samples)} {split} images.")
#         print(f"Found {len(self.label_map)} plant classes.")

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):

#         file_name, label = self.samples[idx]

#         img_path = os.path.join(
#             self.root,
#             file_name,
#         )

#         image = Image.open(img_path).convert("RGB")

#         if self.transform is not None:
#             image = self.transform(image)

#         return image, label

class PlantCLEFDataset(torch.utils.data.Dataset):

    def __init__(self, root, split, transform=None):
        self.root = root
        self.transform = transform

        # ---------------------------------------------------------
        # Paths
        # ---------------------------------------------------------
        csv_path = os.path.join(
            root,
            "PlantCLEF2024singleplanttrainingdata.csv"
        )

        self.image_root = os.path.join(
            root,
            "images_max_side_800"
        )

        # ---------------------------------------------------------
        # Load CSV
        # ---------------------------------------------------------
        df = pd.read_csv(
            csv_path,
            sep=";",
            low_memory=False,
        )

        # ---------------------------------------------------------
        # Build a GLOBAL species_id -> contiguous label mapping
        #
        # IMPORTANT:
        # The mapping is built from the complete dataset, not from
        # the current split, so train/val/test use identical labels.
        # ---------------------------------------------------------
        all_species_ids = np.sort(
            df["species_id"]
            .dropna()
            .unique()
        )

        self.label_map = {
            int(species_id): idx
            for idx, species_id in enumerate(all_species_ids)
        }

        # Reverse mapping can be useful later
        self.idx_to_species_id = {
            idx: species_id
            for species_id, idx in self.label_map.items()
        }

        # ---------------------------------------------------------
        # Keep requested split
        # ---------------------------------------------------------
        df = df[df["learn_tag"] == split]

        # ---------------------------------------------------------
        # Build samples
        #
        # Images are stored as:
        #
        # images_max_side_800/
        #     <species_id>/
        #         <image_name>
        #
        # Example:
        #
        # images_max_side_800/1355868/abcdef....jpg
        # ---------------------------------------------------------
        species_ids = df["species_id"].to_numpy()
        image_names = df["image_name"].to_numpy()

        self.samples = [
            (
                os.path.join(
                    self.image_root,
                    str(int(species_id)),
                    image_name,
                ),
                self.label_map[int(species_id)],
            )
            for image_name, species_id in zip(
                image_names,
                species_ids,
            )
        ]

        print(f"Loaded {len(self.samples)} {split} images.")
        print(f"Found {len(self.label_map)} plant classes.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        img_path, label = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label
        

def train_dino(args):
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
    transform = DataAugmentationDINO(
        args.global_crops_scale,
        args.local_crops_scale,
        args.local_crops_number,
    )
    #dataset = datasets.ImageFolder(args.data_path, transform=transform)
    dataset = PlantCLEFDataset(args.data_path, "train", transform)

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

    # multi-crop wrapper handles forward with inputs of different resolutions
    student = utils.MultiCropWrapper(
        student, 
        DINOHead(embed_dim, args.out_dim, args.use_bn_in_head, args.norm_last_layer, hidden_dim=args.hidden_dim, bottleneck_dim=args.z_dim, train_recipe=args.train_recipe)
    )
    teacher = utils.MultiCropWrapper(
        teacher,
        DINOHead(embed_dim, args.out_dim, args.use_bn_in_head, hidden_dim=args.hidden_dim, bottleneck_dim=args.z_dim, train_recipe=args.train_recipe),
    )
    # move networks to gpu
    student, teacher = student.cuda(), teacher.cuda()
    # synchronize batch norms (if any)
    if utils.has_batchnorms(student):
        student = nn.SyncBatchNorm.convert_sync_batchnorm(student)
        teacher = nn.SyncBatchNorm.convert_sync_batchnorm(teacher)

        # we need DDP wrapper to have synchro batch norms working...
        teacher = nn.parallel.DistributedDataParallel(teacher, device_ids=[args.gpu])
        teacher_without_ddp = teacher.module
    else:
        # teacher_without_ddp and teacher are the same thing
        teacher_without_ddp = teacher
    student = nn.parallel.DistributedDataParallel(student, device_ids=[args.gpu])
    # teacher and student start with the same weights
    teacher_without_ddp.load_state_dict(student.module.state_dict())
    if args.compile:
        teacher = torch.compile(teacher)
        student = torch.compile(student)
    # there is no backpropagation through the teacher, so no need for gradients
    for p in teacher.parameters():
        p.requires_grad = False
    
    
    print(f"Student and Teacher are built: they are both {args.arch} network.")

    # ============ preparing loss ... ============
    if args.train_recipe == "dino":
        dino_loss = DINOLoss(
            args.out_dim,
            args.local_crops_number + 2,  # total number of crops = 2 global crops + local_crops_number
            args.warmup_teacher_temp,
            args.teacher_temp,
            args.warmup_teacher_temp_epochs,
            args.epochs,
        ).cuda()
    elif args.train_recipe == "contrastive":
        dino_loss = ConLoss(
            args.local_crops_number + 2,
        )
    else:
        dino_loss = MCRLoss(
            args.local_crops_number + 2,  # total number of crops = 2 global crops + local_crops_number
            args.train_recipe,
            args.reduce_cov,
            args.expa_type,
            args.eps,
            args.coeff,
            args.mcr_coeff
        ).cuda()

    # ============ preparing optimizer ... ============
    params_groups = utils.get_params_groups(student)
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(params_groups, fused=True)  # to use with ViTs
    elif args.optimizer == "sgd":
        optimizer = torch.optim.SGD(params_groups, lr=0, momentum=0.9, fused=True)  # lr is set by scheduler
    elif args.optimizer == "lars":
        optimizer = utils.LARS(params_groups, fused=True)  # to use with convnet and large batches
    # for mixed precision training
    fp16_scaler = None
    if args.use_fp16:
        fp16_scaler = torch.cuda.amp.GradScaler()

    # ============ init schedulers ... ============
    lr_schedule = utils.cosine_scheduler(
        args.lr * (args.batch_size_per_gpu * utils.get_world_size()) / 256.,  # linear scaling rule
        args.min_lr,
        args.epochs, len(data_loader),
        warmup_epochs=args.warmup_epochs,
    )
    wd_schedule = utils.cosine_scheduler(
        args.weight_decay,
        args.weight_decay_end,
        args.epochs, len(data_loader),
    )
    # momentum parameter is increased to 1. during training with a cosine schedule
    momentum_schedule = utils.cosine_scheduler(args.momentum_teacher, 1,
                                               args.epochs, len(data_loader))
    print(f"Loss, optimizer and schedulers ready.")

    # ============ load initialization weights when finetuning ... ============
    if args.init_weights:
        state_dict = torch.load(args.init_weights)
        if "teacher" in state_dict.keys():
            state_dict = state_dict["teacher"]
        state_dict = {k.removeprefix(f"_orig_mod."): v for k, v in state_dict.items() if k.startswith("_orig_mod.")}
        state_dict = {k: v for k, v in state_dict.items() if "last_layer" not in k}
        student._orig_mod.module.load_state_dict(state_dict)
        teacher_without_ddp.load_state_dict(state_dict)

    # ============ optionally resume training ... ============
    to_restore = {"epoch": 0}
    utils.restart_from_checkpoint(
        os.path.join(args.output_dir, "checkpoint.pth"),
        run_variables=to_restore,
        student=student,
        teacher=teacher,
        optimizer=optimizer,
        fp16_scaler=fp16_scaler,
        dino_loss=dino_loss,
    )
    start_epoch = to_restore["epoch"]

    start_time = time.time()
    print("Starting DINO training !")
    for epoch in range(start_epoch, args.epochs):
        data_loader.sampler.set_epoch(epoch)

        # ============ reset heads ... ============
        if args.reset:
            if (args.init_weights or epoch > 0) and epoch >= args.resethead_epoch_start and (epoch % args.resethead_epoch_freq) == 0:
            # if epoch > 0 and epoch >= args.resethead_epoch_start and (epoch % args.resethead_epoch_freq) == 0:
                student_head = student._orig_mod.module.head
                student_head.apply(student_head._init_weights)
                teacher_head = teacher_without_ddp.head
                teacher_head.load_state_dict(student_head.state_dict())

        # ============ training one epoch of DINO ... ============
        train_stats = train_one_epoch(student, teacher, teacher_without_ddp, dino_loss,
            data_loader, optimizer, lr_schedule, wd_schedule, momentum_schedule,
            epoch, fp16_scaler, args)

        # ============ writing logs ... ============
        save_dict = {
            'student': student.state_dict(),
            'teacher': teacher.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch + 1,
            'args': args,
            'dino_loss': dino_loss.state_dict(),
        }
        if fp16_scaler is not None:
            save_dict['fp16_scaler'] = fp16_scaler.state_dict()
        utils.save_on_master(save_dict, os.path.join(args.output_dir, 'checkpoint.pth'))
        if args.saveckp_freq and epoch % args.saveckp_freq == 0:
            utils.save_on_master(save_dict, os.path.join(args.output_dir, f'checkpoint{epoch:04}.pth'))
        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     'epoch': epoch}
        if utils.is_main_process():
            with (Path(args.output_dir) / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


def train_one_epoch(student, teacher, teacher_without_ddp, dino_loss, data_loader,
                    optimizer, lr_schedule, wd_schedule, momentum_schedule,
                    epoch, fp16_scaler, args):
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Epoch: [{}/{}]'.format(epoch, args.epochs)
    for it, (images, _) in enumerate(metric_logger.log_every(data_loader, 10, header)):
        # update weight decay and learning rate according to their schedule
        it = len(data_loader) * epoch + it  # global training iteration
        for i, param_group in enumerate(optimizer.param_groups):
            param_group["lr"] = lr_schedule[it]
            if i == 0:  # only the first group is regularized
                param_group["weight_decay"] = wd_schedule[it]

        # move images to gpu
        images = [im.cuda(non_blocking=True) for im in images]
        # teacher and student forward passes + compute dino loss
        with torch.cuda.amp.autocast(fp16_scaler is not None):
            teacher_output = teacher(images[:2])  # only the 2 global views pass through the teacher
            ###
            # print(type(images))
            # for i, x in enumerate(images):
            #     print(i, x.shape, x.dtype, x.device)
            # quit()
            ###
            student_output = student(images)
            if args.train_recipe == "dino":
                loss = dino_loss(student_output, teacher_output, epoch)
            elif args.train_recipe == "contrastive":
                loss = dino_loss(student_output, teacher_output)
            else:
                loss, comp_loss, expa_loss = dino_loss(student_output, teacher_output)


        if not math.isfinite(loss.item()):
            print("Loss is {}, stopping training".format(loss.item()), force=True)
            if args.train_recipe in ["simdino", "bits"]:
                print("comp_loss is {}".format(comp_loss.item()), force=True)
                print("expa_loss is {}".format(expa_loss.item()), force=True)
            sys.exit(1)

        # student update
        optimizer.zero_grad()
        param_norms = None
        if fp16_scaler is None:
            loss.backward()
            if args.clip_grad:
                param_norms = utils.clip_gradients(student, args.clip_grad)
            utils.cancel_gradients_last_layer(epoch, student,
                                              args.freeze_last_layer)
            optimizer.step()
        else:
            fp16_scaler.scale(loss).backward()
            if args.clip_grad:
                fp16_scaler.unscale_(optimizer)  # unscale the gradients of optimizer's assigned params in-place
                param_norms = utils.clip_gradients(student, args.clip_grad)
            utils.cancel_gradients_last_layer(epoch, student,
                                              args.freeze_last_layer)
            fp16_scaler.step(optimizer)
            fp16_scaler.update()

        # EMA update for the teacher
        with torch.no_grad():
            m = momentum_schedule[it]  # momentum parameter
            # for param_q, param_k in zip(student.module.parameters(), teacher_without_ddp.parameters()):
            #     param_k.data.mul_(m).add_((1 - m) * param_q.detach().data)
            if hasattr(torch, '_foreach_lerp_'):
                torch._foreach_lerp_(list(teacher_without_ddp.parameters()), list(student.module.parameters()), weight=1. - m)
            else:
                torch._foreach_mul_(list(teacher_without_ddp.parameters()), m)
                torch._foreach_add_(list(teacher_without_ddp.parameters()), list(student.module.parameters()), alpha=1. - m)

        # logging
        torch.cuda.synchronize()
        metric_logger.update(loss=loss.item())
        if args.train_recipe in ["simdino", "bits"]:
            metric_logger.update(expa_loss=expa_loss.item())
            metric_logger.update(comp_loss=comp_loss.item())
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        metric_logger.update(wd=optimizer.param_groups[0]["weight_decay"])
        if args.enable_logging:
            logs2wb = {"loss": loss.item(), 
                    "lr": optimizer.param_groups[0]["lr"], 
                    "wd": optimizer.param_groups[0]["weight_decay"]}
            if args.train_recipe in ["simdino", "bits"]:
                logs2wb.update({"expa_loss": expa_loss.item(), 
                                "comp_loss": comp_loss.item(),
                                })
            wandb.log(logs2wb) 
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


class DINOLoss(nn.Module):
    def __init__(self, out_dim, ncrops, warmup_teacher_temp, teacher_temp,
                 warmup_teacher_temp_epochs, nepochs, student_temp=0.1,
                 center_momentum=0.9):
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.ncrops = ncrops
        self.register_buffer("center", torch.zeros(1, out_dim))
        # we apply a warm up for the teacher temperature because
        # a too high temperature makes the training instable at the beginning
        self.teacher_temp_schedule = np.concatenate((
            np.linspace(warmup_teacher_temp,
                        teacher_temp, warmup_teacher_temp_epochs),
            np.ones(nepochs - warmup_teacher_temp_epochs) * teacher_temp
        ))

    def forward(self, student_output, teacher_output, epoch):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        """
        student_out = student_output / self.student_temp
        student_out = student_out.chunk(self.ncrops)

        # teacher centering and sharpening
        temp = self.teacher_temp_schedule[epoch]
        teacher_out = F.softmax((teacher_output - self.center) / temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(2)

        total_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            for v in range(len(student_out)):
                if v == iq:
                    # we skip cases where student and teacher operate on the same view
                    continue
                loss = torch.sum(-q * F.log_softmax(student_out[v], dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1
        total_loss /= n_loss_terms
        self.update_center(teacher_output)
        return total_loss

    @torch.no_grad()
    def update_center(self, teacher_output):
        """
        Update center used for teacher output.
        """
        batch_center = torch.sum(teacher_output, dim=0, keepdim=True)
        dist.all_reduce(batch_center)
        batch_center = batch_center / (len(teacher_output) * dist.get_world_size())

        # ema update
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)

class MCRLoss(nn.Module):
    def __init__(self, ncrops, train_recipe="simdino", reduce_cov=0, expa_type=0, eps=0.5, coeff=1.0, mcr_coeff=1.0):
        super().__init__()
        self.ncrops = ncrops
        self.train_recipe = train_recipe
        self.eps = eps
        self.coeff = coeff
        self.reduce_cov = reduce_cov
        self.expa_type = expa_type
        self.mcr_coeff = mcr_coeff

    def forward(self, student_feat, teacher_feat):
        """
        Expansion Loss and Compression Loss between features of the teacher and student networks.
        """
        student_feat = student_feat.view(self.ncrops, -1, student_feat.shape[-1])
        teacher_feat = teacher_feat.view(2, -1, teacher_feat.shape[-1])
        
        comp_loss = self.calc_compression(student_feat, teacher_feat, self.train_recipe)
        if self.train_recipe == "bits":
            student_feat = nn.functional.normalize(student_feat, dim=-1, p=2)
            teacher_feat = nn.functional.normalize(teacher_feat, dim=-1, p=2)
        if self.expa_type == 0: # only compute expansion on global views
            expa_loss = self.calc_expansion(student_feat[:len(teacher_feat)])
        elif self.expa_type == 1:
            expa_loss = self.calc_expansion((student_feat[:len(teacher_feat)]+teacher_feat)/2) #2,N,B
        loss = - self.coeff * comp_loss - expa_loss
        return loss, -comp_loss.detach(), -expa_loss.detach()
    
    def calc_compression(self, student_feat_list, teacher_feat_list, train_recipe="simdino"):
        """
        Compute compression loss between student and teacher features.
        """
        # Convert lists of tensors to a single tensor for vectorized operations
        if train_recipe == "simdino":
            sim = F.cosine_similarity(teacher_feat_list.unsqueeze(1), student_feat_list.unsqueeze(0), dim=-1)
        ###################################################
        if train_recipe == "bits":
            teacher_targets = (teacher_feat_list > 0).to(dtype = teacher_feat_list.dtype).detach()
            # teacher_targets = torch.sigmoid(teacher_feat_list / 0.1).detach()
            # teacher_targets = torch.bernoulli(torch.sigmoid(teacher_feat_list / 0.1)).to(dtype=teacher_feat_list.dtype).detach()
            # print("Teacher targets: ")
            # print(teacher_targets[0, :5, :].to(dtype=torch.int8))
            # print("Student: ")
            # print(((torch.sigmoid(student_feat_list) > 0.5)*1)[1, :5, :])
            teacher_targets = teacher_targets.unsqueeze(1).expand(-1, len(student_feat_list), -1, -1)
            student_logits = student_feat_list.unsqueeze(0).expand(len(teacher_feat_list), -1, -1, -1)
            bce = F.binary_cross_entropy_with_logits(
                        student_logits / 1,
                        teacher_targets,
                        reduction="none",
                    ).mean(dim=-1)
            sim = -bce
        ###################################################
        sim.view(-1, sim.shape[-1])[:: (len(student_feat_list) + 1), :].fill_(0)  # Trick to fill diagonal
        n_loss_terms = len(teacher_feat_list)* len(student_feat_list) - min(len(teacher_feat_list), len(student_feat_list))
        # Sum the cosine similarities
        comp_loss = sim.mean(-1).sum()/n_loss_terms
        return comp_loss
    
    def calc_expansion(self, feat_list) -> torch.Tensor:
        """
        Compute expansion loss using Coding Rate estimation.
        """
        cov_list = []
        num_views = len(feat_list)
        m, p = feat_list[0].shape
        
        cov_list = [W.T.matmul(W) for W in feat_list]
        cov_list = torch.stack(cov_list)
        N=1
        if dist.is_initialized():
            N = dist.get_world_size()
            if self.reduce_cov == 1:
                cov_list = dist_nn.all_reduce(cov_list)
        scalar = p / (m * N * self.eps)
        I = torch.eye(p, device=cov_list[0].device)
        loss:torch.Tensor = 0
        for i in range(num_views):
            loss += torch.linalg.cholesky_ex(I + scalar * cov_list[i])[0].diagonal().log().sum()
        loss /= num_views
        loss *= (p+N*m)/(p*N*m) # the balancing factor gamma, you can also use the next line. This is ultimately a heuristic, so feel free to experiment.
        loss *= self.mcr_coeff
        # loss *= ((self.eps * N * m) ** 0.5 / p)
        # loss /= 2
        # loss /= (p*N*m)**0.5 # for bce
        # loss *= 1e2
        # loss *= (p+N*m)/(p*N*m)**(3/2)
        # loss *= (self.eps ** 0.5 / p ** 1.5)
        return loss

class ConLoss(nn.Module):
    def __init__(self, ncrops):
        super().__init__()
        self.ncrops = ncrops # = 2 (global) + 10 (local)
        self.criterion = utils.SupConLoss(tau=0.1)

    def forward(self, student_feat, teacher_feat):
        """
        student_feat # ncrops, B, d
        """
        teacher_feat = teacher_feat.view(2, -1, teacher_feat.shape[-1])
        student_feat = student_feat.view(self.ncrops, -1, student_feat.shape[-1])

        student_feat = nn.functional.normalize(student_feat, dim=-1)
        teacher_feat = nn.functional.normalize(teacher_feat, dim=-1)

        teacher_feat = teacher_feat.detach()

        total_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_feat):
            for v in range(len(student_feat)):
                if v == iq:
                    # we skip cases where student and teacher operate on the same view
                    continue
                
                loss = self.criterion(student_feat[v], q)
                
                total_loss += loss
                n_loss_terms += 1
        
        total_loss /= n_loss_terms
        return total_loss
    

def random_posterize(img, min_bits, max_bits):
    bits = random.randint(min_bits, max_bits)
    return transforms.functional.posterize(img, bits)
  

class DataAugmentationDINO(object):
    def __init__(self, global_crops_scale, local_crops_scale, local_crops_number):
        flip_and_color_jitter_and_affine = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                p=0.8
            ),
            # transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply(
                [transforms.Lambda(lambda img: random_posterize(img, 3, 5))],
                p=0.5,
            ),
            transforms.RandomApply(
                [transforms.RandomAffine(degrees=10, translate=(0.1, 0.1))],
                p=0.3,
            ),
        ])

        # normalize = transforms.Compose([
        #     transforms.ToTensor(),
        #     transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        # ])
        normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.442, 0.469, 0.326), (0.235, 0.221, 0.232)), #PN300K stats
        ])

        # first global crop
        self.global_transfo1 = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=global_crops_scale, interpolation=Image.BICUBIC),
            flip_and_color_jitter_and_affine,
            # utils.GaussianBlur(1.0),
            normalize,
        ])
        # second global crop
        self.global_transfo2 = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=global_crops_scale, interpolation=Image.BICUBIC),
            flip_and_color_jitter_and_affine,
            # utils.GaussianBlur(0.1),
            # utils.Solarization(0.2),
            normalize,
        ])
        # transformation for the local small crops
        self.local_crops_number = local_crops_number
        self.local_transfo = transforms.Compose([
            transforms.RandomResizedCrop(96, scale=local_crops_scale, interpolation=Image.BICUBIC),
            flip_and_color_jitter_and_affine,
            # utils.GaussianBlur(p=0.5),
            normalize,
        ])

    def __call__(self, image):
        crops = []
        crops.append(self.global_transfo1(image))
        crops.append(self.global_transfo2(image))
        for _ in range(self.local_crops_number):
            crops.append(self.local_transfo(image))
        return crops


if __name__ == '__main__':
    parser = argparse.ArgumentParser('DINO', parents=[get_args_parser()])
    args = parser.parse_args()
    train_dino(args)
  