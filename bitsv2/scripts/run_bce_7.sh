torchrun --nnodes=1 --nproc_per_node=4 train/train.py \
    --config-file configs/bits_b16_reg4_separateibothead_config.yaml \
    --output-dir ../experiments/v2/bitsv2/test2_bits_b16_reg4_mcrcoeff0.3_dp0.2_cg1.0_teachermom0.96_separateibothead8 \
    --track_wandb \
    train.dataset_path=ImageNet:split=TRAIN:root=../dataroot/ImageNet:extra=../dataroot/ImageNet \
    train.batch_size_per_gpu=256 \
    dino.mcr.expa_coeff=0.3 \
    student.drop_path_rate=0.2 \
    optim.clip_grad=1.0 \
    ibot.head_bottleneck_dim=8 \
    teacher.momentum_teacher=0.96
