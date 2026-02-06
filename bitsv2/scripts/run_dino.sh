torchrun --nnodes=1 --nproc_per_node=4 train/train.py \
    --config-file configs/dino_b16_reg4_config.yaml \
    --output-dir ../experiments/v2/dinov2/dinov2_b16_reg4 \
    --track_wandb \
    train.dataset_path=ImageNet:split=TRAIN:root=../dataroot/ImageNet:extra=../dataroot/ImageNet \
    train.batch_size_per_gpu=256