torchrun --nnodes=1 --nproc_per_node=4 train/train.py \
    --config-file configs/simdino_b16_reg4_config.yaml \
    --output-dir ../experiments/v2/simdinov2/simdinov2_b16_reg4_dp0.2_noibot \
    --track_wandb \
    train.dataset_path=ImageNet:split=TRAIN:root=../dataroot/ImageNet:extra=../dataroot/ImageNet \
    train.batch_size_per_gpu=256 \
    ibot.loss_weight=0