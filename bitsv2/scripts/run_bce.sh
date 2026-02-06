torchrun --nnodes=1 --nproc_per_node=4 train/train.py \
    --config-file configs/bits_b16_reg4_config.yaml \
    --output-dir ../experiments/v2/bitsv2/test1_bits_b16_reg4_mcrcoeff0.1_noibot \
    --track_wandb \
    train.dataset_path=ImageNet:split=TRAIN:root=../dataroot/ImageNet:extra=../dataroot/ImageNet \
    train.batch_size_per_gpu=256 \
    dino.mcr.expa_coeff=0.1 \
    ibot.loss_weight=0