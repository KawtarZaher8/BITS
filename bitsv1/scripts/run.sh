torchrun --nnodes=1 --nproc_per_node=4 --master_port=29501 main_dino.py \
    --arch vit_base --patch_size 16 --batch_size_per_gpu 64 --local_crops_number 10 \
    --train_recipe bits --reset true --resethead_epoch_freq 10 --resethead_epoch_start 0 \
    --eps 0.05 --coeff 1 --clip_grad 1.0 --mcr_coeff 0.1 --min_lr 0.00005 \
    --output_dir ../experiments/BITS-reset \
    --data_path ../dataroot/ImageNet/train \
    # --track_wandb