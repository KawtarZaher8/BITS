# torchrun --nnodes=1 --nproc_per_node=2 --master_port=29501 main_dino.py \
#     --arch vit_small --patch_size 16 --batch_size_per_gpu 256 --local_crops_number 10 \
#     --norm_last_layer False \
#     --train_recipe dino \
#     --clip_grad 0.3 \
#     --output_dir ../experiments/v1/dinov1/dinov1_s16_bs512 \
#     --data_path ../dataroot/ImageNet/train \
#     # --track_wandb

# torchrun --nnodes=1 --nproc_per_node=2 --master_port=29501 main_dino.py \
#     --arch vit_small --patch_size 16 --batch_size_per_gpu 256 --local_crops_number 10 \
#     --train_recipe simdino \
#     --clip_grad 0.3 \
#     --output_dir ../experiments/v1/simdinov1/simdinov1_s16_bs512 \
#     --data_path ../dataroot/ImageNet/train \
#     # --track_wandb

torchrun --nnodes=1 --nproc_per_node=2 --master_port=29501 main_dino.py \
    --arch vit_small --patch_size 16 --batch_size_per_gpu 128 --local_crops_number 10 \
    --train_recipe bits \
    --clip_grad 1.0 --mcr_coeff 0.1 --min_lr 0.00005 \
    --output_dir ../experiments/v1/bitsv1/bitsv1_fixed_s16_bs256 \
    --data_path ../dataroot/ImageNet/train \
    # --track_wandb

torchrun --nnodes=1 --nproc_per_node=2 --master_port=29501 main_dino.py \
    --arch vit_small --patch_size 16 --batch_size_per_gpu 128 --local_crops_number 10 \
    --train_recipe bits --reset True \
    --clip_grad 1.0 --mcr_coeff 0.1 --min_lr 0.00005 \
    --output_dir ../experiments/v1/bitsv1/bitsv1_reset_s16_bs256 \
    --data_path ../dataroot/ImageNet/train \
    # --track_wandb