ARG="$1"

torchrun --nnodes=1 --nproc_per_node=4 --master_port=29505 bitsv2/eval/knn.py \
    --config-file bitsv2/configs/dino_b16_reg4_config.yaml \
    --pretrained-weights ${ARG}/eval/training_125099/teacher_checkpoint.pth \
    --output-dir ${ARG}/eval/training_125099/knn \
    --train-dataset ImageNet:split=TRAIN:root=dataroot/ImageNet:extra=dataroot/ImageNet \
    --val-dataset ImageNet:split=VAL:root=dataroot/ImageNet:extra=dataroot/ImageNet