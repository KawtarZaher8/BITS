CONFIG="$1"
EXPE="$2"

torchrun --nnodes=1 --nproc_per_node=4 --master_port=29506 bitsv2/eval/knn.py \
    --config-file ${CONFIG} \
    --pretrained-weights ${EXPE}/eval/training_125099/teacher_checkpoint.pth \
    --output-dir ${EXPE}/eval/training_125099/knn \
    --train-dataset ImageNet:split=TRAIN:root=dataroot/ImageNet:extra=dataroot/ImageNet \
    --val-dataset ImageNet:split=VAL:root=dataroot/ImageNet:extra=dataroot/ImageNet