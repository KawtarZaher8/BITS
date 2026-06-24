torchrun --nnodes=1 --nproc_per_node=4 --master_port=29505 eval_knn.py \
    --arch vit_base --patch_size 16 --batch_size_per_gpu 1024 \
    --pretrained_weights $1 \
    --data_path $2 \
    --num_classes $3