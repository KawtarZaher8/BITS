torchrun --nnodes=1 --nproc_per_node=2 --master_port=29505 eval_linear.py \
    --arch vit_base --patch_size 16 --batch_size_per_gpu 512 \
    --n_last_blocks 1 --avgpool_patchtokens True --epochs 100 \
    --pretrained_weights $1 \
    --data_path $2 \
    --num_labels $3