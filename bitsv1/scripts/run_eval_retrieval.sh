python eval_retrieval.py \
    --arch vit_base --patch_size 16 --batch_size 512 \
    --pretrained_model $1 \
    --data_dir $2 \
    --perform_head_based_retrieval