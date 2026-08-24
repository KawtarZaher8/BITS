#!/bin/bash
#SBATCH -J PlantBITS
#SBATCH -A oyu@h100
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --ntasks=4 # <- was 4 / 1
#SBATCH --ntasks-per-node=4 # <- was 4 / 1
#SBATCH --cpus-per-task=10 # <- was 10 / 40
#SBATCH --gres=gpu:4
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH -o /lustre/fsn1/projects/rech/oyu/ufm82pm/bits_job_output/plantclef2024/vitb/%j.out
#SBATCH -e /lustre/fsn1/projects/rech/oyu/ufm82pm/bits_job_output/plantclef2024/vitb/%j.err

export PYTHON_ROOT=$SCRATCH_oyu/python311/install
export PATH=$PYTHON_ROOT/bin:$PATH
export LD_LIBRARY_PATH=$PYTHON_ROOT/lib:$LD_LIBRARY_PATH
export PIP_CACHE_DIR=$SCRATCH_oyu/python311/simdino_env/cache/
source $SCRATCH_oyu/python311/simdino_env/bin/activate

# ------------------------------------------------------------
# CRITICAL: TorchInductor / Triton MUST use node-local /tmp
# ------------------------------------------------------------
unset XDG_CACHE_DIR
unset TMPDIR
unset TEMP
unset TMP
export TORCHINDUCTOR_CACHE_DIR=/tmp/torch_inductor_${SLURM_JOB_ID}_${SLURM_PROCID}
export TORCHDYNAMO_CACHE_DIR=/tmp/torch_dynamo_${SLURM_JOB_ID}_${SLURM_PROCID}
export TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID}_${SLURM_PROCID}

# ------------------------------------------------------------
# Distributed setup
# ------------------------------------------------------------
# export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
# export MASTER_PORT=29500
# export MASTER_PORT=$((10000 + SLURM_JOB_ID % 50000))
# export WORLD_SIZE=$SLURM_NTASKS
# export RANK=$SLURM_PROCID
# export LOCAL_RANK=$SLURM_LOCALID

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
# export WORLD_SIZE=$SLURM_NTASKS
# export RANK=$SLURM_PROCID
# export LOCAL_RANK=$SLURM_LOCALID

# echo "HOST:       $(hostname)"
# echo "MASTER_ADDR: $MASTER_ADDR"
# echo "MASTER_PORT: $MASTER_PORT"
# echo "WORLD_SIZE:  $WORLD_SIZE"
# echo "RANK:        $RANK"
# echo "LOCAL_RANK:  $LOCAL_RANK"
# echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"


# ------------------------------------------------------------
# Run training
# ------------------------------------------------------------
# srun python3 bitsv1/main_dino_pc2024.py \
#     --arch vit_base --patch_size 16 --batch_size_per_gpu 64 --local_crops_number 10 \
#     --train_recipe bits --eps 0.05 --coeff 1 --clip_grad 1.0 --mcr_coeff 0.1 --min_lr 0.00005 \
#     --output_dir /lustre/fsn1/projects/rech/oyu/ufm82pm/bits_exps_plantclef2024/ \
#     --data_path /lustre/fsn1/projects/rech/oyu/ufm82pm/PlantCLEF2024/ \
#     --compile False


srun bash -c '

    export WORLD_SIZE=$SLURM_NTASKS
    export RANK=$SLURM_PROCID
    export LOCAL_RANK=$SLURM_LOCALID

    echo "HOST:        $(hostname)"
    echo "MASTER_ADDR: $MASTER_ADDR"
    echo "MASTER_PORT: $MASTER_PORT"
    echo "WORLD_SIZE:  $WORLD_SIZE"
    echo "RANK:        $RANK"
    echo "LOCAL_RANK:  $LOCAL_RANK"
    echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

    python3 bitsv1/main_dino_pc2024.py \
        --arch vit_base --patch_size 16 --batch_size_per_gpu 64 --local_crops_number 10 \
        --train_recipe bits --eps 0.05 --coeff 1 --clip_grad 1.0 --mcr_coeff 0.1 --min_lr 0.00005 \
        --output_dir /lustre/fsn1/projects/rech/oyu/ufm82pm/bits_exps_plantclef2024/ \
        --data_path /lustre/fsn1/projects/rech/oyu/ufm82pm/PlantCLEF2024/ \
        --compile False
'

# torchrun \
#     --nnodes=1 \
#     --nproc_per_node=4 \
#     --master_port=$((10000 + SLURM_JOB_ID % 50000)) \
#     bitsv1/main_dino_pc2024.py \
#     --arch vit_base --patch_size 16 --batch_size_per_gpu 64 --local_crops_number 10 \
#     --train_recipe bits --eps 0.05 --coeff 1 --clip_grad 1.0 --mcr_coeff 0.1 --min_lr 0.00005 \
#     --output_dir /lustre/fsn1/projects/rech/oyu/ufm82pm/bits_exps_plantclef2024/ \
#     --data_path /lustre/fsn1/projects/rech/oyu/ufm82pm/PlantCLEF2024/ \
#     --compile False