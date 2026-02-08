#!/bin/sh
#SBATCH -J  eval_llama2_7B    # Job name
#SBATCH -o output/eval_%j.out # Name of stdout output file
#SBATCH -t 3-00:00:00         # Run time (hh:mm:ss)

#### Select  GPU
#SBATCH -p A100               # partiton
#SBATCH   --nodes=1           # number of nodes
#SBATCH   --ntasks=1           # number of tasks
#SBATCH   --ntasks-per-node=1
#SBATCH --cpus-per-task=8     # number of cpus
#SBATCH  --gres=gpu:1

# Change to the directory where sbatch was invoked
cd $SLURM_SUBMIT_DIR

echo "SLURM_SUBMIT_DIR=$SLURM_SUBMIT_DIR"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

## Load modules
module load cuda/12.1
module load cudnn/cuda-12.1/8.9.7
module load anaconda3/2022.05
source /home/doyoonkim/.bashrc
source /opt/anaconda3/2022.05/etc/profile.d/conda.sh

echo "conda command executing"

# Execute python file
# $1: Path to the finetuned LoRA/DoRA weights
# example: sbatch slurm_llama2_7B_DoRA_eval.sh /home/doyoonkim/admm_lora/DoRA/commonsense_reasoning/finetuned_result/dora_r32_lr2e-4
# sbatch slurm_llama2_7B_DoRA_eval_modified.sh /home/doyoonkim/admm_lora/DoRA/commonsense_reasoning/finetuned_result/admm-r32-a64-t0.9-optadamw_torch-rho_m1.0-nps30-sschedcubic-pe1-fte2-rho_i5e-8

RUN_BASE_DIR="$1"

# Find the latest checkpoint directory within RUN_BASE_DIR
# This assumes checkpoint directories are named checkpoint-XXXXX.
# If no checkpoint-XXXXX subdirectories are found, it assumes RUN_BASE_DIR itself is the final model directory.
LATEST_CHECKPOINT_DIR=$(find "$RUN_BASE_DIR" -maxdepth 1 -type d -name "checkpoint-*" | sort -V | tail -n 1)

if [ -z "$LATEST_CHECKPOINT_DIR" ]; then
    echo "Warning: No 'checkpoint-*' directory found in $RUN_BASE_DIR. Assuming $RUN_BASE_DIR itself contains the adapter files."
    LATEST_CHECKPOINT_DIR="$RUN_BASE_DIR"
fi

echo "Using LORA_WEIGHTS from: $LATEST_CHECKPOINT_DIR"
echo "Saving evaluation results to: $RUN_BASE_DIR"

# Based on llama2_7B_DoRA_eval.sh
conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset boolq \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$LATEST_CHECKPOINT_DIR"|tee -a "$RUN_BASE_DIR/boolq.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset piqa \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$LATEST_CHECKPOINT_DIR"|tee -a "$RUN_BASE_DIR/piqa.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset social_i_qa \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$LATEST_CHECKPOINT_DIR"|tee -a "$RUN_BASE_DIR/social_i_qa.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset hellaswag \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$LATEST_CHECKPOINT_DIR"|tee -a "$RUN_BASE_DIR/hellaswag.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset winogrande \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$LATEST_CHECKPOINT_DIR"|tee -a "$RUN_BASE_DIR/winogrande.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset ARC-Challenge \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$LATEST_CHECKPOINT_DIR"|tee -a "$RUN_BASE_DIR/ARC-Challenge.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset ARC-Easy \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$LATEST_CHECKPOINT_DIR"|tee -a "$RUN_BASE_DIR/ARC-Easy.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset openbookqa \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$LATEST_CHECKPOINT_DIR"|tee -a "$RUN_BASE_DIR/openbookqa.txt"

date
echo "##### EVALUATION END #####"