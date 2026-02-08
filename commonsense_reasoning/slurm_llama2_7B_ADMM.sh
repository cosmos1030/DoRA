#!/bin/sh
#SBATCH -J  admm_llama2_7B    # Job name
#SBATCH -o output/admm_%j.out      # Name of stdout output file (%j expands to %jobId)
#SBATCH -t 3-00:00:00         # Run time (hh:mm:ss) 

#### Select  GPU
#SBATCH -p A100               # partiton
#SBATCH   --nodes=1           # number of nodes
#SBATCH   --ntasks=1           # number of tasks
#SBATCH   --ntasks-per-node=1
#SBATCH --cpus-per-task=8     # number of cpus

# >>> Number of GPUs <<< #
#SBATCH  --gres=gpu:1

# We change to the directory where sbatch was invoked.
cd $SLURM_SUBMIT_DIR

echo "SLURM_SUBMIT_DIR=$SLURM_SUBMIT_DIR"
echo "CUDA_HOME=$CUDA_HOME"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "CUDA_VERSION=$CUDA_VERSION"

## Load modules
module load cuda/12.1
module load cudnn/cuda-12.1/8.9.7
module load anaconda3/2022.05

source /home/doyoonkim/.bashrc
source /opt/anaconda3/2022.05/etc/profile.d/conda.sh    #anaconda path

echo "conda command executing"

# Execute python file using conda run for robustness
# Arguments are passed to sbatch
# $1: lora_r
# $2: lora_alpha
# $3: target_param_ratio
# $4: optim
# $5: rho_multiplier
# $6: num_pruning_steps (e.g., 10)
# $7: sparsity_schedule (e.g., 'linear' or 'cubic')
# $8: pruning_epochs
# $9: ft_epochs
# $10: initial_rho
# example: sbatch slurm_llama2_7B_ADMM.sh 32 64 0.9 adamw_torch 1.0 30 cubic 1 2 5e-8

# Define a dynamic run name and output directory based on parameters
RUN_NAME="admm-r$1-a$2-t$3-opt$4-rho_m$5-nps$6-ssched$7-pe$8-fte${9}-rho_i${10}"

# Export WANDB_NAME environment variable for wandb to pick up
export WANDB_NAME="$RUN_NAME"

conda run -n dora_llama python -u finetune_admm.py \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --data_path 'commonsense_170k.json' \
    --output_dir "./finetuned_result/$RUN_NAME" \
    --lora_r "$1" \
    --lora_alpha "$2" \
    --target_param_ratio "$3" \
    --optim "$4" \
    --rho_multiplier "$5" \
    --num_pruning_steps "$6" \
    --sparsity_schedule "$7" \
    --pruning_epochs "$8" \
    --ft_epochs "${9}" \
    --batch_size 16 \
    --micro_batch_size 16 \
    --learning_rate 2e-4 \
    --cutoff_len 256 \
    --val_set_size 120 \
    --saliency_criterion 'fisher_global' \
    --use_gradient_checkpointing \
    --wandb_project "dora_finetune" \
    --initial_rho "${10}" \

date

squeue --job $SLURM_JOBID

echo  "##### FINETUNING END, STARTING EVALUATION #####"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset boolq \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 4 \
    --lora_weights "./finetuned_result/$RUN_NAME"|tee -a "./finetuned_result/$RUN_NAME/boolq.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset piqa \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 4 \
    --lora_weights "./finetuned_result/$RUN_NAME"|tee -a "./finetuned_result/$RUN_NAME/piqa.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset social_i_qa \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 4 \
    --lora_weights "./finetuned_result/$RUN_NAME"|tee -a "./finetuned_result/$RUN_NAME/social_i_qa.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset hellaswag \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 4 \
    --lora_weights "./finetuned_result/$RUN_NAME"|tee -a "./finetuned_result/$RUN_NAME/hellaswag.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset winogrande \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 4 \
    --lora_weights "./finetuned_result/$RUN_NAME"|tee -a "./finetuned_result/$RUN_NAME/winogrande.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset ARC-Challenge \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 4 \
    --lora_weights "./finetuned_result/$RUN_NAME"|tee -a "./finetuned_result/$RUN_NAME/ARC-Challenge.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset ARC-Easy \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 4 \
    --lora_weights "./finetuned_result/$RUN_NAME"|tee -a "./finetuned_result/$RUN_NAME/ARC-Easy.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset openbookqa \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 4 \
    --lora_weights "./finetuned_result/$RUN_NAME"|tee -a "./finetuned_result/$RUN_NAME/openbookqa.txt"

echo "##### JOB END #####"