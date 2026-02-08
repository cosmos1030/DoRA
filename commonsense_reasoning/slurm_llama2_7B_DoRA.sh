#!/bin/sh
#SBATCH -J  dora_llama2_7B    # Job name
#SBATCH -o output/%j.out      # Name of stdout output file (%j expands to %jobId)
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
# This ensures that the script can find local files like finetune.py
# sbatch slurm_llama2_7B_DoRA.sh 32 64 ./finetuned_result/dora_r32_lr2e-4 0
cd $SLURM_SUBMIT_DIR

echo "SLURM_SUBMIT_DIR=$SLURM_SUBMIT_DIR"
echo "CUDA_HOME=$CUDA_HOME"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "CUDA_VERSION=$CUDA_VERSION"

## Load modules from llama2_7B_DoRA.sh and slurm_run_train.sh
module load cuda/12.1
module load cudnn/cuda-12.1/8.9.7
module load anaconda3/2022.05

source /home/doyoonkim/.bashrc
source /opt/anaconda3/2022.05/etc/profile.d/conda.sh    #anaconda path

echo "conda command executing"

# Execute python file using conda run for robustness
# Arguments are passed to sbatch, e.g., sbatch slurm_llama2_7B_DoRA.sh 32 64 ./output_dir
# $1: lora_r
# $2: lora_alpha
# $3: output_dir
# SLURM manages CUDA_VISIBLE_DEVICES, so the 4th argument from the example is ignored.
conda run -n dora_llama python -u finetune.py \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --data_path 'commonsense_170k.json' \
    --output_dir "$3" \
    --batch_size 16  --micro_batch_size 16 --num_epochs 3 \
    --learning_rate 2e-4 --cutoff_len 256 --val_set_size 120 \
    --eval_step 80 --save_step 80  --adapter_name dora \
    --target_modules '["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"]' \
    --lora_r "$1" --lora_alpha "$2" --use_gradient_checkpointing \
    --wandb_project dora_finetune \
    --wandb_run_name "dora-r$1-alpha$2"

date

squeue --job $SLURM_JOBID

echo  "##### FINETUNING END, STARTING EVALUATION #####"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset boolq \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$3"|tee -a "$3/boolq.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset piqa \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$3"|tee -a "$3/piqa.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset social_i_qa \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$3"|tee -a "$3/social_i_qa.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset hellaswag \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$3"|tee -a "$3/hellaswag.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset winogrande \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$3"|tee -a "$3/winogrande.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset ARC-Challenge \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$3"|tee -a "$3/ARC-Challenge.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset ARC-Easy \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$3"|tee -a "$3/ARC-Easy.txt"

conda run -n dora_llama python -u commonsense_evaluate.py \
    --model LLaMA2-7B \
    --adapter LoRA \
    --dataset openbookqa \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 \
    --lora_weights "$3"|tee -a "$3/openbookqa.txt"

echo "##### JOB END #####"
