#!/bin/sh
#SBATCH -J  base_eval_llama2_7B    # Job name
#SBATCH -o output/base_eval_%j.out # Name of stdout output file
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

# Define output directory for base model evaluation results
BASE_EVAL_DIR="./base_model_eval_results"
mkdir -p "$BASE_EVAL_DIR" # Create the directory if it doesn't exist

# Execute python file for base model evaluation
# The --adapter and --lora_weights arguments are intentionally omitted
# to evaluate the base model without any PEFT adapter.

conda run -n dora_llama python -u commonsense_evaluate_base.py \
    --model LLaMA2-7B \
    --adapter None \
    --dataset boolq \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 | tee -a "$BASE_EVAL_DIR/boolq.txt"

conda run -n dora_llama python -u commonsense_evaluate_base.py \
    --model LLaMA2-7B \
    --adapter None \
    --dataset piqa \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 | tee -a "$BASE_EVAL_DIR/piqa.txt"

conda run -n dora_llama python -u commonsense_evaluate_base.py \
    --model LLaMA2-7B \
    --adapter None \
    --dataset social_i_qa \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 | tee -a "$BASE_EVAL_DIR/social_i_qa.txt"

conda run -n dora_llama python -u commonsense_evaluate_base.py \
    --model LLaMA2-7B \
    --adapter None \
    --dataset hellaswag \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 | tee -a "$BASE_EVAL_DIR/hellaswag.txt"

conda run -n dora_llama python -u commonsense_evaluate_base.py \
    --model LLaMA2-7B \
    --adapter None \
    --dataset winogrande \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 | tee -a "$BASE_EVAL_DIR/winogrande.txt"

conda run -n dora_llama python -u commonsense_evaluate_base.py \
    --model LLaMA2-7B \
    --adapter None \
    --dataset ARC-Challenge \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 | tee -a "$BASE_EVAL_DIR/ARC-Challenge.txt"

conda run -n dora_llama python -u commonsense_evaluate_base.py \
    --model LLaMA2-7B \
    --adapter None \
    --dataset ARC-Easy \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 | tee -a "$BASE_EVAL_DIR/ARC-Easy.txt"

conda run -n dora_llama python -u commonsense_evaluate_base.py \
    --model LLaMA2-7B \
    --adapter None \
    --dataset openbookqa \
    --base_model 'meta-llama/Llama-2-7b-hf' \
    --batch_size 1 | tee -a "$BASE_EVAL_DIR/openbookqa.txt"

date
echo "##### BASE MODEL EVALUATION END #####"