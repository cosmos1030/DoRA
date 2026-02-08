# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import os
import sys
from typing import List

# Add local peft library to path
sys.path.append(os.path.join(os.getcwd(), "peft/src/"))

import fire
import torch
import transformers
from datasets import load_dataset

from peft import (
    get_peft_model,
    AdmmLoraConfig,
    prepare_model_for_int8_training,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaTokenizer

from admm import ADMMManager, physical_slicing
from admm_trainer import ADMMTrainer, ADMMCallback

def train(
        # model/data params
        base_model: str = "",
        data_path: str = "yahma/alpaca-cleaned",
        output_dir: str = "./admm-lora-llama",
        load_8bit : bool = False,
        
        # ADMM Mode Hyperparameters
        pruning_epochs: int = 1,
        ft_epochs: int = 2,
        sparsity_schedule: str = 'linear',
        target_param_ratio: float = 0.5,
        initial_rho: float = 5e-5,
        rho_multiplier: float = 1.0, 
        num_pruning_steps: int = 10, # Control the number of pruning events
        saliency_criterion: str = 'fisher_global',
        no_physical_slicing: bool = False, # control physical slicing

        # training hyperparams (shared between stages)
        batch_size: int = 128,
        micro_batch_size: int = 4,
        learning_rate: float = 2e-4,
        optim: str = "adamw_torch",
        cutoff_len: int = 256,
        val_set_size: int = 120,
        use_gradient_checkpointing: bool = False,
        
        # lora hyperparams
        lora_r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.05,
        target_modules: List[str] = [
            "q_proj",
            "k_proj",
            "v_proj",
            "up_proj",
            "down_proj",
        ],
        
        # llm hyperparams
        train_on_inputs: bool = True,
        group_by_length: bool = False,
        
        # wandb params
        wandb_project: str = "",
        wandb_run_name: str = "",
        wandb_watch: str = "",
        wandb_log_model: str = "",
        resume_from_checkpoint: str = None,
):
    print(f"Starting ADMM-LoRA fine-tuning with args: {locals()}")

    gradient_accumulation_steps = batch_size // micro_batch_size
    device_map = "auto"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
        gradient_accumulation_steps = gradient_accumulation_steps // world_size

    # Set up wandb
    use_wandb = len(wandb_project) > 0
    if use_wandb:
        os.environ["WANDB_PROJECT"] = wandb_project
        if wandb_run_name:
            os.environ["WANDB_NAME"] = wandb_run_name
        if len(wandb_watch) > 0:
            os.environ["WANDB_WATCH"] = wandb_watch
        if len(wandb_log_model) > 0:
            os.environ["WANDB_LOG_MODEL"] = wandb_log_model

    # --- Load Model and Tokenizer ---
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        load_in_8bit=load_8bit,
        torch_dtype=torch.float16,
        device_map=device_map,
    )
    
    if "Llama-3" in base_model:
        tokenizer = AutoTokenizer.from_pretrained(base_model)
    else:
        tokenizer = LlamaTokenizer.from_pretrained(base_model)

    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "left"

    # --- Prepare Dataset ---
    def tokenize(prompt, add_eos_token=True):
        result = tokenizer(
            prompt, truncation=True, max_length=cutoff_len, padding=False, return_tensors=None
        )
        if (result["input_ids"][-1] != tokenizer.eos_token_id and len(result["input_ids"]) < cutoff_len and add_eos_token):
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_mask"].append(1)
        result["labels"] = result["input_ids"].copy()
        return result

    def generate_prompt(data_point):
        # sorry about the formatting disaster gotta move fast
        if data_point["input"]:
            return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

                    ### Instruction:
                    {data_point["instruction"]}
                    
                    ### Input:
                    {data_point["input"]}
                    
                    ### Response:
                    {data_point["output"]}""" # noqa: E501
        else:
            return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.  

                    ### Instruction:
                    {data_point["instruction"]}
                    
                    ### Response:
                    {data_point["output"]}""" # noqa: E501

    def generate_and_tokenize_prompt(data_point):
        full_prompt = generate_prompt(data_point)
        tokenized_full_prompt = tokenize(full_prompt)
        if not train_on_inputs:
            user_prompt = generate_prompt({**data_point, "output": ""})
            tokenized_user_prompt = tokenize(user_prompt, add_eos_token=False)
            user_prompt_len = len(tokenized_user_prompt["input_ids"])

            tokenized_full_prompt["labels"] = [
                                                  -100
                                              ] * user_prompt_len + tokenized_full_prompt["labels"][
                                                                    user_prompt_len:
                                                                    ]  # could be sped up, probably
        return tokenized_full_prompt

    if data_path.endswith(".json"):
        data = load_dataset("json", data_files=data_path)
    else:
        data = load_dataset(data_path)

    # --- Apply ADMM-LoRA ---
    model = prepare_model_for_int8_training(model, use_gradient_checkpointing=use_gradient_checkpointing)
    
    config = AdmmLoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    # --- ADMM Pruning Stage ---
    print("\n" + "="*25 + f" Starting ADMM Pruning Phase ({pruning_epochs} Epochs) " + "="*25)
    
    manager = ADMMManager(
        model,
        target_param_ratio=target_param_ratio,
        rho=initial_rho,
        saliency_criterion=saliency_criterion
    )

    if val_set_size > 0:
        train_val = data["train"].train_test_split(test_size=val_set_size, shuffle=True, seed=42)
        train_data = train_val["train"].shuffle().map(generate_and_tokenize_prompt)
        val_data = train_val["test"].shuffle().map(generate_and_tokenize_prompt)
    else:
        train_data = data["train"].shuffle().map(generate_and_tokenize_prompt)
        val_data = None
        
    pruning_trainer = ADMMTrainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=val_data,
        args=transformers.TrainingArguments(
            per_device_train_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=100,
            num_train_epochs=pruning_epochs, # This remains here for the Trainer itself
            learning_rate=learning_rate,
            fp16=True,
            logging_steps=10,
            optim=optim,
            evaluation_strategy="steps" if val_set_size > 0 else "no",
            save_strategy="no", # Checkpointing handled by fine-tuning stage
            output_dir=output_dir,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            report_to="wandb" if use_wandb else None,
            # run_name is now set via environment variable WANDB_NAME
        ),
        data_collator=transformers.DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True),
        admm_manager=manager,
        callbacks=[ADMMCallback(manager, num_pruning_steps, rho_multiplier, sparsity_schedule, target_param_ratio)],
    )
    model.config.use_cache = False
    pruning_trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    
    if not no_physical_slicing:
        print("\nADMM Pruning Finished. Starting physical slicing...")
        physical_slicing(model)
        model = model.to(device_map[""] if ddp else device_map) 
        torch.cuda.empty_cache()
        print("Physical Slicing Completed.")
    else:
        print("\nADMM Pruning Finished. Skipping physical slicing.")
    
    model.print_trainable_parameters()

    # --- Fine-tuning Stage ---
    print("\n" + "="*25 + f" Starting Fine-tuning Phase ({ft_epochs} Epochs) " + "="*25)

    # Re-initialize trainer without ADMM manager for standard fine-tuning
    from transformers import Trainer # import standard trainer
    ft_trainer = Trainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=val_data,
        args=transformers.TrainingArguments(
            per_device_train_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=50,
            num_train_epochs=ft_epochs,
            learning_rate=learning_rate / 2, # Use a smaller LR for fine-tuning
            fp16=True,
            logging_steps=10,
            optim=optim,
            evaluation_strategy="steps" if val_set_size > 0 else "no",
            save_strategy="steps",
            eval_steps=80,
            save_steps=80,
            output_dir=output_dir,
            save_total_limit=3,
            load_best_model_at_end=True if val_set_size > 0 else False,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            report_to="wandb" if use_wandb else None,
            # run_name is now set via environment variable WANDB_NAME
        ),
        data_collator=transformers.DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True),
    )
    # The ADMM callback is not needed here
    ft_trainer.train()

    print("\nFine-tuning Finished. Saving final model.")
    model.save_pretrained(output_dir)
    print(f"Final ADMM-LoRA model saved to {output_dir}")

if __name__ == "__main__":
    fire.Fire(train)
