import numpy as np
from transformers import Trainer, TrainerCallback, TrainingArguments, TrainerState, TrainerControl
from admm import admm_loss

class ADMMTrainer(Trainer):
    """
    A custom Trainer that incorporates ADMM loss into the training process.
    """
    def __init__(self, *args, admm_manager=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.admm_manager = admm_manager

    def compute_loss(self, model, inputs, return_outputs=False):
        """
        Overrides the default loss computation to add the ADMM penalty.
        """
        outputs = model(**inputs)
        base_loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
        
        if self.admm_manager is not None and self.is_in_train:
            total_loss = admm_loss(model, base_loss, self.admm_manager, self.optimizer)
            return (total_loss, outputs) if return_outputs else total_loss
        
        return (base_loss, outputs) if return_outputs else base_loss

class ADMMCallback(TrainerCallback):
    """
    A TrainerCallback that handles ADMM structure updates and budget scheduling on a step-based basis.
    """
    def __init__(self, admm_manager, num_pruning_steps, rho_multiplier, sparsity_schedule, target_param_ratio):
        self.admm_manager = admm_manager
        self.num_pruning_steps = num_pruning_steps
        self.rho_multiplier = rho_multiplier
        self.sparsity_schedule = sparsity_schedule
        self.target_param_ratio = target_param_ratio
        self.pruning_steps_to_run = []

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Calculate total budget and the specific steps for pruning at the start of training.
        """
        self.total_potential_cost = sum(l.weight_cost * l.rank for l in self.admm_manager.lora_layers)
        self.final_target_budget = self.total_potential_cost * self.target_param_ratio
        self.initial_budget = self.total_potential_cost
        
        if self.num_pruning_steps > 0 and state.max_steps > 0:
            pruning_points = np.linspace(0, state.max_steps, self.num_pruning_steps + 1, dtype=int)
            self.pruning_steps_to_run = list(np.unique(pruning_points)[1:])
        print(f"ADMM structure will be updated at steps: {self.pruning_steps_to_run}")

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, optimizer=None, **kwargs):
        """
        At the end of each step, update the target budget and, if it is a designated pruning step, the ADMM structure.
        """
        # Update target budget based on the sparsity schedule (step-based)
        linear_progress = state.global_step / state.max_steps
        
        if self.sparsity_schedule == 'cubic':
            progress = linear_progress ** 3
        else: # linear
            progress = linear_progress
        
        self.admm_manager.target_budget = self.initial_budget * (1 - progress) + self.final_target_budget * progress
        
        # Update ADMM structure if it's a designated pruning step
        if state.global_step in self.pruning_steps_to_run:
            print(f"\nUpdating ADMM structure at step {state.global_step}...")
            print(f"Target Budget Ratio: {self.admm_manager.target_budget / self.total_potential_cost:.4f}")
            self.admm_manager.update_structure(optimizer)
            self.admm_manager.rho *= self.rho_multiplier
            print(f"New Rho: {self.admm_manager.rho:.6f}")
