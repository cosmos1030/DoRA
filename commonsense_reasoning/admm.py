import torch
import torch.nn as nn

# This will be the new ADMM-LoRA layer for Linear modules, which we will define in a later step.
# We import it here to avoid circular dependencies and make the ADMM logic self-contained.
from peft.tuners.admm_lora import ADMMLoRALinear

# ==============================================================================
# 2. ADMM Manager & Pruning Logic
# ==============================================================================

def _calculate_importance(layer, criterion, optimizer):
    """Helper function to calculate importance score for a given layer based on a criterion."""
    if 'fisher' in criterion:
        lora_A_param = layer.lora_A.weight
        lora_B_param = layer.lora_B.weight
        
        # Get the squared gradients from the optimizer's state (approximates Fisher info)
        f_a = optimizer.state.get(lora_A_param, {}).get('exp_avg_sq', torch.ones_like(lora_A_param))
        f_b = optimizer.state.get(lora_B_param, {}).get('exp_avg_sq', torch.ones_like(lora_B_param))
        
        # Calculate importance per rank
        imp_a = torch.sum(f_a * (lora_A_param ** 2), dim=1)  # Sum over in_features, result is shape (r,)
        imp_b = torch.sum(f_b * (lora_B_param ** 2), dim=0)  # Sum over out_features, result is shape (r,)
        return imp_a + imp_b
        
    elif criterion == 'magnitude_l1':
        imp_a = torch.sum(torch.abs(layer.lora_A.weight), dim=1)
        imp_b = torch.sum(torch.abs(layer.lora_B.weight), dim=0)
        return imp_a + imp_b
    elif criterion == 'magnitude_l2':
        return torch.norm(layer.lora_B.weight, dim=0) * torch.norm(layer.lora_A.weight, dim=1)
    else:
        raise ValueError(f"Unknown saliency criterion: {criterion}")

class ADMMManager:
    """
    Manages the ADMM-based structured pruning process for LoRA layers.
    """
    def __init__(self, model, initial_budget_ratio=1.0, target_param_ratio=0.5, rho=0.01, saliency_criterion='fisher_global'):
        self.model = model
        self.rho = rho
        self.lora_layers = [m for m in model.modules() if isinstance(m, ADMMLoRALinear)]
        self.saliency_criterion = saliency_criterion
        self.target_param_ratio = target_param_ratio

        total_potential_cost = sum(l.weight_cost * l.rank for l in self.lora_layers)
        self.target_budget = total_potential_cost * initial_budget_ratio
        
    @torch.no_grad()
    def update_structure(self, optimizer):
        """
        Updates the pruning mask 'z' for all ADMM-LoRA layers based on the saliency criterion and budget.
        This function implements the global pruning logic.
        """
        all_ranks_info = []
        importances_by_layer = []

        for i, l in enumerate(self.lora_layers):
            importance = _calculate_importance(l, self.saliency_criterion, optimizer)
            importances_by_layer.append(importance.detach().clone())

            # Efficiency score: (importance + dual_variable) / cost_of_one_rank
            efficiency = (importance + l.u) / l.weight_cost

            for r_idx in range(l.rank):
                all_ranks_info.append({
                    'layer_idx': i, 'rank_idx': r_idx,
                    'efficiency': efficiency[r_idx].item(),
                    'cost': l.weight_cost
                })
        
        # Sort all ranks from all layers globally by their efficiency score
        all_ranks_info.sort(key=lambda x: x['efficiency'], reverse=True)

        current_spent = 0
        new_z_dict = {i: torch.zeros(l.rank, device=l.z.device) for i, l in enumerate(self.lora_layers)}

        # Greedily select the most efficient ranks until the budget is met (Knapsack problem approximation)
        for rank_info in all_ranks_info:
            if current_spent + rank_info['cost'] <= self.target_budget:
                new_z_dict[rank_info['layer_idx']][rank_info['rank_idx']] = 1.0
                current_spent += rank_info['cost']
            else:
                new_z_dict[rank_info['layer_idx']][rank_info['rank_idx']] = 0.0

        # Update z (pruning mask) and u (dual variable) for each layer
        for i, l in enumerate(self.lora_layers):
            importance_for_dual = importances_by_layer[i]
            new_z = new_z_dict[i]
            l.u.add_(importance_for_dual - new_z)
            l.z.copy_(new_z)

@torch.no_grad()
def physical_slicing(model):
    """
    Physically removes the pruned ranks from the ADMMLoRALinear layers to reduce model size.
    """
    print("Starting physical slicing of LoRA layers...")
    for name, m in model.named_modules():
        if isinstance(m, ADMMLoRALinear):
            alive_idx = torch.where(m.z > 0.5)[0]
            new_rank = len(alive_idx)

            if new_rank < m.rank:
                print(f"  Layer '{name}': Old rank = {m.rank}, New rank = {new_rank}")
                # Create new nn.Linear layers with the reduced rank
                new_lora_A = nn.Linear(m.lora_A.in_features, new_rank, bias=False).to(m.lora_A.weight.device, dtype=m.lora_A.weight.dtype)
                new_lora_A.weight.data = m.lora_A.weight.data[alive_idx, :].clone()

                new_lora_B = nn.Linear(new_rank, m.lora_B.out_features, bias=False).to(m.lora_B.weight.device, dtype=m.lora_B.weight.dtype)
                new_lora_B.weight.data = m.lora_B.weight.data[:, alive_idx].clone()
                
                # Replace the old layers with the new, smaller ones
                m.lora_A = new_lora_A
                m.lora_B = new_lora_B
                
                # Update the layer's rank and reset ADMM buffers
                m.rank = new_rank
                m.register_buffer('z', torch.ones(new_rank, device=m.lora_A.weight.device))
                m.register_buffer('u', torch.zeros(new_rank, device=m.lora_A.weight.device))

    print("Physical Slicing Completed.")


def admm_loss(model, base_loss, manager, optimizer):
    """
    Calculates the combined loss (base loss + ADMM penalty).
    """
    admm_penalty = 0
    rho = manager.rho
    
    for m in model.modules():
        if isinstance(m, ADMMLoRALinear):
            importance = _calculate_importance(m, manager.saliency_criterion, optimizer)
            # The ADMM penalty pushes the importance score towards z (0 or 1)
            admm_penalty += (rho / 2) * torch.sum((importance - m.z + m.u)**2)
            
    return base_loss + admm_penalty
