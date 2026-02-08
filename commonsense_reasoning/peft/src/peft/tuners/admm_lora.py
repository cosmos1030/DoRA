# coding=utf-8
# Copyright 2024-present the ADMM-LoRA authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import List, Optional, Union

from ..utils import PeftConfig, PeftType, transpose

@dataclass
class AdmmLoraConfig(PeftConfig):
    """
    This is the configuration class to store the configuration of an ADMM-LoRA model.
    """
    r: int = field(default=8, metadata={"help": "LoRA attention dimension"})
    target_modules: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={
            "help": "List of module names or regex expression of the module names to replace with LoRA."
        },
    )
    lora_alpha: int = field(default=8, metadata={"help": "LoRA alpha"})
    lora_dropout: float = field(default=0.0, metadata={"help": "LoRA dropout"})
    fan_in_fan_out: bool = field(
        default=False,
        metadata={"help": "Set this to True if the layer to replace stores weight like (fan_in, fan_out)"},
    )
    bias: str = field(default="none", metadata={"help": "Bias type for LoRA. Can be 'none', 'all' or 'lora_only'"})
    modules_to_save: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": "List of modules apart from LoRA layers to be set as trainable and saved in the final checkpoint."
        },
    )

    def __post_init__(self):
        self.peft_type = PeftType.ADMM_LORA

class AdmmLoraModel(torch.nn.Module):
    """
    Creates an ADMM-LoRA model from a pretrained transformers model.
    """
    def __init__(self, config, model):
        super().__init__()
        self.peft_config = config
        self.model = model
        self._find_and_replace()
        mark_only_lora_as_trainable(self.model, self.peft_config.bias)
        self.forward = self.model.forward

    def _find_and_replace(self):
        is_target_modules_in_base_model = False
        kwargs = {
            "r": self.peft_config.r,
            "lora_alpha": self.peft_config.lora_alpha,
            "lora_dropout": self.peft_config.lora_dropout,
            "fan_in_fan_out": self.peft_config.fan_in_fan_out,
        }
        key_list = [key for key, _ in self.model.named_modules()]
        for key in key_list:
            if isinstance(self.peft_config.target_modules, str):
                target_module_found = re.fullmatch(self.peft_config.target_modules, key)
            else:
                target_module_found = any(key.endswith(target_key) for target_key in self.peft_config.target_modules)

            if target_module_found:
                if not is_target_modules_in_base_model:
                    is_target_modules_in_base_model = True
                
                parent, target, target_name = self._get_submodules(key)
                if isinstance(target, torch.nn.Linear):
                    new_module = ADMMLoRALinear(target, adapter_name=key, **kwargs)
                    self._replace_module(parent, target_name, new_module, target)
                else:
                    warnings.warn(
                        f"Target module {key} is not a nn.Linear layer. ADMM-LoRA is only implemented for nn.Linear layers."
                    )

        if not is_target_modules_in_base_model:
            raise ValueError(
                f"Target modules {self.peft_config.target_modules} not found in the base model. "
                f"Please check the target modules and try again."
            )

    def _get_submodules(self, key):
        parent = self.model.get_submodule(".".join(key.split(".")[:-1]))
        target_name = key.split(".")[-1]
        target = self.model.get_submodule(key)
        return parent, target, target_name

    def _replace_module(self, parent_module, child_name, new_module, old_module):
        setattr(parent_module, child_name, new_module)

        # dispatch to correct device
        for name, module in new_module.named_modules():
            if "lora_" in name:
                module.to(old_module.weight.device)
    
    def __getattr__(self, name: str):
        """Forward missing attributes to the wrapped module."""
        try:
            return super().__getattr__(name)  # defer to nn.Module's logic
        except AttributeError:
            return getattr(self.model, name)

def mark_only_lora_as_trainable(model: nn.Module, bias: str = "none") -> None:
    for n, p in model.named_parameters():
        if "lora_" not in n:
            p.requires_grad = False
    
    if bias == "none":
        return
    elif bias == "all":
        for n, p in model.named_parameters():
            if "bias" in n:
                p.requires_grad = True
    elif bias == "lora_only":
        for m in model.modules():
            if isinstance(m, ADMMLoRALinear) and hasattr(m.base_layer, "bias") and m.base_layer.bias is not None:
                m.base_layer.bias.requires_grad = True
    else:
        raise NotImplementedError

class LoraLayer:
    """
    A base class for LoRA layers.
    """
    def __init__(self, r: int, lora_alpha: int, lora_dropout: float):
        self.r = r
        self.lora_alpha = lora_alpha
        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        self.scaling = self.lora_alpha / self.r

class ADMMLoRALinear(nn.Module, LoraLayer):
    """
    An nn.Linear layer augmented with ADMM-controllable LoRA adapters.
    """
    def __init__(
        self,
        base_layer: nn.Linear,
        adapter_name: str, # required for peft
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,
        merge_weights: bool = False,
        **kwargs,
    ):
        super().__init__()
        LoraLayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
        self.base_layer = base_layer
        self.fan_in_fan_out = fan_in_fan_out
        self.rank = r
        self.merged = False
        self.disable_adapters = False
        self.merge_weights = merge_weights

        # LoRA parameters
        if r > 0:
            self.lora_A = nn.Linear(self.in_features, r, bias=False)
            self.lora_B = nn.Linear(r, self.out_features, bias=False)
            nn.init.kaiming_uniform_(self.lora_A.weight, a=5**0.5)
            nn.init.zeros_(self.lora_B.weight)
        
        # ADMM structure variables (z: rank importance mask, u: dual variable)
        self.register_buffer('z', torch.ones(r))
        self.register_buffer('u', torch.zeros(r))

        # Layer cost for budgeting (d_in + d_out for a single rank in a linear layer)
        self.weight_cost = self.in_features + self.out_features

        # Freeze the original weights
        self.base_layer.weight.requires_grad = False
        self.base_layer.to(self.lora_A.weight.device)


    def unmerge(self):
        if self.r > 0 and self.merged:
            # Unmerge the weights by subtracting the scaled delta weight
            delta_weight = self.lora_B.weight @ self.lora_A.weight
            self.base_layer.weight.data -= delta_weight * self.scaling
            self.merged = False

    def merge(self):
        if self.r > 0 and not self.merged:
            # Merge the weights by adding the scaled delta weight
            delta_weight = self.lora_B.weight @ self.lora_A.weight
            self.base_layer.weight.data += delta_weight * self.scaling
            self.merged = True
            
    def train(self, mode: bool = True):
        # This method is called when model.train() or model.eval() is called
        super().train(mode)
        if self.merge_weights and not mode:
            self.merge()
        elif self.merged:
            self.unmerge()

    def forward(self, x: torch.Tensor):
        previous_dtype = x.dtype
        
        if self.disable_adapters:
            if self.r > 0 and self.merged:
                self.unmerge()
            return self.base_layer(x)

        if self.r > 0 and self.merged:
            return self.base_layer(x)

        # Get output from the frozen base layer
        base_out = self.base_layer(x)

        if self.r > 0:
            x = self.lora_dropout(x)
            lora_A_out = self.lora_A(x.to(self.lora_A.weight.dtype))
            
            # Apply the ADMM mask 'z' to the intermediate output
            masked_A_out = lora_A_out * self.z
            
            lora_B_out = self.lora_B(masked_A_out)
            
            return base_out + lora_B_out * self.scaling
        
        return base_out

    @property
    def in_features(self) -> int:
        return self.base_layer.in_features

    @property
    def out_features(self) -> int:
        return self.base_layer.out_features
    
    def __repr__(self) -> str:
        rep = super().__repr__()
        return "admm_" + rep
