import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from dataclasses import dataclass
from typing import List, Tuple, Dict

@dataclass
class ModelConfig:
    """Configuration for the neural network model."""
    input_dim: int
    hidden_layers: List[int]
    output_dim: int
    activation: nn.Module
    device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@dataclass
class TrainingConfig:
    """Configuration for the training process."""
    epochs: int = 20000
    batch_size: int = 160
    initial_lr: float = 0.001
    lr_decay_factor: float = 0.1
    lr_decay_epochs: int = 4000
    lambda_ode_a_init: float = -6.7  # Initial lambda for PDE residual
    lambda_ode_c_init: float = -6.7   # Initial lambda for boundary conditions
    lambda_mass_bal_init: float = -6.7
    lambda_ic_a_init: float = -6.7
    lambda_ic_c_init: float = -6.7
    adaptive_lambda: bool = True
    adaptive_rate: float = 0.01

class PINN(nn.Module):
    """Standard Feedforward Neural Network for PINN"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.layers = self._build_layers(config)
        self.activation = config.activation
        self.device = config.device
        
    def _build_layers(self, config: ModelConfig) -> nn.ModuleList:
        """Construct neural network layers with Xavier initialization."""
        layer_sizes = [config.input_dim] + config.hidden_layers + [config.output_dim]
        layers = nn.ModuleList()
        
        for i in range(len(layer_sizes) - 1):
            layer = nn.Linear(layer_sizes[i], layer_sizes[i + 1])
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            layers.append(layer)
            
        return layers
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        for i, layer in enumerate(self.layers[:-1]):
            x = self.activation(layer(x))
        return self.layers[-1](x)


def C_B_PSSA(C_A,C_C,k1,k2,k3):
    C_A_pos = torch.clamp(C_A, min=0)
    C_C_pos = torch.clamp(C_C, min=0)

    C_B=(-k3*C_C_pos + torch.sqrt((k3*C_C_pos)**2 + 4*k2*k1*C_A_pos + 1e-12)) / (2*k2+1e-12)
    return C_B


def ode_loss(model, t_interior, k1, k2, k3, w_A, w_C, include_mb_error):
    """Computes the ODE residual loss for C_A and C_C"""
    t_interior.requires_grad_(True)
    # Forward pass through model
    # Model predictions
    # print(model(t_interior))
    C_A, C_C = model(t_interior)[:,0], model(t_interior)[:,1]
    # First derivative
    dCA_dt = torch.autograd.grad(C_A, t_interior, torch.ones_like(C_A), create_graph=True)[0]
    # Second derivative
    dCC_dt = torch.autograd.grad(C_C, t_interior, torch.ones_like(C_C), create_graph=True)[0]


    C_B=C_B_PSSA(C_A,C_C,k1,k2,k3)

    r_1=k1*C_A
    r_2=k2*C_B**2
    r_3=k3*C_B*C_C

    forcing_term_C_A=r_1-r_3
    residual_C_A_ODE=dCA_dt+forcing_term_C_A

    forcing_term_C_C=-r_2
    residual_C_C_ODE=dCC_dt+forcing_term_C_C

    # we also could enforce a mass balance constraint:
    residual_mass_balance=1-C_A-C_C
    # residual_mass_balance=0*residual_mass_balance
    loss_mass_balance=torch.mean(w_A*residual_mass_balance**2)

    if include_mb_error == True:
        loss_mass_balance=torch.mean(w_A*residual_mass_balance**2)
    else:
        loss_mass_balance=0
    
    # Weighted residual loss (mean squared)
    loss_dCA = torch.mean(w_A*residual_C_A_ODE**2)
    loss_dCC = torch.mean(w_C*residual_C_C_ODE**2)
    
    return loss_dCA+ loss_dCC+ loss_mass_balance

def IC_loss(model, t_IC,w_A_IC, w_C_IC):
    """Computes IC loss for C_A(0)=1 and C_C(0)=0"""
    C_A_bound, C_C_bound = model(t_IC)[:,0],model(t_IC)[:,1]
    # Target ICs
    C_A_true = torch.ones_like(C_A_bound)
    C_C_true = torch.zeros_like(C_C_bound)
    # The target values are 1 and 0 for both ICs
    loss_IC = torch.mean(w_A_IC*(C_A_bound - C_A_true) ** 2+w_C_IC*(C_C_bound - C_C_true) ** 2)

    IC_total = loss_IC
    return IC_total
