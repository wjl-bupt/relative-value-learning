import torch as th
import torch.nn as nn
import os
import numpy as np
from time import time   


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    th.nn.init.orthogonal_(layer.weight, std)
    th.nn.init.constant_(layer.bias, bias_const)
    return layer


class ResidualBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim = None, activation = nn.SiLU(),*args, **kwargs):
        super().__init__(*args, **kwargs)
        if hidden_dim == None:
            hidden_dim = input_dim * 4
        # self.layer_norm = nn.LayerNorm(input_dim)
        self.block = nn.Sequential(
            nn.LayerNorm(input_dim),
            layer_init(nn.Linear(input_dim, hidden_dim)),
            # nn.GELU(approximate="tanh"),
            activation,
            layer_init(nn.Linear(hidden_dim, input_dim)),
            # activation,
        )

        # self.block = nn.Sequential(

        # )
    
    def forward(self, x):
        identity = x
        block_out = self.block(x)

        return identity + block_out

class SimBaEncoder(nn.Module):
    def __init__(self, input_dim, block_num, hidden_dim, activation = nn.SiLU(),*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.activation = activation
        self.pre_encoder = nn.Sequential(
            layer_init(nn.Linear(input_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            activation,
        )
        self.residual_encoder = nn.Sequential(*[ResidualBlock(input_dim = hidden_dim, activation=activation) for _ in range(block_num)])
        self.ln2 = nn.LayerNorm(hidden_dim)
    
    def forward(self, x):
        fc_out = self.pre_encoder(x)
        feature_ = self.residual_encoder(fc_out)
        
        return self.activation(self.ln2(feature_))

class SimBaPolicyNetwork(nn.Module):

    """ PPO Policy Network """

    def __init__(self, input_dim, number_of_actions):
        super(SimBaPolicyNetwork, self).__init__()

        self.observation_encoder = SimBaEncoder(
            input_dim = input_dim,
            block_num = 2,
            hidden_dim = 256,
            activation = nn.Tanh(),
        )
        
        self.action_net = layer_init(nn.Linear(256, number_of_actions, bias = True), std = 0.01)
        self.log_std = nn.Parameter(th.zeros((number_of_actions,)))

    def forward(self, x):
        latent = self.observation_encoder(x)
        mu = self.action_net(latent)
        return mu, self.log_std