import torch
from torch import nn
import torch.nn.functional as F

class DQN(nn.Module):
    def __init__(
            self, 
            state_dim: int, 
            action_dim: int, 
            hidden_dim: int = 256,
            num_layers: int = 2
        ):

        super().__init__()

        self.layers = nn.ModuleList()

        self.layers.append(nn.Linear(state_dim, hidden_dim))

        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))

        self.layers.append(nn.Linear(hidden_dim, action_dim))

    
    def forward(
            self, 
            x
        ):

        for layer in self.layers[:-1]:
            x = F.relu(layer(x))

        return self.layers[-1](x)


if __name__ == "__main__":
    dqn = DQN(state_dim=8, action_dim=4, hidden_dim=256, num_layers=3)
    print(dqn(torch.randn(1, 8)))