import torch
from torch import nn as nn
import torch.nn.functional as F


class ChessNet(nn.Module):
    def __init__(self):
        super(ChessNet, self).__init__()

        self.conv1 = nn.Conv2d(12, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)

        self.fc1 = nn.Linear(64 * 8 * 8, 128)

        # 64 from-squares * 64 to-squares action space
        self.policy_head = nn.Linear(128, 4096)
        self.value_head = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))

        policy = self.policy_head(x)
        value = torch.tanh(self.value_head(x))

        return policy, value