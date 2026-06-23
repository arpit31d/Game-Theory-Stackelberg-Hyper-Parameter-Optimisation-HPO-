"""
MLP Neural Network model for classification tasks.
Configurable architecture with Xavier initialisation.
"""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    Multi-Layer Perceptron for classification.

    Architecture:
        Input → Linear(128) → ReLU → Dropout(0.3)
              → Linear(64)  → ReLU → Dropout(0.3)
              → Linear(num_classes)
    """

    def __init__(self, num_features, num_classes, hidden1=128, hidden2=64, dropout=0.3):
        super(MLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(num_features, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        """Apply Xavier uniform initialisation to all linear layers."""
        for module in self.network:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.network(x)


def create_model(num_features, num_classes, dropout=0.3):
    """Factory function to create a fresh MLP instance."""
    return MLP(num_features, num_classes, dropout=dropout)

