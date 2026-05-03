"""
baseline_mlp.py — Baseline Multilayer Perceptron for emotion classification.
Uses TF-IDF input vectors, with Dropout and BatchNorm for regularization.
Demonstrates gradient descent, backpropagation, and L2/Dropout regularization.
"""

import torch
import torch.nn as nn


class BaselineMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, dropout_rate=0.4):
        super(BaselineMLP, self).__init__()
        self.network = nn.Sequential(
            # Layer 1
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            # Layer 2
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            # Output
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x):
        return self.network(x)
