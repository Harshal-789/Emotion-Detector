"""
sequence_models.py — Vanilla RNN, LSTM, and BiLSTM for sequence modeling.
All share a common architecture: Embedding → RNN variant → Fully Connected.
"""

import torch
import torch.nn as nn


class SequenceModel(nn.Module):
    """
    Unified sequence model supporting RNN, LSTM, and BiLSTM.
    
    Args:
        vocab_size: Size of vocabulary
        embed_dim: Dimension of word embeddings
        hidden_dim: Hidden state size of RNN
        num_classes: Number of output classes
        model_type: One of 'RNN', 'LSTM', 'BiLSTM'
        num_layers: Number of stacked RNN layers
        dropout_rate: Dropout probability
    """

    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        hidden_dim=128,
        num_classes=7,
        model_type="LSTM",
        num_layers=2,
        dropout_rate=0.3,
    ):
        super(SequenceModel, self).__init__()
        self.model_type = model_type
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        bidirectional = model_type == "BiLSTM"
        self.num_directions = 2 if bidirectional else 1

        # Embedding layer (learned word vectors)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # RNN variant
        rnn_dropout = dropout_rate if num_layers > 1 else 0.0
        if model_type == "RNN":
            self.rnn = nn.RNN(
                embed_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
                bidirectional=False,
            )
        elif model_type == "LSTM":
            self.rnn = nn.LSTM(
                embed_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
                bidirectional=False,
            )
        elif model_type == "BiLSTM":
            self.rnn = nn.LSTM(
                embed_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
                bidirectional=True,
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        # Fully connected classifier
        fc_input_dim = hidden_dim * self.num_directions
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Sequential(
            nn.Linear(fc_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        # x shape: (batch, seq_len) — integer token IDs
        embedded = self.embedding(x)  # (batch, seq_len, embed_dim)

        if self.model_type in ("LSTM", "BiLSTM"):
            rnn_out, (hidden, _) = self.rnn(embedded)
        else:
            rnn_out, hidden = self.rnn(embedded)

        # Use the last hidden state(s)
        if self.num_directions == 2:
            # Concatenate forward and backward last hidden states
            hidden_fwd = hidden[-2]  # last layer forward
            hidden_bwd = hidden[-1]  # last layer backward
            hidden_cat = torch.cat((hidden_fwd, hidden_bwd), dim=1)
        else:
            hidden_cat = hidden[-1]  # last layer

        out = self.dropout(hidden_cat)
        out = self.fc(out)
        return out
