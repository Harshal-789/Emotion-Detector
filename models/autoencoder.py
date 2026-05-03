"""
autoencoder.py — Autoencoder for dimensionality reduction of TF-IDF text features.
Learns a compressed latent representation, which is then fed to a small MLP classifier.
"""

import torch
import torch.nn as nn


class TextAutoencoder(nn.Module):
    """Encoder–Decoder that learns compressed text representations."""

    def __init__(self, input_dim, hidden_dim=512, latent_dim=128):
        super(TextAutoencoder, self).__init__()

        # Encoder: input_dim → hidden_dim → latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )

        # Decoder: latent_dim → hidden_dim → input_dim
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed

    def encode(self, x):
        """Return only the latent representation."""
        return self.encoder(x)


class AutoencoderClassifier(nn.Module):
    """Uses a pre-trained autoencoder's encoder + a small MLP for classification."""

    def __init__(self, autoencoder, latent_dim, num_classes, dropout_rate=0.3):
        super(AutoencoderClassifier, self).__init__()
        self.encoder = autoencoder.encoder
        # Freeze encoder weights during classifier training
        for param in self.encoder.parameters():
            param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        with torch.no_grad():
            latent = self.encoder(x)
        return self.classifier(latent)
