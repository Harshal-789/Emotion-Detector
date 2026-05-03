# Training Results — Model Comparison

| Model | Test Accuracy | Test F1-Score | Test Loss |
|-------|:------------:|:------------:|:---------:|
| Baseline MLP | 0.8815 | 0.8457 | 0.4289 |
| Autoencoder+MLP | 0.3475 | 0.0860 | 1.5634 |
| Vanilla RNN | 0.3475 | 0.0860 | 1.5607 |
| LSTM | 0.3475 | 0.0860 | 1.5586 |
| BiLSTM | 0.9215 | 0.8820 | 0.2519 |

## Loss Curves

All loss curve plots are saved as PNG files in this `docs/` directory.

## Key Observations

- The **BiLSTM** model is expected to outperform other architectures due to bidirectional context.
- The **Baseline MLP** with TF-IDF provides a strong non-sequential baseline.
- The **Autoencoder** demonstrates dimensionality reduction but may lose discriminative features.
- **Vanilla RNN** struggles with longer sequences due to vanishing gradients.
