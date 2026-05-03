"""
main.py — Full pipeline: trains all 5 models, evaluates, compares, saves results to docs/.
Run: py main.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
import json

from data_loader import load_emotion_data
from preprocessing import TextPreprocessor
from models.baseline_mlp import BaselineMLP
from models.autoencoder import TextAutoencoder, AutoencoderClassifier
from models.sequence_models import SequenceModel
from train import train_model
from evaluate import (
    evaluate_model,
    plot_loss_curves,
    plot_confusion_matrix,
    print_classification_report,
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    DOCS_DIR = "docs"
    os.makedirs(DOCS_DIR, exist_ok=True)

    # ── 1. Data Collection ──────────────────────────────────────────
    df_train, df_val, df_test, class_names = load_emotion_data(max_samples=20000)
    num_classes = len(class_names)

    # ── 2. Preprocessing ───────────────────────────────────────────
    preprocessor = TextPreprocessor(
        max_features_tfidf=5000, max_vocab_seq=10000, max_seq_length=64
    )

    # TF-IDF for MLP and Autoencoder
    preprocessor.fit_tfidf(df_train["text"].tolist())
    X_train_tfidf = preprocessor.transform_tfidf(df_train["text"].tolist())
    X_val_tfidf = preprocessor.transform_tfidf(df_val["text"].tolist())
    X_test_tfidf = preprocessor.transform_tfidf(df_test["text"].tolist())

    # Sequences for RNN/LSTM/BiLSTM
    preprocessor.build_vocab(df_train["text"].tolist())
    X_train_seq = preprocessor.texts_to_sequences(df_train["text"].tolist())
    X_val_seq = preprocessor.texts_to_sequences(df_val["text"].tolist())
    X_test_seq = preprocessor.texts_to_sequences(df_test["text"].tolist())

    y_train = df_train["label"].values
    y_val = df_val["label"].values
    y_test = df_test["label"].values

    # DataLoaders — TF-IDF
    train_tfidf_ds = TensorDataset(torch.tensor(X_train_tfidf), torch.tensor(y_train, dtype=torch.long))
    val_tfidf_ds = TensorDataset(torch.tensor(X_val_tfidf), torch.tensor(y_val, dtype=torch.long))
    test_tfidf_ds = TensorDataset(torch.tensor(X_test_tfidf), torch.tensor(y_test, dtype=torch.long))

    train_tfidf_loader = DataLoader(train_tfidf_ds, batch_size=64, shuffle=True)
    val_tfidf_loader = DataLoader(val_tfidf_ds, batch_size=64)
    test_tfidf_loader = DataLoader(test_tfidf_ds, batch_size=64)

    # DataLoaders — Sequence
    train_seq_ds = TensorDataset(torch.tensor(X_train_seq), torch.tensor(y_train, dtype=torch.long))
    val_seq_ds = TensorDataset(torch.tensor(X_val_seq), torch.tensor(y_val, dtype=torch.long))
    test_seq_ds = TensorDataset(torch.tensor(X_test_seq), torch.tensor(y_test, dtype=torch.long))

    train_seq_loader = DataLoader(train_seq_ds, batch_size=64, shuffle=True)
    val_seq_loader = DataLoader(val_seq_ds, batch_size=64)
    test_seq_loader = DataLoader(test_seq_ds, batch_size=64)

    criterion = nn.CrossEntropyLoss()
    results = {}

    # ── 3. Baseline MLP ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Training: Baseline MLP (TF-IDF input)")
    print("=" * 60)
    mlp = BaselineMLP(X_train_tfidf.shape[1], 256, num_classes, dropout_rate=0.4)
    optimizer = optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-4)  # L2 reg
    history_mlp = train_model(mlp, train_tfidf_loader, val_tfidf_loader, criterion, optimizer, 15, device, "Baseline MLP")
    plot_loss_curves(history_mlp, "Baseline MLP", DOCS_DIR)
    test_loss, test_acc, test_f1 = evaluate_model(mlp, test_tfidf_loader, criterion, device)
    results["Baseline MLP"] = {"test_acc": test_acc, "test_f1": test_f1, "test_loss": test_loss}
    print_classification_report(mlp, test_tfidf_loader, class_names, device, "Baseline MLP")

    # ── 4. Autoencoder + MLP ───────────────────────────────────────
    print("\n" + "=" * 60)
    print("Training: Autoencoder (dimensionality reduction)")
    print("=" * 60)
    latent_dim = 128
    ae = TextAutoencoder(X_train_tfidf.shape[1], hidden_dim=512, latent_dim=latent_dim).to(device)
    ae_optimizer = optim.Adam(ae.parameters(), lr=1e-3)
    ae_criterion = nn.MSELoss()

    # Train autoencoder (reconstruction)
    ae.train()
    for epoch in range(10):
        total_loss = 0
        for inputs, _ in train_tfidf_loader:
            inputs = inputs.to(device)
            ae_optimizer.zero_grad()
            reconstructed = ae(inputs)
            loss = ae_criterion(reconstructed, inputs)
            loss.backward()
            ae_optimizer.step()
            total_loss += loss.item()
        print(f"  [Autoencoder] Epoch {epoch+1}/10 — Recon Loss: {total_loss / len(train_tfidf_loader):.4f}")

    # Train classifier on latent features
    print("\nTraining: Autoencoder + MLP Classifier")
    ae_classifier = AutoencoderClassifier(ae, latent_dim, num_classes)
    ae_clf_optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, ae_classifier.parameters()),
        lr=1e-3, weight_decay=1e-4,
    )
    history_ae = train_model(ae_classifier, train_tfidf_loader, val_tfidf_loader, criterion, ae_clf_optimizer, 15, device, "Autoencoder+MLP")
    plot_loss_curves(history_ae, "Autoencoder+MLP", DOCS_DIR)
    test_loss, test_acc, test_f1 = evaluate_model(ae_classifier, test_tfidf_loader, criterion, device)
    results["Autoencoder+MLP"] = {"test_acc": test_acc, "test_f1": test_f1, "test_loss": test_loss}
    print_classification_report(ae_classifier, test_tfidf_loader, class_names, device, "Autoencoder+MLP")

    # ── 5. Sequence Models ─────────────────────────────────────────
    seq_configs = [
        ("Vanilla RNN", "RNN", 20),
        ("LSTM", "LSTM", 20),
        ("BiLSTM", "BiLSTM", 20),
    ]

    for name, mtype, epochs in seq_configs:
        print("\n" + "=" * 60)
        print(f"Training: {name}")
        print("=" * 60)

        model = SequenceModel(
            vocab_size=preprocessor.vocab_size,
            embed_dim=128,
            hidden_dim=128,
            num_classes=num_classes,
            model_type=mtype,
            num_layers=2,
            dropout_rate=0.3,
        )
        optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        history = train_model(model, train_seq_loader, val_seq_loader, criterion, optimizer, epochs, device, name)
        plot_loss_curves(history, name, DOCS_DIR)

        test_loss, test_acc, test_f1 = evaluate_model(model, test_seq_loader, criterion, device)
        results[name] = {"test_acc": test_acc, "test_f1": test_f1, "test_loss": test_loss}
        print_classification_report(model, test_seq_loader, class_names, device, name)

        # Confusion matrix for BiLSTM (best model)
        if mtype == "BiLSTM":
            plot_confusion_matrix(model, test_seq_loader, class_names, device, name, DOCS_DIR)

    # ── 6. Comparison & Documentation ──────────────────────────────
    print("\n" + "=" * 60)
    print("MODEL COMPARISON — Test Set Results")
    print("=" * 60)
    print(f"{'Model':<20} {'Accuracy':>10} {'F1-Score':>10} {'Loss':>10}")
    print("-" * 52)
    for name, r in results.items():
        print(f"{name:<20} {r['test_acc']:>10.4f} {r['test_f1']:>10.4f} {r['test_loss']:>10.4f}")

    # Save results to docs/
    results_md = "# Training Results — Model Comparison\n\n"
    results_md += "| Model | Test Accuracy | Test F1-Score | Test Loss |\n"
    results_md += "|-------|:------------:|:------------:|:---------:|\n"
    for name, r in results.items():
        results_md += f"| {name} | {r['test_acc']:.4f} | {r['test_f1']:.4f} | {r['test_loss']:.4f} |\n"
    results_md += "\n## Loss Curves\n\n"
    results_md += "All loss curve plots are saved as PNG files in this `docs/` directory.\n\n"
    results_md += "## Key Observations\n\n"
    results_md += "- The **BiLSTM** model is expected to outperform other architectures due to bidirectional context.\n"
    results_md += "- The **Baseline MLP** with TF-IDF provides a strong non-sequential baseline.\n"
    results_md += "- The **Autoencoder** demonstrates dimensionality reduction but may lose discriminative features.\n"
    results_md += "- **Vanilla RNN** struggles with longer sequences due to vanishing gradients.\n"

    with open(os.path.join(DOCS_DIR, "training_results.md"), "w", encoding="utf-8") as f:
        f.write(results_md)
    print(f"\n[Docs] Saved training_results.md to {DOCS_DIR}/")

    # Save raw results as JSON
    with open(os.path.join(DOCS_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n[DONE] Pipeline complete! All plots and results saved to docs/")


if __name__ == "__main__":
    main()
