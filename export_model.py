"""
export_model.py — Train and export the best BiLSTM model for production use.
Includes auto-retrain logic: if val accuracy < target, retrains with adjusted hyperparameters.
Saves: best_bilstm.pth, preprocessor.pkl, class_names.pkl
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pickle
import os

from data_loader import load_emotion_data
from preprocessing import TextPreprocessor
from models.sequence_models import SequenceModel
from train import train_model
from evaluate import evaluate_model


def export_bilstm(target_accuracy=0.50, max_retries=3):
    """
    Train BiLSTM with auto-retrain logic for high confidence.
    If accuracy is below target, automatically adjusts hyperparameters and retrains.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Export] Using device: {device}")

    # Load data
    df_train, df_val, df_test, class_names = load_emotion_data(max_samples=16000)
    num_classes = len(class_names)

    # Preprocess
    preprocessor = TextPreprocessor(max_features_tfidf=5000, max_vocab_seq=10000, max_seq_length=64)
    preprocessor.build_vocab(df_train["text"].tolist())

    X_train = preprocessor.texts_to_sequences(df_train["text"].tolist())
    X_val = preprocessor.texts_to_sequences(df_val["text"].tolist())

    y_train = df_train["label"].values
    y_val = df_val["label"].values

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(y_val, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)

    criterion = nn.CrossEntropyLoss()

    # Hyperparameter configs for retries (progressively refined)
    configs = [
        {"lr": 1e-3, "epochs": 20, "hidden_dim": 128, "embed_dim": 128, "dropout": 0.3},
        {"lr": 5e-4, "epochs": 25, "hidden_dim": 192, "embed_dim": 192, "dropout": 0.25},
        {"lr": 3e-4, "epochs": 30, "hidden_dim": 256, "embed_dim": 256, "dropout": 0.2},
    ]

    best_acc = 0.0
    best_model_state = None

    for attempt in range(min(max_retries, len(configs))):
        cfg = configs[attempt]
        print(f"\n[Export] Attempt {attempt + 1}/{max_retries} — Config: {cfg}")

        model = SequenceModel(
            vocab_size=preprocessor.vocab_size,
            embed_dim=cfg["embed_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_classes=num_classes,
            model_type="BiLSTM",
            num_layers=2,
            dropout_rate=cfg["dropout"],
        )

        optimizer = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)

        history = train_model(
            model, train_loader, val_loader, criterion, optimizer,
            cfg["epochs"], device, f"BiLSTM (attempt {attempt+1})",
        )

        val_loss, val_acc, val_f1 = evaluate_model(model, val_loader, criterion, device)
        print(f"[Export] Attempt {attempt + 1} — Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_config = cfg

        if val_acc >= target_accuracy:
            print(f"[Export] [OK] Target accuracy {target_accuracy:.2f} achieved!")
            break
        else:
            print(f"[Export] [X] Below target ({val_acc:.4f} < {target_accuracy:.2f}), retrying...")

    # Save best model
    if best_model_state is not None:
        # Rebuild model with best config to save
        final_model = SequenceModel(
            vocab_size=preprocessor.vocab_size,
            embed_dim=best_config["embed_dim"],
            hidden_dim=best_config["hidden_dim"],
            num_classes=num_classes,
            model_type="BiLSTM",
            num_layers=2,
            dropout_rate=best_config["dropout"],
        )
        final_model.load_state_dict(best_model_state)

        # Save artifacts
        torch.save(final_model.state_dict(), "best_bilstm.pth")
        print("[Export] Saved best_bilstm.pth")

        with open("preprocessor.pkl", "wb") as f:
            pickle.dump(preprocessor, f)
        print("[Export] Saved preprocessor.pkl")

        with open("class_names.pkl", "wb") as f:
            pickle.dump(class_names, f)
        print("[Export] Saved class_names.pkl")

        # Save config for loading in app.py
        model_config = {
            "vocab_size": preprocessor.vocab_size,
            "embed_dim": best_config["embed_dim"],
            "hidden_dim": best_config["hidden_dim"],
            "num_classes": num_classes,
            "num_layers": 2,
            "dropout": best_config["dropout"],
        }
        with open("model_config.pkl", "wb") as f:
            pickle.dump(model_config, f)
        print("[Export] Saved model_config.pkl")

        print(f"\n[Export] [OK] Best model exported with Val Acc: {best_acc:.4f}")
    else:
        print("[Export] [X] No model was trained successfully.")


if __name__ == "__main__":
    export_bilstm(target_accuracy=0.50, max_retries=3)
