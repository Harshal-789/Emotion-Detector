"""
train.py — Generic training loop for all models.
Tracks per-epoch train/val loss and accuracy for ERM loss curve plotting.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from evaluate import evaluate_model


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    num_epochs,
    device,
    model_name="Model",
):
    """
    Train a model and return training history.

    Returns:
        history dict with keys: train_loss, val_loss, train_acc, val_acc
    """
    model.to(device)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    best_val_acc = 0.0
    best_state = None

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"[{model_name}] Epoch {epoch+1}/{num_epochs}", leave=False)
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()  # Backpropagation
            optimizer.step()  # Gradient descent

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            pbar.set_postfix(loss=loss.item(), acc=correct / total)

        epoch_train_loss = running_loss / total
        epoch_train_acc = correct / total

        # Validation
        val_loss, val_acc, _ = evaluate_model(model, val_loader, criterion, device)

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"  [{model_name}] Epoch {epoch+1}/{num_epochs} — "
            f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.4f}, "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
        )

        # Track best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    print(f"  [{model_name}] Best Val Acc: {best_val_acc:.4f}")
    return history
