"""
Training loop, validation, and evaluation functions for PyTorch models.
Returns structured results with metrics.
"""

import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def train_model(model, train_loader, val_loader, lr=0.01, epochs=50, verbose=False, callback=None):
    """
    Train the model and return training history.

    Args:
        model: PyTorch model
        train_loader: training DataLoader
        val_loader: validation DataLoader
        lr: learning rate
        epochs: number of epochs
        verbose: print per-epoch stats
        callback: optional function(epoch, train_loss, val_loss, val_acc) called each epoch

    Returns:
        dict with training history
    """
    device = torch.device("cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "epoch_times": [],
    }

    start_time = time.time()

    for epoch in range(epochs):
        epoch_start = time.time()

        # --- Training ---
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses)

        # --- Validation ---
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        epoch_time = time.time() - epoch_start
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)
        history["epoch_times"].append(epoch_time)

        if verbose and (epoch + 1) % 10 == 0:
            print(
                f"  Epoch {epoch+1}/{epochs} | "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

        if callback:
            callback(epoch, avg_train_loss, val_loss, val_acc)

    history["total_time"] = time.time() - start_time
    history["best_val_loss"] = min(history["val_loss"])
    history["best_val_accuracy"] = max(history["val_accuracy"])
    history["best_epoch"] = int(np.argmax(history["val_accuracy"]))

    return history


def evaluate(model, loader, criterion=None, device=None):
    """Evaluate model on a DataLoader, returning loss and accuracy."""
    if device is None:
        device = torch.device("cpu")
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            total_loss += loss.item()
            n_batches += 1
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())

    avg_loss = total_loss / max(n_batches, 1)
    accuracy = accuracy_score(all_labels, all_preds)
    return avg_loss, accuracy


def full_evaluation(model, test_loader, class_names=None):
    """
    Full evaluation on test set with detailed metrics.

    Returns:
        dict with accuracy, precision, recall, f1, confusion_matrix, classification_report
    """
    device = torch.device("cpu")
    criterion = nn.CrossEntropyLoss()
    model.eval()

    all_preds = []
    all_labels = []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            total_loss += loss.item()
            n_batches += 1
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    avg_zero = "weighted"
    results = {
        "test_loss": total_loss / max(n_batches, 1),
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, average=avg_zero, zero_division=0),
        "recall": recall_score(all_labels, all_preds, average=avg_zero, zero_division=0),
        "f1": f1_score(all_labels, all_preds, average=avg_zero, zero_division=0),
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist(),
        "predictions": all_preds.tolist(),
        "true_labels": all_labels.tolist(),
    }

    if class_names:
        results["classification_report"] = classification_report(
            all_labels, all_preds, target_names=class_names, zero_division=0
        )

    return results
