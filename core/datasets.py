"""
Dataset loaders for UCI datasets: Iris, Wine, Breast Cancer.
Handles loading, splitting, scaling, and conversion to PyTorch DataLoaders.
"""

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATASET_INFO = {
    "Iris": {
        "loader": load_iris,
        "description": "4 features, 3 classes (Setosa, Versicolour, Virginica)",
        "num_features": 4,
        "num_classes": 3,
    },
    "Wine": {
        "loader": load_wine,
        "description": "13 features, 3 classes (Class 0, 1, 2)",
        "num_features": 13,
        "num_classes": 3,
    },
    "Breast Cancer": {
        "loader": load_breast_cancer,
        "description": "30 features, 2 classes (Malignant, Benign)",
        "num_features": 30,
        "num_classes": 2,
    },
}
print(load_iris().data.shape)


def get_dataset_names():
    """Return list of available dataset names."""
    return list(DATASET_INFO.keys())


def get_dataset_info(name):
    """Return metadata dict for a dataset."""
    return DATASET_INFO[name]


def load_dataset(name, batch_size=32, random_state=42):
    """
    Load a UCI dataset and return train/val/test DataLoaders plus metadata.

    Split: 60% train, 20% val, 20% test (stratified).

    Returns:
        dict with keys:
            'train_loader', 'val_loader', 'test_loader',
            'num_features', 'num_classes', 'class_names',
            'X_test', 'y_test' (numpy arrays for evaluation)
    """
    info = DATASET_INFO[name]
    data = info["loader"]()
    X, y = data.data, data.target
    class_names = list(data.target_names)

    # Split: 60/20/20
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=random_state, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=random_state, stratify=y_temp
    )

    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.LongTensor(y_train)
    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.LongTensor(y_val)
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.LongTensor(y_test)

    train_ds = TensorDataset(X_train_t, y_train_t)
    val_ds = TensorDataset(X_val_t, y_val_t)
    test_ds = TensorDataset(X_test_t, y_test_t)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "num_features": info["num_features"],
        "num_classes": info["num_classes"],
        "class_names": class_names,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
    }
