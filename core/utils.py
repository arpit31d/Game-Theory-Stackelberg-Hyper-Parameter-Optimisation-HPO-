"""
Utility functions for saving/loading models and results.
"""

import os
import json
import time
import torch


SAVED_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "saved_models")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def ensure_dirs():
    """Create saved_models and results directories if they don't exist."""
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


def save_model(model, dataset_name, method_name, metadata=None):
    """
    Save a PyTorch model to saved_models/ directory.

    Args:
        model: PyTorch model
        dataset_name: name of the dataset
        method_name: name of the method (e.g., 'Stackelberg', 'Grid Search')
        metadata: optional dict of extra metadata

    Returns:
        Path to saved model file
    """
    ensure_dirs()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    safe_method = method_name.replace(" ", "_").replace("(", "").replace(")", "")
    safe_dataset = dataset_name.replace(" ", "_")
    filename = f"{safe_dataset}_{safe_method}_{timestamp}.pth"
    filepath = os.path.join(SAVED_MODELS_DIR, filename)

    save_data = {
        "model_state_dict": model.state_dict(),
        "dataset": dataset_name,
        "method": method_name,
        "timestamp": timestamp,
    }
    if metadata:
        save_data["metadata"] = metadata

    torch.save(save_data, filepath)
    return filepath


def load_model(filepath, model):
    """
    Load model weights from a .pth file.

    Args:
        filepath: path to the .pth file
        model: PyTorch model (must have matching architecture)

    Returns:
        model with loaded weights, metadata dict
    """
    checkpoint = torch.load(filepath, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint


def save_results(results, filename=None):
    """
    Save results dict to a JSON file in results/ directory.

    Args:
        results: dict to save (must be JSON-serialisable)
        filename: optional custom filename

    Returns:
        Path to saved results file
    """
    ensure_dirs()

    if filename is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        method = results.get("method", "unknown").replace(" ", "_").replace("(", "").replace(")", "")
        dataset = results.get("dataset", "unknown").replace(" ", "_")
        filename = f"{dataset}_{method}_{timestamp}.json"

    filepath = os.path.join(RESULTS_DIR, filename)

    # Filter out non-serialisable items
    serialisable = _make_serialisable(results)

    with open(filepath, "w") as f:
        json.dump(serialisable, f, indent=2)

    return filepath


def load_results(filepath):
    """Load results from a JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)


def list_saved_models():
    """List all saved model files."""
    ensure_dirs()
    files = []
    for f in os.listdir(SAVED_MODELS_DIR):
        if f.endswith(".pth"):
            files.append(os.path.join(SAVED_MODELS_DIR, f))
    return sorted(files)


def list_saved_results():
    """List all saved result files."""
    ensure_dirs()
    files = []
    for f in os.listdir(RESULTS_DIR):
        if f.endswith(".json"):
            files.append(os.path.join(RESULTS_DIR, f))
    return sorted(files)


def _make_serialisable(obj):
    """Recursively convert non-JSON-serialisable objects."""
    if isinstance(obj, dict):
        return {k: _make_serialisable(v) for k, v in obj.items()
                if not k.startswith("_") and k not in ("model", "data", "best_model", "scaler")}
    elif isinstance(obj, list):
        return [_make_serialisable(v) for v in obj]
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    elif hasattr(obj, "tolist"):
        return obj.tolist()
    else:
        return str(obj)
