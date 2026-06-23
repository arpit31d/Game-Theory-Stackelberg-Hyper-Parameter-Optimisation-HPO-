"""
Baseline hyperparameter search methods:
- Grid Search (exhaustive)
- Random Search
- Bayesian Optimisation (via Optuna)
"""

import time
import random
import itertools
import numpy as np
import optuna
from core.model import create_model
from core.trainer import train_model, full_evaluation
from core.datasets import load_dataset


# Silence Optuna logs
optuna.logging.set_verbosity(optuna.logging.WARNING)


# Default hyperparameter search space with minimum 8 variations each
DEFAULT_LEARNING_RATES = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
DEFAULT_BATCH_SIZES = [8, 16, 32, 64, 128, 256, 512, 1024]
DEFAULT_DROPOUTS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7]


def grid_search(dataset_name, learning_rates=None, batch_sizes=None,
                dropouts=None, epochs=50, callback=None):
    """
    Exhaustive grid search over all (lr, batch_size, dropout) combinations.

    Returns:
        dict with best hyperparams, all trial results, and test evaluation.
    """
    lrs = learning_rates or DEFAULT_LEARNING_RATES
    bss = batch_sizes or DEFAULT_BATCH_SIZES
    dos = dropouts or DEFAULT_DROPOUTS
    epochs_val = int(epochs) if epochs is not None else 50

    combos = list(itertools.product(lrs, bss, dos))
    total = len(combos)

    trials = []
    best_val_acc = -1
    best_trial = None
    best_model = None
    best_data = None
    best_history = None

    start_time = time.time()

    for idx, (lr, bs, do) in enumerate(combos):
        if callback:
            callback(idx, total, f"Grid Search: lr={lr}, bs={bs}, do={do:.2f}")

        data = load_dataset(dataset_name, batch_size=bs)
        model = create_model(data["num_features"], data["num_classes"], dropout=do)
        history = train_model(model, data["train_loader"], data["val_loader"],
                              lr=lr, epochs=epochs_val)

        trial = {
            "lr": lr,
            "batch_size": bs,
            "dropout": do,
            "epochs": epochs_val,
            "best_val_loss": history["best_val_loss"],
            "best_val_accuracy": history["best_val_accuracy"],
            "total_time": history["total_time"],
        }
        trials.append(trial)

        if history["best_val_accuracy"] > best_val_acc:
            best_val_acc = history["best_val_accuracy"]
            best_trial = trial
            best_model = model
            best_data = data
            best_history = history

    # Evaluate best model on test set
    test_results = full_evaluation(best_model, best_data["test_loader"],
                                   best_data["class_names"])

    total_time = time.time() - start_time

    if callback:
        callback(total, total, "Grid Search complete!")

    return {
        "method": "Grid Search",
        "dataset": dataset_name,
        "best_lr": best_trial["lr"],
        "best_batch_size": best_trial["batch_size"],
        "best_dropout": best_trial["dropout"],
        "best_epochs": epochs_val,
        "best_val_loss": best_trial["best_val_loss"],
        "best_val_accuracy": best_trial["best_val_accuracy"],
        "test_results": test_results,
        "total_trials": total,
        "total_time": total_time,
        "trials": trials,
        "best_model": best_model,
        "spe_history": {
            "train_loss": best_history["train_loss"],
            "val_loss": best_history["val_loss"],
            "val_accuracy": best_history["val_accuracy"],
        },
    }


def random_search(dataset_name, learning_rates=None, batch_sizes=None,
                  dropouts=None, epochs=50, n_trials=5, callback=None):
    """
    Random search: sample n_trials random (lr, batch_size, dropout) combinations.

    Returns:
        dict with best hyperparams, all trial results, and test evaluation.
    """
    lrs = learning_rates or DEFAULT_LEARNING_RATES
    bss = batch_sizes or DEFAULT_BATCH_SIZES
    dos = dropouts or DEFAULT_DROPOUTS
    epochs_val = int(epochs) if epochs is not None else 50

    trials = []
    best_val_acc = -1
    best_trial = None
    best_model = None
    best_data = None
    best_history = None

    start_time = time.time()

    for idx in range(n_trials):
        lr = random.choice(lrs)
        bs = random.choice(bss)
        do = random.choice(dos)

        if callback:
            callback(idx, n_trials, f"Random Search [{idx+1}/{n_trials}]: lr={lr}, bs={bs}, do={do:.2f}")

        data = load_dataset(dataset_name, batch_size=bs)
        model = create_model(data["num_features"], data["num_classes"], dropout=do)
        history = train_model(model, data["train_loader"], data["val_loader"],
                              lr=lr, epochs=epochs_val)

        trial = {
            "lr": lr,
            "batch_size": bs,
            "dropout": do,
            "epochs": epochs_val,
            "best_val_loss": history["best_val_loss"],
            "best_val_accuracy": history["best_val_accuracy"],
            "total_time": history["total_time"],
        }
        trials.append(trial)

        if history["best_val_accuracy"] > best_val_acc:
            best_val_acc = history["best_val_accuracy"]
            best_trial = trial
            best_model = model
            best_data = data
            best_history = history

    # Evaluate best model on test set
    test_results = full_evaluation(best_model, best_data["test_loader"],
                                   best_data["class_names"])

    total_time = time.time() - start_time

    if callback:
        callback(n_trials, n_trials, "Random Search complete!")

    return {
        "method": "Random Search",
        "dataset": dataset_name,
        "best_lr": best_trial["lr"],
        "best_batch_size": best_trial["batch_size"],
        "best_dropout": best_trial["dropout"],
        "best_epochs": epochs_val,
        "best_val_loss": best_trial["best_val_loss"],
        "best_val_accuracy": best_trial["best_val_accuracy"],
        "test_results": test_results,
        "total_trials": n_trials,
        "total_time": total_time,
        "trials": trials,
        "best_model": best_model,
        "spe_history": {
            "train_loss": best_history["train_loss"],
            "val_loss": best_history["val_loss"],
            "val_accuracy": best_history["val_accuracy"],
        },
    }


def bayesian_search(dataset_name, learning_rates=None, batch_sizes=None,
                    dropouts=None, epochs=50, n_trials=9, callback=None):
    """
    Bayesian optimisation using Optuna's TPE sampler over (lr, batch_size, dropout).

    Returns:
        dict with best hyperparams, all trial results, and test evaluation.
    """
    lrs = learning_rates or DEFAULT_LEARNING_RATES
    bss = batch_sizes or DEFAULT_BATCH_SIZES
    dos = dropouts or DEFAULT_DROPOUTS
    epochs_val = int(epochs) if epochs is not None else 50

    trials_log = []
    models_cache = {}
    data_cache = {}
    history_cache = {}

    start_time = time.time()

    def objective(trial):
        lr = trial.suggest_categorical("lr", lrs)
        bs = trial.suggest_categorical("batch_size", bss)
        do = trial.suggest_categorical("dropout", dos)

        trial_num = len(trials_log)
        if callback:
            callback(trial_num, n_trials,
                     f"Bayesian Search [{trial_num+1}/{n_trials}]: lr={lr}, bs={bs}, do={do:.2f}")

        data = load_dataset(dataset_name, batch_size=bs)
        model = create_model(data["num_features"], data["num_classes"], dropout=do)
        history = train_model(model, data["train_loader"], data["val_loader"],
                              lr=lr, epochs=epochs_val)

        trial_info = {
            "lr": lr,
            "batch_size": bs,
            "dropout": do,
            "epochs": epochs_val,
            "best_val_loss": history["best_val_loss"],
            "best_val_accuracy": history["best_val_accuracy"],
            "total_time": history["total_time"],
        }
        trials_log.append(trial_info)
        models_cache[trial_num] = model
        data_cache[trial_num] = data
        history_cache[trial_num] = history

        # Optuna minimises, so return val loss
        return history["best_val_loss"]

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=n_trials)

    # Find the best trial
    best_idx = None
    best_val_acc = -1
    for i, t in enumerate(trials_log):
        if t["best_val_accuracy"] > best_val_acc:
            best_val_acc = t["best_val_accuracy"]
            best_idx = i

    best_trial = trials_log[best_idx]
    best_model = models_cache[best_idx]
    best_data = data_cache[best_idx]
    best_history = history_cache[best_idx]

    # Evaluate on test set
    test_results = full_evaluation(best_model, best_data["test_loader"],
                                   best_data["class_names"])

    total_time = time.time() - start_time

    if callback:
        callback(n_trials, n_trials, "Bayesian Search complete!")

    return {
        "method": "Bayesian (Optuna)",
        "dataset": dataset_name,
        "best_lr": best_trial["lr"],
        "best_batch_size": best_trial["batch_size"],
        "best_dropout": best_trial["dropout"],
        "best_epochs": epochs_val,
        "best_val_loss": best_trial["best_val_loss"],
        "best_val_accuracy": best_trial["best_val_accuracy"],
        "test_results": test_results,
        "total_trials": n_trials,
        "total_time": total_time,
        "trials": trials_log,
        "best_model": best_model,
        "spe_history": {
            "train_loss": best_history["train_loss"],
            "val_loss": best_history["val_loss"],
            "val_accuracy": best_history["val_accuracy"],
        },
    }

