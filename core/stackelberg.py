"""
Stackelberg Game for Hyperparameter Optimisation.

Leader: the meta-learner, proposing (learning_rate, batch_size).
Follower: the MLP network, responding with validation loss after training.

Uses backward induction to find the Subgame Perfect Equilibrium (SPE).
"""

import time
import itertools
import numpy as np
from core.model import create_model
from core.trainer import train_model, full_evaluation
from core.datasets import load_dataset


# Default hyperparameter search space with minimum 8 variations each
DEFAULT_LEARNING_RATES = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
DEFAULT_BATCH_SIZES = [8, 16, 32, 64, 128, 256, 512, 1024]
DEFAULT_DROPOUTS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7]


class StackelbergGame:
    """
    Stackelberg game for hyperparameter optimisation.

    The leader proposes hyperparameters, the follower (the network)
    responds by training and returning the validation loss.
    Backward induction finds the subgame-perfect equilibrium.
    """

    def __init__(
        self,
        dataset_name,
        learning_rates=None,
        batch_sizes=None,
        dropouts=None,
        epochs=50,
        callback=None,
    ):
        self.dataset_name = dataset_name
        self.learning_rates = learning_rates or DEFAULT_LEARNING_RATES
        self.batch_sizes = batch_sizes or DEFAULT_BATCH_SIZES
        self.dropouts = dropouts or DEFAULT_DROPOUTS
        self.epochs = int(epochs) if epochs is not None else 50
        self.callback = callback  # function(step, total, message, details)

        # Game state
        self.game_tree = {}       # (lr, bs, do) -> payoff info
        self.spe = None           # Subgame Perfect Equilibrium
        self.best_model = None
        self.results = None

    def _notify(self, step, total, message, details=None):
        """Send progress update via callback."""
        if self.callback:
            self.callback(step, total, message, details)

    def build_game_tree(self):
        """
        Build the game tree by evaluating all leader moves.

        For each (lr, batch_size, dropout) combination:
          1. Create a fresh model
          2. Load dataset with that batch_size
          3. Train the model (follower responds)
          4. Record the payoff (validation loss and accuracy)
        """
        combos = list(itertools.product(self.learning_rates, self.batch_sizes, self.dropouts))
        total = len(combos)
        self.game_tree = {}

        self._notify(0, total, "Building game tree...")

        for idx, (lr, bs, do) in enumerate(combos):
            self._notify(
                idx, total,
                f"Evaluating: lr={lr}, bs={bs}, do={do:.2f}",
                {"lr": lr, "batch_size": bs, "dropout": do}
            )

            # Load dataset with this batch size
            data = load_dataset(self.dataset_name, batch_size=bs)

            # Create a fresh model (follower) with specific dropout
            model = create_model(data["num_features"], data["num_classes"], dropout=do)

            # Follower responds: train and get validation loss
            history = train_model(
                model,
                data["train_loader"],
                data["val_loader"],
                lr=lr,
                epochs=self.epochs,
            )

            # Record payoff
            self.game_tree[(lr, bs, do)] = {
                "lr": lr,
                "batch_size": bs,
                "dropout": do,
                "best_val_loss": history["best_val_loss"],
                "best_val_accuracy": history["best_val_accuracy"],
                "best_epoch": history["best_epoch"],
                "total_time": history["total_time"],
                "history": history,
                "model": model,
                "data": data,
            }

        self._notify(total, total, "Game tree complete.")
        return self.game_tree

    def backward_induction(self):
        """
        Apply backward induction to find the Subgame Perfect Equilibrium.

        1. For each leader action, the follower's best response is already
           determined (lowest val loss achieved during training).
        2. The leader selects the action yielding the best follower response
           (i.e., highest val accuracy / lowest val loss).

        Returns the SPE: the optimal (lr, batch_size, dropout) dict.
        """
        if not self.game_tree:
            raise RuntimeError("Game tree not built. Call build_game_tree() first.")

        self._notify(0, 1, "Applying backward induction...")

        # Leader chooses the action that minimises the follower's best loss
        best_key = None
        best_val_loss = float("inf")

        for key, payoff in self.game_tree.items():
            if payoff["best_val_loss"] < best_val_loss:
                best_val_loss = payoff["best_val_loss"]
                best_key = key

        self.spe = self.game_tree[best_key]
        self.best_model = self.spe["model"]

        self._notify(1, 1, f"SPE found: lr={best_key[0]}, bs={best_key[1]}, do={best_key[2]:.2f}")
        return self.spe

    def run(self):
        """
        Execute the full Stackelberg game:
        1. Build game tree
        2. Backward induction to find SPE
        3. Evaluate best model on test set
        """
        start_time = time.time()

        # Phase 1: Build game tree
        self.build_game_tree()

        # Phase 2: Backward induction
        spe = self.backward_induction()

        # Phase 3: Evaluate on test set
        self._notify(0, 1, "Evaluating SPE model on test set...")
        test_results = full_evaluation(
            spe["model"],
            spe["data"]["test_loader"],
            spe["data"]["class_names"],
        )

        total_time = time.time() - start_time

        # Compile results
        self.results = {
            "method": "Stackelberg",
            "dataset": self.dataset_name,
            "best_lr": spe["lr"],
            "best_batch_size": spe["batch_size"],
            "best_dropout": spe["dropout"],
            "best_epochs": self.epochs,
            "best_val_loss": spe["best_val_loss"],
            "best_val_accuracy": spe["best_val_accuracy"],
            "test_results": test_results,
            "total_trials": len(self.game_tree),
            "total_time": total_time,
            "game_tree_summary": self._game_tree_summary(),
            "spe_history": {
                "train_loss": spe["history"]["train_loss"],
                "val_loss": spe["history"]["val_loss"],
                "val_accuracy": spe["history"]["val_accuracy"],
            },
        }

        self._notify(1, 1, "Stackelberg game complete!")
        return self.results

    def _game_tree_summary(self):
        """Create a serialisable summary of the game tree."""
        summary = []
        for (lr, bs, do), payoff in self.game_tree.items():
            summary.append({
                "lr": lr,
                "batch_size": bs,
                "dropout": do,
                "best_val_loss": payoff["best_val_loss"],
                "best_val_accuracy": payoff["best_val_accuracy"],
                "total_time": payoff["total_time"],
            })
        return summary

    def get_payoff_matrix(self):
        """
        Return payoff matrix as 2D numpy array for visualisation.
        Rows = learning rates, Cols = batch sizes.
        Values = best validation accuracy profiled (maximized) over dropouts.
        """
        n_lr = len(self.learning_rates)
        n_bs = len(self.batch_sizes)
        matrix = np.zeros((n_lr, n_bs))

        for i, lr in enumerate(self.learning_rates):
            for j, bs in enumerate(self.batch_sizes):
                best_acc = -1
                for key, payoff in self.game_tree.items():
                    if key[0] == lr and key[1] == bs:
                        if payoff["best_val_accuracy"] > best_acc:
                            best_acc = payoff["best_val_accuracy"]
                matrix[i, j] = best_acc if best_acc != -1 else 0.0

        return matrix
