import torch
import numpy as np
from sklearn.metrics import precision_score, recall_score


def precision_at_k(y_true, y_score, k):
    """
    Calculate precision@k for binary classification task

    Args:
        y_true: Ground truth labels (binary)
        y_score: Predicted scores (probability-like values)
        k: Number of top predictions to consider

    Returns:
        Precision@k value
    """
    # Ensure inputs are numpy arrays
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    # Get indices of top-k predictions
    top_k_indices = np.argsort(y_score)[-k:]

    # Calculate precision for these top-k predictions
    if k == 0:
        return 0.0

    return np.sum(y_true[top_k_indices]) / k


def recall_at_k(y_true, y_score, k):
    """
    Calculate recall@k for binary classification task

    Args:
        y_true: Ground truth labels (binary)
        y_score: Predicted scores (probability-like values)
        k: Number of top predictions to consider

    Returns:
        Recall@k value
    """
    # Ensure inputs are numpy arrays
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    # Get indices of top-k predictions
    top_k_indices = np.argsort(y_score)[-k:]

    # Calculate recall for these top-k predictions
    total_positives = np.sum(y_true)
    if total_positives == 0:
        return 0.0

    return np.sum(y_true[top_k_indices]) / total_positives


def calculate_metrics_at_k(y_true, y_score, k_values=[1, 5, 10, 20, 50, 100]):
    """
    Calculate precision@k and recall@k for multiple k values

    Args:
        y_true: Ground truth labels (binary)
        y_score: Predicted scores (probability-like values)
        k_values: List of k values to evaluate

    Returns:
        Dictionary with precision and recall values for each k
    """
    results = {}

    for k in k_values:
        if k > len(y_true):
            continue

        prec_k = precision_at_k(y_true, y_score, k)
        rec_k = recall_at_k(y_true, y_score, k)

        results[f'precision@{k}'] = prec_k
        results[f'recall@{k}'] = rec_k

    return results