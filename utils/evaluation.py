"""
Evaluation Utilities

Functions for computing metrics, logging results, and visualizing model performance.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from pathlib import Path


def compute_metrics(y_true, y_pred):
    """
    Compute classification metrics.
    
    Args:
        y_true (array-like): True labels
        y_pred (array-like): Predicted labels
    
    Returns:
        dict: Dictionary containing accuracy, precision, recall, and f1_score
    """
    # Convert to numpy arrays if needed
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Compute metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1)
    }
    
    return metrics


def log_metrics(model_name, metrics, file_path='results/metrics.json'):
    """
    Append metrics to JSON log file.
    
    Args:
        model_name (str): Name of the model
        metrics (dict): Dictionary of metrics to log
        file_path (str): Path to JSON log file (default: 'results/metrics.json')
    
    Returns:
        str: Path to the log file
    """
    # Create results directory if it doesn't exist
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # Load existing metrics if file exists
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            try:
                all_metrics = json.load(f)
            except json.JSONDecodeError:
                all_metrics = []
    else:
        all_metrics = []
    
    # Create entry for this model
    entry = {
        'model_name': model_name,
        **metrics,
        'timestamp': str(Path(file_path).stat().st_mtime) if os.path.exists(file_path) else None
    }
    
    # Add entry
    all_metrics.append(entry)
    
    # Save to file
    with open(file_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    
    print(f"Metrics logged to {file_path}")
    return file_path


def plot_confusion_matrix(y_true, y_pred, model_name='Model', save_path=None, show_plot=True):
    """
    Plot confusion matrix.
    
    Args:
        y_true (array-like): True labels
        y_pred (array-like): Predicted labels
        model_name (str): Name of the model (default: 'Model')
        save_path (str, optional): Path to save the plot. If None, doesn't save.
        show_plot (bool): Whether to display the plot (default: True)
    
    Returns:
        np.ndarray: Confusion matrix array
    """
    # Convert to numpy arrays if needed
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Get class labels
    classes = np.unique(np.concatenate([y_true, y_pred]))
    n_classes = len(classes)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot confusion matrix
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    # Set labels
    ax.set(xticks=np.arange(n_classes),
           yticks=np.arange(n_classes),
           xticklabels=classes,
           yticklabels=classes,
           title=f'Confusion Matrix - {model_name}',
           ylabel='True Label',
           xlabel='Predicted Label')
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    # Show plot
    if show_plot:
        plt.show()
    else:
        plt.close()
    
    return cm


def get_best_model(metrics_file='results/metrics.json', metric='accuracy'):
    """
    Get the best model based on a specified metric.
    
    Args:
        metrics_file (str): Path to metrics JSON file (default: 'results/metrics.json')
        metric (str): Metric to use for comparison (default: 'accuracy')
    
    Returns:
        dict: Dictionary with best model information, or None if no metrics found
    """
    if not os.path.exists(metrics_file):
        print(f"Metrics file not found: {metrics_file}")
        return None
    
    # Load metrics
    with open(metrics_file, 'r') as f:
        try:
            all_metrics = json.load(f)
        except json.JSONDecodeError:
            print(f"Error reading metrics file: {metrics_file}")
            return None
    
    if not all_metrics:
        print("No metrics found in file")
        return None
    
    # Find best model
    best_model = max(all_metrics, key=lambda x: x.get(metric, 0))
    
    result = {
        'model_name': best_model.get('model_name', 'Unknown'),
        'best_metric': metric,
        'best_value': best_model.get(metric, 0),
        'all_metrics': best_model
    }
    
    return result


def compare_models(metrics_file='results/metrics.json', metric='accuracy'):
    """
    Compare all models and return sorted by metric.
    
    Args:
        metrics_file (str): Path to metrics JSON file (default: 'results/metrics.json')
        metric (str): Metric to use for comparison (default: 'accuracy')
    
    Returns:
        list: List of models sorted by metric (best first)
    """
    if not os.path.exists(metrics_file):
        print(f"Metrics file not found: {metrics_file}")
        return []
    
    # Load metrics
    with open(metrics_file, 'r') as f:
        try:
            all_metrics = json.load(f)
        except json.JSONDecodeError:
            print(f"Error reading metrics file: {metrics_file}")
            return []
    
    if not all_metrics:
        return []
    
    # Sort by metric (descending)
    sorted_models = sorted(all_metrics, key=lambda x: x.get(metric, 0), reverse=True)
    
    return sorted_models

