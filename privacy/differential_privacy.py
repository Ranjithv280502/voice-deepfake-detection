"""
Differential Privacy Module

Implements differentially private training using Opacus PrivacyEngine.
CPU-only implementation.
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from opacus import PrivacyEngine
from utils.cpu_config import device
import numpy as np
from sklearn.metrics import accuracy_score


def train_with_privacy(model, train_loader, epochs=10, noise_multiplier=0.8, max_grad_norm=1.0, 
                      val_loader=None, test_loader=None):
    print("Differential Privacy Training")
    print(f"Device: {device}")
    print(f"Noise multiplier: {noise_multiplier}")
    print(f"Max gradient norm: {max_grad_norm}")
    print(f"Epochs: {epochs}")
    print()
    
    # Move model to device and set to training mode
    model = model.to(device)
    model.train()  # Ensure model is in training mode for Opacus
    
    # Setup optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    # Get baseline accuracy before DP training (if test loader provided)
    baseline_accuracy = None
    if test_loader is not None:
        print("Computing baseline accuracy (non-DP model)...")
        baseline_accuracy = evaluate_accuracy(model, test_loader)
        print(f"Baseline accuracy: {baseline_accuracy:.4f}")
        print()
    
    # Initialize PrivacyEngine
    print("Initializing PrivacyEngine...")
    privacy_engine = PrivacyEngine()
    
    # Attach PrivacyEngine to model and optimizer
    model, optimizer, train_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
    )
    
    print("PrivacyEngine attached successfully")
    # Training loop
    print("Starting differentially private training...")
    model.train()
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        num_batches = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
        
        # Get current epsilon
        epsilon = privacy_engine.get_epsilon(delta=1e-5)
        
        # Evaluate on validation set if provided
        val_acc = None
        if val_loader is not None:
            model.eval()
            val_acc = evaluate_accuracy(model, val_loader)
            model.train()
        
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, ε: {epsilon:.4f}", end="")
        if val_acc is not None:
            print(f", Val Acc: {val_acc:.4f}")
        else:
            print()
    
    print()
    
    # Final evaluation
    final_accuracy = None
    if test_loader is not None:
        print("Evaluating final model...")
        model.eval()
        final_accuracy = evaluate_accuracy(model, test_loader)
        print(f"Final accuracy: {final_accuracy:.4f}")
    
    # Get final epsilon
    final_epsilon = privacy_engine.get_epsilon(delta=1e-5)
    print(f"Final epsilon (ε): {final_epsilon:.4f}")
    
    # Calculate accuracy drop
    accuracy_drop = None
    if baseline_accuracy is not None and final_accuracy is not None:
        accuracy_drop = baseline_accuracy - final_accuracy
        print(f"Accuracy drop: {accuracy_drop:.4f} ({accuracy_drop/baseline_accuracy*100:.2f}%)")
    
    # Prepare results
    results = {
        'final_epsilon': float(final_epsilon),
        'delta': 1e-5,
        'noise_multiplier': noise_multiplier,
        'max_grad_norm': max_grad_norm,
        'epochs': epochs,
        'final_accuracy': float(final_accuracy) if final_accuracy is not None else None,
        'baseline_accuracy': float(baseline_accuracy) if baseline_accuracy is not None else None,
        'accuracy_drop': float(accuracy_drop) if accuracy_drop is not None else None,
        'accuracy_drop_percent': float(accuracy_drop/baseline_accuracy*100) if accuracy_drop is not None and baseline_accuracy is not None else None
    }
    
    # Save to JSON
    save_privacy_metrics(results)
    
    print()
    print("="*60)
    print("Differential Privacy Training Complete")
    print("="*60)
    
    return results


def evaluate_accuracy(model, data_loader):
    """
    Evaluate model accuracy on a data loader.
    
    Args:
        model: PyTorch model
        data_loader: Data loader
    
    Returns:
        float: Accuracy score
    """
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_x)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(batch_y.cpu().numpy())
    
    accuracy = accuracy_score(all_targets, all_preds)
    return accuracy


def save_privacy_metrics(metrics, file_path='results/privacy_metrics.json'):
    """
    Save privacy metrics to JSON file.
    
    Args:
        metrics (dict): Dictionary of privacy metrics
        file_path (str): Path to save metrics (default: 'results/privacy_metrics.json')
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # Load existing metrics if file exists
    if os.path.exists(file_path):
        try:
            with open(file_path, 'r') as f:
                all_metrics = json.load(f)
        except json.JSONDecodeError:
            all_metrics = []
    else:
        all_metrics = []
    
    # Append new metrics
    all_metrics.append(metrics)
    
    # Save to file
    with open(file_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    
    print(f"Privacy metrics saved to {file_path}")


def load_privacy_metrics(file_path='results/privacy_metrics.json'):
    """
    Load privacy metrics from JSON file.
    
    Args:
        file_path (str): Path to metrics file (default: 'results/privacy_metrics.json')
    
    Returns:
        list: List of privacy metrics
    """
    if not os.path.exists(file_path):
        return []
    
    try:
        with open(file_path, 'r') as f:
            metrics = json.load(f)
        return metrics
    except json.JSONDecodeError:
        print(f"Error reading metrics file: {file_path}")
        return []

