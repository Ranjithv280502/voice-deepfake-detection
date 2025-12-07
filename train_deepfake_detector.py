"""
Training Script for Deepfake Detection Models

Trains and compares CNN, LSTM, and Transformer models on audio deepfake detection.
"""

import os
import json
import torch
import numpy as np
from pathlib import Path
from tabulate import tabulate
from utils.data_loader import prepare_dataloaders
from utils.cpu_config import device
from models.deepfake_model import build_model, train_model, evaluate_model, save_model


def train_and_evaluate_model(model_type, train_loader, val_loader, test_loader, epochs=10):
    """
    Train and evaluate a single model.
    
    Args:
        model_type (str): Model type ('cnn', 'lstm', or 'transformer')
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        epochs (int): Number of training epochs
    
    Returns:
        dict: Model metrics
    """
    print(f"\n{'='*60}")
    print(f"Training {model_type.upper()} Model")
    print(f"{'='*60}\n")
    
    # Determine feature type and input dimensions
    if model_type == 'cnn':
        feature_type = 'melspec'  # CNN uses mel-spectrogram
        input_dim = 128
    else:
        feature_type = 'mfcc'  # LSTM and Transformer use MFCC
        input_dim = 40
    
    # Build model
    if model_type == 'cnn':
        model = build_model('cnn', input_channels=1)
    elif model_type == 'lstm':
        model = build_model('lstm', input_dim=input_dim, hidden_dim=128, num_layers=2, dropout=0.2)
    elif model_type == 'transformer':
        model = build_model('transformer', input_dim=input_dim, d_model=256, nhead=8, num_layers=6, max_seq_len=500)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Train model
    history = train_model(model, train_loader, val_loader, epochs=epochs, lr=1e-3)
    
    # Evaluate on test set
    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_acc, test_prec, test_rec, test_f1 = evaluate_model(model, test_loader, criterion)
    
    print(f"\nTest Results for {model_type.upper()}:")
    print(f"  Accuracy:  {test_acc:.4f}")
    print(f"  Precision: {test_prec:.4f}")
    print(f"  Recall:     {test_rec:.4f}")
    print(f"  F1 Score:   {test_f1:.4f}")
    
    # Save model
    model_path = save_model(model, model_type)
    
    # Save training history
    history_path = f"results/{model_type}_training_history.json"
    os.makedirs('results', exist_ok=True)
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    # Return metrics
    metrics = {
        'model_type': model_type,
        'accuracy': float(test_acc),
        'precision': float(test_prec),
        'recall': float(test_rec),
        'f1_score': float(test_f1),
        'test_loss': float(test_loss),
        'model_path': model_path,
        'epochs_trained': epochs,
        'final_train_acc': float(history['train_acc'][-1]),
        'final_val_acc': float(history['val_acc'][-1]),
        'training_history_path': history_path
    }
    
    return metrics


def main():
    """Main training pipeline."""
    print("="*60)
    print("Deepfake Detection Model Training")
    print("="*60)
    print(f"Device: {device}")
    print(f"PyTorch threads: {torch.get_num_threads()}")
    print()
    
    # Configuration
    data_dir = "data"
    epochs = 10
    batch_size = 4
    train_ratio = 0.8
    test_ratio = 0.2
    
    # Create results directory
    os.makedirs('results', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Load and prepare dataset
    print("Loading dataset...")
    print(f"Data directory: {data_dir}")
    
    # Prepare dataloaders for MFCC (LSTM/Transformer) and Mel-spectrogram (CNN)
    # Split: 70% train, 10% val (for training), 20% test (final evaluation)
    # This gives us 80/20 train+val vs test split as requested
    print("\nPreparing MFCC features for LSTM and Transformer...")
    train_loader_mfcc, val_loader_mfcc, test_loader_mfcc = prepare_dataloaders(
        data_dir=data_dir,
        feature_type='mfcc',
        max_len=500,
        batch_size=batch_size,
        train_ratio=0.7,  # 70% train
        val_ratio=0.1,    # 10% val (for training monitoring)
        test_ratio=0.2,   # 20% test (final evaluation)
        random_seed=42
    )
    
    print("\nPreparing Mel-spectrogram features for CNN...")
    train_loader_melspec, val_loader_melspec, test_loader_melspec = prepare_dataloaders(
        data_dir=data_dir,
        feature_type='melspec',
        max_len=500,
        batch_size=batch_size,
        train_ratio=0.7,  # 70% train
        val_ratio=0.1,    # 10% val
        test_ratio=0.2,   # 20% test
        random_seed=42  # Same seed for consistency
    )
    
    # Train and evaluate all models
    model_types = ["cnn", "lstm", "transformer"]
    all_metrics = []
    
    for model_type in model_types:
        try:
            if model_type == 'cnn':
                metrics = train_and_evaluate_model(
                    model_type, 
                    train_loader_melspec, 
                    val_loader_melspec, 
                    test_loader_melspec, 
                    epochs=epochs
                )
            else:
                metrics = train_and_evaluate_model(
                    model_type, 
                    train_loader_mfcc, 
                    val_loader_mfcc, 
                    test_loader_mfcc, 
                    epochs=epochs
                )
            all_metrics.append(metrics)
        except Exception as e:
            print(f"\nError training {model_type}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save metrics to JSON
    results_path = "results/model_comparison.json"
    with open(results_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nMetrics saved to {results_path}")
    
    # Display comparison table
    print("\n" + "="*60)
    print("Model Comparison Results")
    print("="*60)
    
    if all_metrics:
        # Prepare table data
        table_data = []
        for m in all_metrics:
            table_data.append([
                m['model_type'].upper(),
                f"{m['accuracy']:.2f}",
                f"{m['precision']:.2f}",
                f"{m['recall']:.2f}",
                f"{m['f1_score']:.2f}"
            ])
        
        headers = ["Model", "Accuracy", "Precision", "Recall", "F1"]
        print(tabulate(table_data, headers=headers, tablefmt="grid"))
        
        # Simplified table as requested
        print("\n" + "-"*40)
        print("Simplified Comparison")
        print("-"*40)
        simple_table = []
        for m in all_metrics:
            simple_table.append([
                m['model_type'].upper(),
                f"{m['accuracy']:.2f}",
                f"{m['f1_score']:.2f}"
            ])
        print(tabulate(simple_table, headers=["Model", "Accuracy", "F1"], tablefmt="simple"))
        
        # Select best model (highest accuracy)
        best_model = max(all_metrics, key=lambda x: x['accuracy'])
        print(f"\n{'='*60}")
        print(f"Best Model: {best_model['model_type'].upper()}")
        print(f"  Accuracy: {best_model['accuracy']:.4f}")
        print(f"  F1 Score:  {best_model['f1_score']:.4f}")
        print(f"{'='*60}")
        
        # Load best model and save as best_model.pt
        print(f"\nLoading best model from {best_model['model_path']}...")
        if best_model['model_type'] == 'cnn':
            best_model_instance = build_model('cnn', input_channels=1)
        elif best_model['model_type'] == 'lstm':
            best_model_instance = build_model('lstm', input_dim=40, hidden_dim=128, num_layers=2, dropout=0.2)
        elif best_model['model_type'] == 'transformer':
            best_model_instance = build_model('transformer', input_dim=40, d_model=256, nhead=8, num_layers=6, max_seq_len=500)
        
        best_model_instance.load_state_dict(torch.load(best_model['model_path'], map_location=device))
        best_model_instance = best_model_instance.to(device)
        
        best_model_path = "models/best_model.pt"
        torch.save(best_model_instance.state_dict(), best_model_path)
        print(f"Best model saved to {best_model_path}")
        
        # Update JSON with best model info
        results_data = {
            'models': all_metrics,
            'best_model': {
                'model_type': best_model['model_type'],
                'accuracy': best_model['accuracy'],
                'f1_score': best_model['f1_score'],
                'path': best_model_path
            }
        }
        with open(results_path, 'w') as f:
            json.dump(results_data, f, indent=2)
    else:
        print("No models were successfully trained.")
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()

