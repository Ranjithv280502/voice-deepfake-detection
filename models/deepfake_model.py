"""
Deepfake Detection Models

Implements three architectures for binary classification:
1. Small CNN
2. Bi-LSTM
3. Tiny Transformer

Models are defined in separate files:
- models/cnn_model.py
- models/lstm_model.py
- models/transformer_model.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from utils.cpu_config import device

# Import models from separate files
from models.cnn_model import SmallCNN
from models.lstm_model import BiLSTM
from models.transformer_model import TinyTransformer


# ==================== Model Building ====================

def build_model(model_type, **kwargs):
    """
    Build a deepfake detection model.
    
    Args:
        model_type (str): One of 'cnn', 'lstm', or 'transformer'
        **kwargs: Additional arguments for model initialization
    
    Returns:
        nn.Module: Initialized model
    """
    model_type = model_type.lower()
    
    if model_type == 'cnn':
        model = SmallCNN(input_channels=kwargs.get('input_channels', 1))
    elif model_type == 'lstm':
        model = BiLSTM(
            input_dim=kwargs.get('input_dim', 40),
            hidden_dim=kwargs.get('hidden_dim', 128),
            num_layers=kwargs.get('num_layers', 2),
            dropout=kwargs.get('dropout', 0.2)
        )
    elif model_type == 'transformer':
        model = TinyTransformer(
            d_model=kwargs.get('d_model', 256),
            nhead=kwargs.get('nhead', 8),
            num_layers=kwargs.get('num_layers', 6),
            input_dim=kwargs.get('input_dim', 40),
            max_seq_len=kwargs.get('max_seq_len', 500)
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}. Choose from 'cnn', 'lstm', 'transformer'")
    
    model = model.to(device)
    return model


# ==================== Training Functions ====================

def train_model(model, train_loader, val_loader, epochs=10, lr=1e-3):
    """
    Train the deepfake detection model.
    
    Args:
        model (nn.Module): Model to train
        train_loader (DataLoader): Training data loader
        val_loader (DataLoader): Validation data loader
        epochs (int): Number of training epochs (default: 10)
        lr (float): Learning rate (default: 1e-3)
    
    Returns:
        dict: Training history with metrics
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    history = {
        'train_loss': [], 'train_acc': [], 'train_prec': [], 'train_rec': [], 'train_f1': [],
        'val_loss': [], 'val_acc': [], 'val_prec': [], 'val_rec': [], 'val_f1': []
    }
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_preds, train_targets = [], []
        train_loss = 0.0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_preds.extend(predicted.cpu().numpy())
            train_targets.extend(batch_y.cpu().numpy())
        
        # Calculate training metrics
        train_loss /= len(train_loader)
        train_acc = accuracy_score(train_targets, train_preds)
        train_prec = precision_score(train_targets, train_preds, average='weighted', zero_division=0)
        train_rec = recall_score(train_targets, train_preds, average='weighted', zero_division=0)
        train_f1 = f1_score(train_targets, train_preds, average='weighted', zero_division=0)
        
        # Validation phase
        val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate_model(model, val_loader, criterion)
        
        # Store metrics
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['train_prec'].append(train_prec)
        history['train_rec'].append(train_rec)
        history['train_f1'].append(train_f1)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_prec'].append(val_prec)
        history['val_rec'].append(val_rec)
        history['val_f1'].append(val_f1)
        
        # Print metrics
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, Prec: {train_prec:.4f}, "
              f"Rec: {train_rec:.4f}, F1: {train_f1:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, Prec: {val_prec:.4f}, "
              f"Rec: {val_rec:.4f}, F1: {val_f1:.4f}")
        print()
    
    return history


def evaluate_model(model, test_loader, criterion=None):
    """
    Evaluate the model on test/validation data.
    
    Args:
        model (nn.Module): Model to evaluate
        test_loader (DataLoader): Test/validation data loader
        criterion: Loss function (optional, for loss calculation)
    
    Returns:
        tuple: (loss, accuracy, precision, recall, f1_score)
    """
    model.eval()
    test_preds, test_targets = [], []
    test_loss = 0.0
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_x)
            
            if criterion is not None:
                loss = criterion(outputs, batch_y)
                test_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            test_preds.extend(predicted.cpu().numpy())
            test_targets.extend(batch_y.cpu().numpy())
    
    if criterion is not None:
        test_loss /= len(test_loader)
    else:
        test_loss = 0.0
    
    acc = accuracy_score(test_targets, test_preds)
    prec = precision_score(test_targets, test_preds, average='weighted', zero_division=0)
    rec = recall_score(test_targets, test_preds, average='weighted', zero_division=0)
    f1 = f1_score(test_targets, test_preds, average='weighted', zero_division=0)
    
    return test_loss, acc, prec, rec, f1


def save_model(model, model_type):
    """
    Save the trained model weights.
    
    Args:
        model (nn.Module): Trained model
        model_type (str): Model type identifier
    
    Returns:
        str: Path to saved model
    """
    import os
    os.makedirs('models', exist_ok=True)
    
    model_path = f"models/{model_type}_deepfake.pt"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")
    return model_path

