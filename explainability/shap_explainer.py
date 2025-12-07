"""
SHAP Explainability Module

Computes SHAP values for deepfake detection models to explain predictions.
CPU-only implementation with minimal samples for efficiency.
"""

import os
import torch
import numpy as np
import shap
import matplotlib.pyplot as plt
from pathlib import Path
from utils.cpu_config import device
from utils.data_loader import prepare_dataloaders, AudioDataset
from models.deepfake_model import build_model


def load_best_model(model_path='models/best_model.pt', model_type=None):
    """
    Load the best trained model.
    
    Args:
        model_path (str): Path to best model weights (default: 'models/best_model.pt')
        model_type (str, optional): Model type ('cnn', 'lstm', 'transformer'). 
                                   If None, tries to infer from model structure.
    
    Returns:
        tuple: (model, model_type) - Loaded model and its type
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Best model not found at {model_path}")
    
    # Try to infer model type from saved model or try all types
    if model_type is None:
        # Try to load and check model structure
        # For now, we'll try LSTM first (most common for MFCC)
        model_type = 'lstm'
    
    print(f"Loading {model_type.upper()} model from {model_path}...")
    
    # Build model based on type
    if model_type == 'cnn':
        model = build_model('cnn', input_channels=1)
    elif model_type == 'lstm':
        model = build_model('lstm', input_dim=40, hidden_dim=128, num_layers=2, dropout=0.2)
    elif model_type == 'transformer':
        model = build_model('transformer', input_dim=40, d_model=256, nhead=8, num_layers=6, max_seq_len=500)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Load weights
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded successfully")
    return model, model_type


def get_sample_data(data_dir='data', n_real=1, n_fake=1, n_background=5, max_len=500):
    """
    Get sample data for SHAP explanation (1 real + 1 fake) and background samples.
    
    Args:
        data_dir (str): Path to data directory
        n_real (int): Number of real samples (default: 1)
        n_fake (int): Number of fake samples (default: 1)
        n_background (int): Number of background samples for SHAP (default: 5)
        max_len (int): Maximum sequence length (default: 500)
    
    Returns:
        tuple: (real_samples, fake_samples, background_samples, real_labels, fake_labels)
    """
    print(f"Loading sample data from {data_dir}...")
    
    # Prepare dataloader to get data
    train_loader, _, _ = prepare_dataloaders(
        data_dir=data_dir,
        feature_type='mfcc',  # SHAP works with MFCC features
        max_len=max_len,
        batch_size=1,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        random_seed=42
    )
    
    # Collect samples
    real_samples = []
    fake_samples = []
    background_samples = []
    real_labels = []
    fake_labels = []
    
    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        label = batch_y.item()
        
        # Convert to numpy for SHAP
        x_np = batch_x.cpu().numpy()
        
        if label == 0 and len(real_samples) < n_real:
            real_samples.append(x_np[0])
            real_labels.append(label)
        elif label == 1 and len(fake_samples) < n_fake:
            fake_samples.append(x_np[0])
            fake_labels.append(label)
        elif len(background_samples) < n_background:
            background_samples.append(x_np[0])
        
        # Stop when we have enough samples
        if len(real_samples) >= n_real and len(fake_samples) >= n_fake and len(background_samples) >= n_background:
            break
    
    if len(real_samples) < n_real or len(fake_samples) < n_fake:
        print(f"Warning: Could not find enough samples. Found {len(real_samples)} real, {len(fake_samples)} fake")
    
    if len(background_samples) < n_background:
        print(f"Warning: Only found {len(background_samples)} background samples (requested {n_background})")
    
    print(f"Collected {len(real_samples)} real, {len(fake_samples)} fake, {len(background_samples)} background samples")
    
    return real_samples, fake_samples, background_samples, real_labels, fake_labels


def create_model_wrapper(model, model_type):
    """
    Create a wrapper function for SHAP that handles model input/output.
    
    Args:
        model: PyTorch model
        model_type (str): Model type ('cnn', 'lstm', 'transformer')
    
    Returns:
        function: Wrapper function for SHAP
    """
    def model_wrapper(X):
        """
        Wrapper function for SHAP explainer.
        
        Args:
            X: Input features (numpy array)
        
        Returns:
            numpy array: Model predictions
        """
        # Convert to tensor
        if isinstance(X, np.ndarray):
            X_tensor = torch.FloatTensor(X).to(device)
        else:
            X_tensor = X.to(device)
        
        # Handle different input shapes
        if len(X_tensor.shape) == 2:
            # Add batch dimension if needed
            if model_type == 'lstm' or model_type == 'transformer':
                # X shape: [batch, seq_len, features] or [seq_len, features]
                if len(X_tensor.shape) == 2:
                    X_tensor = X_tensor.unsqueeze(0)
            elif model_type == 'cnn':
                # X shape: [batch, channels, height, width]
                if len(X_tensor.shape) == 3:
                    X_tensor = X_tensor.unsqueeze(0)
        
        # Get predictions
        with torch.no_grad():
            outputs = model(X_tensor)
            # Return probabilities for class 1 (fake)
            if isinstance(outputs, torch.Tensor):
                probs = outputs.cpu().numpy()
                return probs[:, 1] if probs.shape[1] > 1 else probs.flatten()
        
        return outputs.cpu().numpy()
    
    return model_wrapper


def compute_shap_values(model, model_type, samples, background_samples):
    """
    Compute SHAP values for given samples.
    
    Args:
        model: PyTorch model
        model_type (str): Model type
        samples (list): List of sample arrays to explain
        background_samples (list): Background samples for SHAP
    
    Returns:
        tuple: (shap_values, explainer)
    """
    print("Computing SHAP values...")
    
    # Prepare background data - flatten sequences for SHAP
    background = np.array(background_samples)
    print(f"Background shape (original): {background.shape}")
    
    # Flatten sequences: [batch, seq_len, features] -> [batch, seq_len * features]
    if len(background.shape) == 3:
        background_flat = background.reshape(background.shape[0], -1)
    else:
        background_flat = background
    print(f"Background shape (flattened): {background_flat.shape}")
    
    # Prepare samples - flatten sequences
    samples_array = np.array(samples)
    print(f"Samples shape (original): {samples_array.shape}")
    
    if len(samples_array.shape) == 3:
        samples_flat = samples_array.reshape(samples_array.shape[0], -1)
    else:
        samples_flat = samples_array
    print(f"Samples shape (flattened): {samples_flat.shape}")
    
    # Create model wrapper that handles flattened input
    def model_wrapper_flat(X_flat):
        """Wrapper that unflattens input before passing to model."""
        # Reshape back: [batch, seq_len * features] -> [batch, seq_len, features]
        if model_type in ['lstm', 'transformer']:
            # For LSTM/Transformer: reshape to [batch, seq_len, features]
            batch_size = X_flat.shape[0] if len(X_flat.shape) > 1 else 1
            if len(X_flat.shape) == 1:
                X_flat = X_flat.reshape(1, -1)
            # Assume 40 features (MFCC) and 500 seq_len
            n_features = 40
            seq_len = X_flat.shape[1] // n_features
            X_reshaped = X_flat.reshape(batch_size, seq_len, n_features)
        else:
            X_reshaped = X_flat
        
        # Use original model wrapper
        model_fn = create_model_wrapper(model, model_type)
        return model_fn(X_reshaped)
    
    # Create SHAP explainer with flattened background
    explainer = shap.KernelExplainer(model_wrapper_flat, background_flat)
    
    # Compute SHAP values with flattened samples
    print("Computing SHAP values (this may take a few minutes on CPU)...")
    shap_values_flat = explainer.shap_values(samples_flat, nsamples=50)  # Reduced for CPU speed
    
    # Reshape SHAP values back to original shape
    if isinstance(shap_values_flat, list):
        shap_values_flat = shap_values_flat[0]
    
    # Reshape back to [batch, seq_len, features]
    if len(samples_array.shape) == 3:
        shap_values = shap_values_flat.reshape(samples_array.shape)
    else:
        shap_values = shap_values_flat
    
    print("SHAP values computed")
    return shap_values, explainer


def plot_shap_waterfall(shap_values, sample, feature_names=None, model_name='Model', 
                       sample_label='Sample', save_path=None):
    """
    Plot SHAP waterfall plot.
    
    Args:
        shap_values: SHAP values array
        sample: Original sample array
        feature_names: Names for features (optional)
        model_name (str): Name of the model
        sample_label (str): Label for the sample
        save_path (str, optional): Path to save the plot
    """
    # Flatten if needed (for sequence models)
    if len(shap_values.shape) > 1:
        shap_flat = shap_values.flatten()
        sample_flat = sample.flatten()
    else:
        shap_flat = shap_values
        sample_flat = sample
    
    # Limit to top features for visualization (too many features makes plot unreadable)
    # Take top 20 features by absolute SHAP value
    top_k = min(20, len(shap_flat))
    top_indices = np.argsort(np.abs(shap_flat))[-top_k:][::-1]
    
    shap_top = shap_flat[top_indices]
    sample_top = sample_flat[top_indices]
    
    # Create feature names if not provided
    if feature_names is None:
        feature_names = [f'Feature_{i}' for i in range(len(shap_flat))]
    
    # Get top feature names
    feature_names_top = [feature_names[i] if i < len(feature_names) else f'Feature_{i}' for i in top_indices]
    
    # Create SHAP Explanation object
    explanation = shap.Explanation(
        values=shap_top,
        base_values=np.mean(shap_flat),  # Use original mean
        data=sample_top,
        feature_names=feature_names_top
    )
    
    # Create waterfall plot
    plt.figure(figsize=(12, 8))
    shap.plots.waterfall(explanation, show=False, max_display=top_k)
    plt.title(f'SHAP Waterfall Plot - {model_name} - {sample_label} (Top {top_k} Features)')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Waterfall plot saved to {save_path}")
        plt.close()
    else:
        plt.show()


def plot_shap_heatmap(shap_values, samples, feature_names=None, model_name='Model', save_path=None):
    """
    Plot SHAP heatmap.
    
    Args:
        shap_values: SHAP values array
        samples: Original samples array
        feature_names: Names for features (optional)
        model_name (str): Name of the model
        save_path (str, optional): Path to save the plot
    """
    # Flatten for heatmap (SHAP heatmap needs 2D: [samples, features])
    if len(shap_values.shape) == 3:
        # [batch, seq_len, features] -> [batch, seq_len * features]
        n_samples = shap_values.shape[0]
        shap_flat = shap_values.reshape(n_samples, -1)
        samples_flat = np.array(samples).reshape(n_samples, -1)
    elif len(shap_values.shape) == 2:
        shap_flat = shap_values
        samples_flat = np.array(samples) if len(np.array(samples).shape) == 2 else np.array(samples).reshape(1, -1)
    else:
        shap_flat = shap_values.reshape(1, -1)
        samples_flat = np.array(samples).flatten().reshape(1, -1)
    
    # Limit to top features for readability
    # Average absolute SHAP values across samples to find important features
    feature_importance = np.mean(np.abs(shap_flat), axis=0)
    top_k = min(50, shap_flat.shape[1])  # Top 50 features
    top_indices = np.argsort(feature_importance)[-top_k:][::-1]
    
    shap_top = shap_flat[:, top_indices]
    samples_top = samples_flat[:, top_indices]
    
    # Get top feature names
    if feature_names is None:
        feature_names = [f'Feature_{i}' for i in range(shap_flat.shape[1])]
    feature_names_top = [feature_names[i] if i < len(feature_names) else f'Feature_{i}' for i in top_indices]
    
    plt.figure(figsize=(14, 8))
    shap.plots.heatmap(
        shap.Explanation(
            values=shap_top,
            data=samples_top,
            feature_names=feature_names_top
        ),
        show=False,
        max_display=top_k
    )
    plt.title(f'SHAP Heatmap - {model_name} (Top {top_k} Features)')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Heatmap saved to {save_path}")
        plt.close()
    else:
        plt.show()


def main():
    """Main function to run SHAP explainability."""
    print("="*60)
    print("SHAP Explainability Analysis")
    print("="*60)
    print(f"Device: {device}")
    print()
    
    # Configuration
    model_path = 'models/best_model.pt'
    data_dir = 'data'
    output_dir = 'results/explanations'
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load best model
    try:
        # Try to infer model type or use LSTM as default
        model, model_type = load_best_model(model_path, model_type='lstm')
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Trying alternative model types...")
        for mt in ['lstm', 'transformer', 'cnn']:
            try:
                model, model_type = load_best_model(model_path, model_type=mt)
                break
            except:
                continue
        else:
            raise ValueError("Could not load model with any known type")
    
    # Get sample data (1 real + 1 fake + background)
    real_samples, fake_samples, background_samples, real_labels, fake_labels = get_sample_data(
        data_dir=data_dir,
        n_real=1,
        n_fake=1,
        n_background=5,
        max_len=500
    )
    
    if len(real_samples) == 0 or len(fake_samples) == 0:
        print("Error: Could not find both real and fake samples")
        return
    
    # Combine samples for explanation
    all_samples = real_samples + fake_samples
    sample_labels = ['Real', 'Fake']
    
    # Compute SHAP values
    shap_values, explainer = compute_shap_values(
        model, 
        model_type, 
        all_samples, 
        background_samples
    )
    
    # Handle different SHAP values formats
    if isinstance(shap_values, list):
        shap_values = shap_values[0]  # Take first class if list
    
    # Create feature names (MFCC features)
    # For flattened sequences: seq_len * n_features
    if len(all_samples[0].shape) == 3:
        seq_len, n_features = all_samples[0].shape[1], all_samples[0].shape[2]
        feature_names = [f'MFCC_{f}_T{t}' for t in range(seq_len) for f in range(n_features)]
    elif len(all_samples[0].shape) == 2:
        n_features = all_samples[0].shape[-1]
        feature_names = [f'MFCC_{i}' for i in range(n_features)]
    else:
        feature_names = [f'Feature_{i}' for i in range(len(all_samples[0].flatten()))]
    
    # Plot waterfall for each sample
    print("\nGenerating waterfall plots...")
    for i, (sample, label) in enumerate(zip(all_samples, sample_labels)):
        save_path = os.path.join(output_dir, f'waterfall_{label.lower()}.png')
        
        # Get SHAP values for this sample
        if len(shap_values.shape) > 1:
            sample_shap = shap_values[i]
        else:
            sample_shap = shap_values
        
        plot_shap_waterfall(
            sample_shap,
            sample,
            feature_names=feature_names,
            model_name=f'{model_type.upper()} Model',
            sample_label=label,
            save_path=save_path
        )
    
    # Plot heatmap for all samples
    print("\nGenerating heatmap...")
    heatmap_path = os.path.join(output_dir, 'shap_heatmap.png')
    plot_shap_heatmap(
        shap_values,
        np.array(all_samples),
        feature_names=feature_names,
        model_name=f'{model_type.upper()} Model',
        save_path=heatmap_path
    )
    
    print(f"\n{'='*60}")
    print("SHAP Explanation Complete")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

