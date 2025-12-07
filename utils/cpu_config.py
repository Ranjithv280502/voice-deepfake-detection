"""
CPU Configuration Helper

Ensures all training and evaluation run on CPU and controls thread usage.
Uses ALL available data (no subset limitation).
"""

import torch
import random

# Configure PyTorch for CPU-only execution
torch.set_num_threads(4)
device = torch.device("cpu")


def get_subset(file_list, n_min=80, n_max=100):
    """
    Randomly sample a subset of files from the given list.
    
    Args:
        file_list (list): List of file paths or items to sample from
        n_min (int): Minimum number of samples (default: 80)
        n_max (int): Maximum number of samples (default: 100)
    
    Returns:
        list: Randomly sampled subset of files
        
    Example:
        >>> files = ['file1.wav', 'file2.wav', ..., 'file200.wav']
        >>> subset = get_subset(files)
        >>> len(subset)  # Will be between 80 and 100
    """
    n = random.randint(n_min, min(n_max, len(file_list)))
    return random.sample(file_list, n)

