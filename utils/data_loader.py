"""
Data Loading Utilities

Handles loading and preparing datasets from the data folder for deepfake detection.
"""

import os
import glob
import zipfile
import tarfile
import shutil
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from utils.cpu_config import get_subset, device
from utils.audio_preprocess import load_audio, trim_silence, extract_mfcc, extract_melspec, pad_features


class AudioDataset(Dataset):
    """Dataset class for audio files with labels."""
    
    def __init__(self, file_paths, labels, feature_type='mfcc', max_len=500, sr=16000):
        """
        Initialize audio dataset.
        
        Args:
            file_paths (list): List of audio file paths
            labels (list): List of labels (0=real, 1=fake)
            feature_type (str): 'mfcc' or 'melspec' (default: 'mfcc')
            max_len (int): Maximum sequence length for padding (default: 500)
            sr (int): Sample rate (default: 16000)
        """
        self.file_paths = file_paths
        self.labels = labels
        self.feature_type = feature_type
        self.max_len = max_len
        self.sr = sr
    
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        label = self.labels[idx]
        
        try:
            # Load and preprocess audio
            y = load_audio(file_path, sr=self.sr)
            y = trim_silence(y)
            
            # Extract features
            if self.feature_type == 'mfcc':
                features = extract_mfcc(y, self.sr)  # Shape: [40, T]
            elif self.feature_type == 'melspec':
                features = extract_melspec(y, self.sr)  # Shape: [128, T]
            else:
                raise ValueError(f"Unknown feature type: {self.feature_type}")
            
            # Pad/truncate to uniform length
            features = pad_features(features, self.max_len)
            
            # Convert to tensor
            # For CNN: add channel dimension [1, height, width]
            # For LSTM/Transformer: [seq_len, features] -> [features, seq_len] -> transpose
            if self.feature_type == 'melspec':
                # For CNN: [1, 128, max_len]
                features = torch.FloatTensor(features).unsqueeze(0)
            else:
                # For LSTM/Transformer: [max_len, 40] (transpose for sequence models)
                features = torch.FloatTensor(features.T)  # [T, features]
            
            label = torch.LongTensor([label])[0]
            
            return features, label
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            # Return zero features on error
            if self.feature_type == 'melspec':
                features = torch.zeros(1, 128, self.max_len)
            else:
                features = torch.zeros(self.max_len, 40)
            label = torch.LongTensor([0])[0]
            return features, label


def extract_archive(archive_path, extract_to=None):
    """
    Extract archive file (zip, tar, tar.gz) from data folder.
    
    Args:
        archive_path (str): Path to archive file
        extract_to (str): Directory to extract to (default: same directory as archive)
    
    Returns:
        str: Path to extracted directory
    """
    archive_path = Path(archive_path)
    
    if extract_to is None:
        extract_to = archive_path.parent / archive_path.stem
    else:
        extract_to = Path(extract_to)
    
    extract_to.mkdir(parents=True, exist_ok=True)
    
    print(f"Extracting {archive_path.name} to {extract_to}...")
    
    if archive_path.suffix == '.zip' or archive_path.name.endswith('.zip'):
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
    elif archive_path.suffix in ['.tar', '.gz'] or '.tar.gz' in archive_path.name:
        with tarfile.open(archive_path, 'r:*') as tar_ref:
            tar_ref.extractall(extract_to)
    else:
        # Try to detect format
        try:
            with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
        except:
            try:
                with tarfile.open(archive_path, 'r:*') as tar_ref:
                    tar_ref.extractall(extract_to)
            except Exception as e:
                raise ValueError(f"Could not extract archive: {e}")
    
    print(f"Extraction complete: {extract_to}")
    return str(extract_to)


def find_audio_files(data_dir, extensions=['.wav', '.mp3', '.flac', '.m4a']):
    """
    Find all audio files in the data directory.
    
    Args:
        data_dir (str): Root directory to search
        extensions (list): List of audio file extensions to search for
    
    Returns:
        list: List of audio file paths
    """
    audio_files = []
    data_dir = Path(data_dir)
    
    for ext in extensions:
        # Search recursively
        pattern = f"**/*{ext}"
        audio_files.extend(data_dir.glob(pattern))
        # Also try uppercase
        pattern = f"**/*{ext.upper()}"
        audio_files.extend(data_dir.glob(pattern))
    
    # Convert to strings and remove duplicates
    audio_files = sorted(list(set(str(f) for f in audio_files)))
    
    return audio_files


def organize_dataset(data_dir, real_subdir='real', fake_subdir='fake'):
    """
    Organize audio files into real/fake based on metadata or directory structure.
    
    For "In the Wild" dataset: Uses meta.csv to label files as bona-fide (real) or spoof (fake).
    For other datasets: Uses directory structure or filename inference.
    
    Args:
        data_dir (str): Root data directory
        real_subdir (str): Subdirectory name for real audio (default: 'real')
        fake_subdir (str): Subdirectory name for fake audio (default: 'fake')
    
    Returns:
        tuple: (real_files, fake_files) lists
    """
    data_dir = Path(data_dir)
    real_dir = data_dir / real_subdir
    fake_dir = data_dir / fake_subdir
    
    real_files = []
    fake_files = []
    
    # Check for extracted data directory with metadata (In the Wild dataset)
    extracted_dir = data_dir / "download_extracted"
    if extracted_dir.exists():
        # Look for meta.csv file
        for subdir in extracted_dir.iterdir():
            if subdir.is_dir():
                meta_file = subdir / "meta.csv"
                if meta_file.exists():
                    print(f"Found metadata file: {meta_file}")
                    try:
                        import pandas as pd
                        df = pd.read_csv(meta_file)
                        
                        # Check if it has 'label' column
                        if 'label' in df.columns and 'file' in df.columns:
                            # Map labels: bona-fide = real, spoof = fake
                            for _, row in df.iterrows():
                                file_path = subdir / row['file']
                                if file_path.exists():
                                    label = str(row['label']).lower()
                                    if 'bona-fide' in label or 'bonafide' in label or 'real' in label:
                                        real_files.append(str(file_path))
                                    elif 'spoof' in label or 'fake' in label:
                                        fake_files.append(str(file_path))
                            
                            print(f"  Loaded from metadata: {len(real_files)} real (bona-fide), {len(fake_files)} fake (spoof)")
                        else:
                            # No label column, treat all as real
                            subdir_files = find_audio_files(subdir)
                            real_files.extend(subdir_files)
                            print(f"  No labels in metadata, treating {len(subdir_files)} files as real")
                    except Exception as e:
                        print(f"  Error reading metadata: {e}")
                        # Fallback: treat all files in directory as real
                        subdir_files = find_audio_files(subdir)
                        real_files.extend(subdir_files)
    
    # Find files in organized structure (data/real/ and data/fake/)
    if real_dir.exists():
        real_dir_files = find_audio_files(real_dir)
        real_files.extend(real_dir_files)
        if real_dir_files:
            print(f"Found {len(real_dir_files)} real files in {real_subdir}/ directory")
    
    if fake_dir.exists():
        fake_dir_files = find_audio_files(fake_dir)
        fake_files.extend(fake_dir_files)
        if fake_dir_files:
            print(f"Found {len(fake_dir_files)} fake files in {fake_subdir}/ directory")
    
    # Remove duplicates
    real_files = list(set(real_files))
    fake_files = list(set(fake_files))
    
    # If still no files, try to infer from filenames
    if not real_files and not fake_files:
        all_files = find_audio_files(data_dir)
        
        for file_path in all_files:
            filename = Path(file_path).name.lower()
            file_path_str = str(file_path).lower()
            
            # Skip fake directory files (already found)
            if 'fake' in file_path_str and fake_dir.exists():
                continue
            
            if any(keyword in filename or keyword in file_path_str for keyword in ['fake', 'deepfake', 'synthetic', 'generated', 'spoof']):
                fake_files.append(file_path)
            elif any(keyword in filename or keyword in file_path_str for keyword in ['real', 'authentic', 'original', 'genuine', 'bona-fide', 'bonafide']):
                real_files.append(file_path)
            else:
                # Default: assume real if can't determine
                real_files.append(file_path)
    
    return real_files, fake_files


def prepare_dataloaders(data_dir, feature_type='mfcc', max_len=500, batch_size=4, 
                        train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
                        random_seed=42):
    """
    Prepare train/val/test dataloaders from data folder.
    Uses ALL available data (no subset limitation).
    
    Args:
        data_dir (str): Path to data directory
        feature_type (str): 'mfcc' or 'melspec' (default: 'mfcc')
        max_len (int): Maximum sequence length (default: 500)
        batch_size (int): Batch size for DataLoader (default: 4)
        train_ratio (float): Training set ratio (default: 0.7)
        val_ratio (float): Validation set ratio (default: 0.15)
        test_ratio (float): Test set ratio (default: 0.15)
        random_seed (int): Random seed for reproducibility (default: 42)
    
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    
    data_dir = Path(data_dir)
    
    # Check if there's a large file that might be an archive
    download_file = data_dir / 'download'
    if download_file.exists() and download_file.stat().st_size > 100 * 1024 * 1024:  # > 100MB
        print(f"Found large file: {download_file.name} ({download_file.stat().st_size / 1e9:.2f} GB)")
        print("Attempting to extract...")
        try:
            extracted_dir = extract_archive(download_file)
            # Update data_dir to extracted location
            data_dir = Path(extracted_dir)
        except Exception as e:
            print(f"Could not extract archive, using existing files: {e}")
    
    # Organize dataset
    real_files, fake_files = organize_dataset(data_dir)
    
    print(f"Found {len(real_files)} real audio files")
    print(f"Found {len(fake_files)} fake audio files")
    
    # Use ALL data (no subset limitation)
    print(f"Using ALL data: {len(real_files)} real and {len(fake_files)} fake files")
    
    # Create labels: 0 = real, 1 = fake
    file_paths = real_files + fake_files
    labels = [0] * len(real_files) + [1] * len(fake_files)
    
    # Shuffle
    indices = np.random.permutation(len(file_paths))
    file_paths = [file_paths[i] for i in indices]
    labels = [labels[i] for i in indices]
    
    # Split into train/val/test
    n_total = len(file_paths)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_files = file_paths[:n_train]
    train_labels = labels[:n_train]
    val_files = file_paths[n_train:n_train+n_val]
    val_labels = labels[n_train:n_train+n_val]
    test_files = file_paths[n_train+n_val:]
    test_labels = labels[n_train+n_val:]
    
    print(f"Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")
    
    # Create datasets
    train_dataset = AudioDataset(train_files, train_labels, feature_type, max_len)
    val_dataset = AudioDataset(val_files, val_labels, feature_type, max_len)
    test_dataset = AudioDataset(test_files, test_labels, feature_type, max_len)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader

