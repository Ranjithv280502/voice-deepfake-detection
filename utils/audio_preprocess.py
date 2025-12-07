"""
Audio Preprocessing Utilities

Functions for loading, processing, and extracting features from audio files.
All operations run on CPU and return NumPy arrays for model input.
"""

import numpy as np
import librosa
import matplotlib.pyplot as plt
from utils.cpu_config import get_subset


def load_audio(path, sr=16000):
    """
    Load audio file, convert to mono, and resample to target sample rate.
    
    Args:
        path (str): Path to audio file
        sr (int): Target sample rate (default: 16000 Hz)
    
    Returns:
        np.ndarray: Audio signal as 1D numpy array (mono, 16 kHz)
    """
    y, original_sr = librosa.load(path, sr=sr, mono=True)
    return y


def trim_silence(y, top_db=20):
    """
    Remove leading and trailing silence from audio signal.
    
    Args:
        y (np.ndarray): Audio signal
        top_db (int): Silence threshold in dB (default: 20)
    
    Returns:
        np.ndarray: Trimmed audio signal
    """
    y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    return y_trimmed


def extract_mfcc(y, sr, n_mfcc=40, n_fft=2048, hop_length=512):
    """
    Extract Mel-frequency cepstral coefficients (MFCC) features.
    
    Args:
        y (np.ndarray): Audio signal
        sr (int): Sample rate
        n_mfcc (int): Number of MFCC coefficients (default: 40)
        n_fft (int): FFT window size (default: 2048)
        hop_length (int): Hop length for STFT (default: 512)
    
    Returns:
        np.ndarray: MFCC features of shape [n_mfcc, T] where T is time frames
    """
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length
    )
    return mfcc


def extract_melspec(y, sr, n_mels=128, n_fft=2048, hop_length=512):
    """
    Extract Mel-spectrogram features.
    
    Args:
        y (np.ndarray): Audio signal
        sr (int): Sample rate
        n_mels (int): Number of Mel filter banks (default: 128)
        n_fft (int): FFT window size (default: 2048)
        hop_length (int): Hop length for STFT (default: 512)
    
    Returns:
        np.ndarray: Mel-spectrogram of shape [n_mels, T] where T is time frames
    """
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length
    )
    # Convert to log scale (dB)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db


def pad_features(features, max_len):
    """
    Pad or truncate features to uniform shape.
    
    Args:
        features (np.ndarray): Feature array of shape [n_features, T]
        max_len (int): Target time dimension length
    
    Returns:
        np.ndarray: Padded/truncated features of shape [n_features, max_len]
    """
    n_features, current_len = features.shape
    
    if current_len > max_len:
        # Truncate if longer
        features = features[:, :max_len]
    elif current_len < max_len:
        # Pad with zeros if shorter
        pad_width = max_len - current_len
        features = np.pad(features, ((0, 0), (0, pad_width)), mode='constant', constant_values=0)
    
    return features


def visualize_waveform(y, sr, title="Waveform", save_path=None):
    """
    Visualize audio waveform using matplotlib.
    
    Args:
        y (np.ndarray): Audio signal
        sr (int): Sample rate
        title (str): Plot title (default: "Waveform")
        save_path (str, optional): Path to save the plot. If None, displays plot.
    
    Returns:
        None
    """
    time = np.arange(len(y)) / sr
    
    plt.figure(figsize=(12, 4))
    plt.plot(time, y)
    plt.xlabel('Time (seconds)')
    plt.ylabel('Amplitude')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

