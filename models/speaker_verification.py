"""
Speaker Verification Module

Uses SpeechBrain's pre-trained ECAPA-TDNN model for speaker verification.
CPU-only implementation with embedding caching.
"""

import torch
import torchaudio
try:
    from speechbrain.inference.speaker import SpeakerRecognition
except ImportError:
    # Fallback for older SpeechBrain versions
    from speechbrain.pretrained import SpeakerRecognition
import numpy as np
import os
import json
from pathlib import Path


# Initialize model globally (CPU-only)
recognizer = None


def _initialize_recognizer():
    """Initialize the speaker recognition model."""
    global recognizer
    if recognizer is None:
        print("Loading SpeechBrain speaker recognition model...")
        try:
            # Try to load with newer API
            recognizer = SpeakerRecognition.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="pretrained_models/spkrec-ecapa-voxceleb",
                run_opts={"device": "cpu"}
            )
        except TypeError as e:
            if "use_auth_token" in str(e):
                # Fix for huggingface_hub compatibility issue
                # Patch the fetching function to remove use_auth_token
                import speechbrain.utils.fetching as fetching
                import functools
                
                # Store original fetch function
                original_fetch = fetching.fetch
                
                # Create patched version
                def patched_fetch(*args, **kwargs):
                    # Remove use_auth_token if present
                    if 'use_auth_token' in kwargs:
                        kwargs.pop('use_auth_token')
                    return original_fetch(*args, **kwargs)
                
                # Temporarily patch
                fetching.fetch = patched_fetch
                
                try:
                    recognizer = SpeakerRecognition.from_hparams(
                        source="speechbrain/spkrec-ecapa-voxceleb",
                        savedir="pretrained_models/spkrec-ecapa-voxceleb",
                        run_opts={"device": "cpu"}
                    )
                finally:
                    # Restore original
                    fetching.fetch = original_fetch
            else:
                raise
        
        print("✓ Speaker recognition model loaded (CPU mode)")
    return recognizer


def get_embedding(audio_path: str) -> np.ndarray:
    # Initialize recognizer if needed
    _initialize_recognizer()
    
    # Check cache first
    embed_path = Path("results/embeddings") / (Path(audio_path).stem + ".npy")
    embed_path.parent.mkdir(parents=True, exist_ok=True)
    
    if embed_path.exists():
        print(f"Loading cached embedding: {embed_path.name}")
        return np.load(embed_path)
    
    # Extract embedding
    print(f"Extracting embedding from: {Path(audio_path).name}")
    embedding = recognizer.encode_file(audio_path)
    emb_np = embedding.squeeze().cpu().numpy()
    
    # Cache the embedding
    np.save(embed_path, emb_np)
    print(f"Embedding cached to: {embed_path}")
    
    return emb_np


def compare_embeddings(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """
    Compute cosine similarity between two embeddings.
    
    Args:
        emb1 (np.ndarray): First embedding
        emb2 (np.ndarray): Second embedding
    
    Returns:
        float: Cosine similarity score (0-1, higher = more similar)
    """
    # Normalize embeddings (with small epsilon to avoid division by zero)
    emb1 = emb1 / (np.linalg.norm(emb1) + 1e-8)
    emb2 = emb2 / (np.linalg.norm(emb2) + 1e-8)
    
    # Compute cosine similarity
    similarity = float(np.dot(emb1, emb2))
    
    return similarity


def verify_user(registered_audio: str, test_audio: str, threshold: float = 0.75) -> dict:
    # Extract embeddings
    emb1 = get_embedding(registered_audio)
    emb2 = get_embedding(test_audio)
    
    # Compute similarity
    score = compare_embeddings(emb1, emb2)
    
    # Create result dictionary
    result = {
        "similarity_score": round(score, 3),
        "verified": bool(score >= threshold)
    }
    
    # Print result
    print(f"[Speaker Verification] Similarity: {score:.3f} → Verified: {result['verified']}")
    
    return result


if __name__ == "__main__":
    """Test the speaker verification module."""
    import sys
    
    if len(sys.argv) >= 3:
        registered = sys.argv[1]
        test = sys.argv[2]
        threshold = float(sys.argv[3]) if len(sys.argv) > 3 else 0.75
        
        result = verify_user(registered, test, threshold)
        print(f"\nResult: {result}")
    else:
        print("Usage: python models/speaker_verification.py <registered_audio> <test_audio> [threshold]")
        print("\nExample:")
        print("  python models/speaker_verification.py data/registered_voice.wav data/test_voice.wav 0.75")
        
        # Example with test files if they exist
        registered_example = "data/registered_voice.wav"
        test_example = "data/test_voice.wav"
        
        if os.path.exists(registered_example) and os.path.exists(test_example):
            print(f"\nRunning example with: {registered_example} and {test_example}")
            result = verify_user(registered_example, test_example)
            print(f"Result: {result}")
