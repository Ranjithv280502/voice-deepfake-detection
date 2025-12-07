"""
Generate Fake Audio for Testing

Uses gTTS (Google Text-to-Speech) to generate fake audio samples
for deepfake detection testing.
"""

import os
from pathlib import Path
from gtts import gTTS
import random

def generate_fake_audio_samples(num_samples=20, output_dir="data/fake"):
    """
    Generate fake audio samples using gTTS.
    
    Args:
        num_samples (int): Number of fake audio samples to generate (default: 20)
        output_dir (str): Output directory for fake audio files (default: data/fake)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Various text samples for diversity
    text_samples = [
        "Hello, this is a generated voice for deepfake testing.",
        "The quick brown fox jumps over the lazy dog.",
        "This is a synthetic voice sample created using text to speech technology.",
        "Deepfake detection requires both real and fake audio samples for training.",
        "Machine learning models need diverse datasets to perform well.",
        "Voice authentication systems must distinguish between real and synthetic voices.",
        "This audio clip was generated using Google Text to Speech API.",
        "Fake audio samples help improve deepfake detection accuracy.",
        "The system analyzes various acoustic features to detect voice deepfakes.",
        "Privacy preserving authentication uses multiple security layers.",
        "Speaker verification compares voice embeddings using cosine similarity.",
        "Differential privacy adds noise to protect individual data points.",
        "Fully homomorphic encryption allows computation on encrypted data.",
        "Zero knowledge proofs verify identity without revealing secrets.",
        "This is sample number fifteen of the generated fake audio dataset.",
        "Audio preprocessing includes resampling, silence trimming, and feature extraction.",
        "Mel frequency cepstral coefficients capture vocal tract characteristics.",
        "Convolutional neural networks process spectrogram images for classification.",
        "Long short term memory networks model temporal dependencies in audio.",
        "Transformer architectures use self attention mechanisms for sequence processing.",
    ]
    
    print("="*70)
    print("Generating Fake Audio Samples")
    print("="*70)
    print(f"Output directory: {output_path}")
    print(f"Number of samples: {num_samples}")
    print()
    
    generated_files = []
    
    # Find existing files to continue numbering
    existing_files = list(output_path.glob("generated_*.wav"))
    start_num = len(existing_files) + 1
    
    print(f"Found {len(existing_files)} existing files. Starting from number {start_num}")
    print()
    
    for i in range(start_num, start_num + num_samples):
        # Select random text or cycle through samples
        text_idx = (i - 1) % len(text_samples)
        text = text_samples[text_idx]
        
        # Add variation to text
        if i > len(text_samples):
            text = f"Sample {i}: {text}"
        
        output_file = output_path / f"generated_{i:03d}.wav"
        
        try:
            print(f"Generating {i}/{num_samples}: {output_file.name}...", end=" ")
            
            # Generate speech
            tts = gTTS(text=text, lang='en', slow=False)
            
            # Save as MP3 first (gTTS default)
            temp_file = output_path / f"temp_{i}.mp3"
            tts.save(str(temp_file))
            
            # Convert MP3 to WAV using librosa (works without ffmpeg)
            import librosa
            import soundfile as sf
            import time
            
            # Small delay to ensure file is written
            time.sleep(0.1)
            
            # Load and convert
            y, sr = librosa.load(str(temp_file), sr=16000, mono=True)
            sf.write(str(output_file), y, sr)
            
            # Delete temp file after a small delay
            time.sleep(0.1)
            try:
                if temp_file.exists():
                    temp_file.unlink()
            except:
                pass  # Ignore if file is locked
            
            print("✓")
            
            generated_files.append(output_file)
            
        except Exception as e:
            print(f"✗ Error: {e}")
            continue
    
    print()
    print("="*70)
    print(f"✓ Generated {len(generated_files)} fake audio samples")
    print(f"  Location: {output_path}")
    print("="*70)
    
    return generated_files


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate fake audio samples using gTTS')
    parser.add_argument('--num-samples', type=int, default=20, 
                       help='Number of fake audio samples to generate (default: 20)')
    parser.add_argument('--output-dir', type=str, default='data/fake',
                       help='Output directory for fake audio (default: data/fake)')
    
    args = parser.parse_args()
    
    generate_fake_audio_samples(
        num_samples=args.num_samples,
        output_dir=args.output_dir
    )

