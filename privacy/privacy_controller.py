"""
Privacy Controller

Coordinates all privacy-preserving modules:
- Differential Privacy (DP)
- Fully Homomorphic Encryption (FHE)
- Zero-Knowledge Proofs (ZKP)

Returns unified privacy metrics for the main pipeline.
"""

import torch
import json
from pathlib import Path
from typing import Dict, Optional, Tuple
from privacy.differential_privacy import train_with_privacy
from privacy.fhe_encryption import (
    create_context,
    encrypt_embedding,
    encrypted_cosine_similarity,
    decrypt_result
)
from privacy.zkp_proof import (
    generate_proof,
    verify_proof,
    simulate_zkp_verification
)
import numpy as np


def apply_dp_training(model, train_loader, val_loader=None, test_loader=None, 
                     epochs=10, noise_multiplier=0.8, max_grad_norm=1.0) -> float:
    """
    Apply differential privacy training to a model.
    
    Args:
        model: PyTorch model to train
        train_loader: Training data loader
        val_loader: Validation data loader (optional)
        test_loader: Test data loader (optional)
        epochs (int): Number of training epochs (default: 10)
        noise_multiplier (float): Noise multiplier for DP (default: 0.8)
        max_grad_norm (float): Maximum gradient norm (default: 1.0)
    
    Returns:
        float: Final epsilon (ε) value
    """
    print("\n" + "="*60)
    print("Applying Differential Privacy Training")
    print("="*60)
    
    try:
        results = train_with_privacy(
            model=model,
            train_loader=train_loader,
            epochs=epochs,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            val_loader=val_loader,
            test_loader=test_loader
        )
        
        epsilon = results.get('final_epsilon', 0.0)
        print(f"\nDifferential Privacy Training Complete")
        print(f"Final ε: {epsilon:.4f}")
        
        return epsilon
    except Exception as e:
        print(f"Error in DP training: {e}")
        import traceback
        traceback.print_exc()
        return 0.0


def encrypt_and_compare(emb1, emb2, context=None) -> float:
    """
    Encrypt two embeddings and compute their similarity using FHE.
    
    Args:
        emb1: First embedding vector
        emb2: Second embedding vector
        context: FHE context (optional, creates new if None)
    
    Returns:
        float: Encrypted cosine similarity score
    """
    print("\n" + "="*60)
    print("FHE Encrypted Comparison")
    print("="*60)
    
    try:
        # Create context if not provided
        if context is None:
            context = create_context()
        
        # Encrypt embeddings
        print("\nEncrypting embeddings...")
        enc1 = encrypt_embedding(emb1, context)
        enc2 = encrypt_embedding(emb2, context)
        
        # Compute encrypted cosine similarity
        print("\nComputing encrypted similarity...")
        dot_product_enc, norm1_sq_enc, norm2_sq_enc = encrypted_cosine_similarity(enc1, enc2)
        
        # Decrypt results
        print("\nDecrypting results...")
        dot_product = decrypt_result(dot_product_enc)
        norm1_sq = decrypt_result(norm1_sq_enc)
        norm2_sq = decrypt_result(norm2_sq_enc)
        
        # Compute cosine similarity
        norm1 = np.sqrt(norm1_sq) if norm1_sq > 0 else 0.0
        norm2 = np.sqrt(norm2_sq) if norm2_sq > 0 else 0.0
        
        if norm1 == 0 or norm2 == 0:
            similarity = 0.0
        else:
            similarity = dot_product / (norm1 * norm2)
        
        # Clamp to [0, 1]
        similarity = max(0.0, min(1.0, similarity))
        
        print(f"\nFHE Comparison Complete")
        print(f"Encrypted Similarity: {similarity:.4f}")
        
        return similarity
    except Exception as e:
        print(f"Error in FHE comparison: {e}")
        import traceback
        traceback.print_exc()
        return 0.0


def generate_and_verify_proof(embedding, test_embedding=None) -> bool:
    """
    Generate zero-knowledge proof for an embedding and verify it.
    
    Args:
        embedding: Original embedding to generate proof for
        test_embedding: Test embedding to verify against (default: same as embedding)
    
    Returns:
        bool: True if proof is verified, False otherwise
    """
    print("\n" + "="*60)
    print("Zero-Knowledge Proof Generation and Verification")
    print("="*60)
    
    try:
        # Generate proof for embedding
        print("\nGenerating proof...")
        proof_hash, salt = generate_proof(embedding)
        print(f"Proof generated: {proof_hash[:16]}...{proof_hash[-16:]}")
        
        # Use test embedding if provided, otherwise use same embedding
        if test_embedding is None:
            test_embedding = embedding
        
        # Verify proof
        print("\nVerifying proof...")
        is_verified = verify_proof(proof_hash, test_embedding, salt)
        
        print(f"\nZKP Verification Complete")
        print(f"Proof Verified: {'✓ TRUE' if is_verified else '✗ FALSE'}")
        
        return is_verified
    except Exception as e:
        print(f"Error in ZKP verification: {e}")
        import traceback
        traceback.print_exc()
        return False


def apply_all_privacy_measures(model=None, train_loader=None, emb1=None, emb2=None, 
                              embedding=None, test_embedding=None) -> Dict:
    """
    Apply all privacy-preserving measures and return combined results.
    
    Args:
        model: PyTorch model for DP training (optional)
        train_loader: Training data loader for DP (optional)
        emb1: First embedding for FHE comparison (optional)
        emb2: Second embedding for FHE comparison (optional)
        embedding: Embedding for ZKP proof (optional)
        test_embedding: Test embedding for ZKP verification (optional)
    
    Returns:
        dict: Combined privacy metrics
    """
    print("\n" + "="*60)
    print("Privacy Controller - Applying All Privacy Measures")
    print("="*60)
    
    results = {
        "differential_privacy_epsilon": None,
        "fhe_similarity": None,
        "zkp_verified": None
    }
    
    # 1. Differential Privacy Training
    if model is not None and train_loader is not None:
        try:
            epsilon = apply_dp_training(model, train_loader)
            results["differential_privacy_epsilon"] = float(epsilon)
        except Exception as e:
            print(f"DP training failed: {e}")
            results["differential_privacy_epsilon"] = None
    else:
        print("\nSkipping DP training (model or train_loader not provided)")
    
    # 2. FHE Encrypted Comparison
    if emb1 is not None and emb2 is not None:
        try:
            similarity = encrypt_and_compare(emb1, emb2)
            results["fhe_similarity"] = float(similarity)
        except Exception as e:
            print(f"FHE comparison failed: {e}")
            results["fhe_similarity"] = None
    else:
        print("\nSkipping FHE comparison (embeddings not provided)")
    
    # 3. Zero-Knowledge Proof
    if embedding is not None:
        try:
            verified = generate_and_verify_proof(embedding, test_embedding)
            results["zkp_verified"] = bool(verified)
        except Exception as e:
            print(f"ZKP verification failed: {e}")
            results["zkp_verified"] = None
    else:
        print("\nSkipping ZKP proof (embedding not provided)")
    
    # Print summary
    print("\n" + "="*60)
    print("Privacy Measures Summary")
    print("="*60)
    print(f"Differential Privacy ε: {results['differential_privacy_epsilon']}")
    print(f"FHE Similarity: {results['fhe_similarity']}")
    print(f"ZKP Verified: {results['zkp_verified']}")
    print("="*60)
    
    return results


def get_privacy_metrics(model=None, train_loader=None, emb1=None, emb2=None, 
                        embedding=None, test_embedding=None) -> Dict:
    """
    Get privacy metrics by applying all available privacy measures.
    
    This is the main function to call from main_pipeline.py.
    Automatically loads DP epsilon from results/privacy_metrics.json if available.
    
    Args:
        model: PyTorch model for DP training (optional)
        train_loader: Training data loader for DP (optional)
        emb1: First embedding for FHE comparison (optional)
        emb2: Second embedding for FHE comparison (optional)
        embedding: Embedding for ZKP proof (optional)
        test_embedding: Test embedding for ZKP verification (optional)
    
    Returns:
        dict: Privacy metrics dictionary with format:
        {
            "differential_privacy_epsilon": float or None,
            "fhe_similarity": float or None,
            "zkp_verified": bool or None
        }
    """
    # Get privacy measures
    results = apply_all_privacy_measures(
        model=model,
        train_loader=train_loader,
        emb1=emb1,
        emb2=emb2,
        embedding=embedding,
        test_embedding=test_embedding
    )
    
    # Try to load DP epsilon from saved file if not already computed
    if results.get('differential_privacy_epsilon') is None:
        privacy_metrics_path = Path("results/privacy_metrics.json")
        if privacy_metrics_path.exists():
            try:
                with open(privacy_metrics_path, 'r') as f:
                    dp_data = json.load(f)
                    dp_epsilon = dp_data.get('final_epsilon')
                    if dp_epsilon is not None:
                        results['differential_privacy_epsilon'] = float(dp_epsilon)
            except Exception as e:
                # Silently fail - file might be corrupted or missing
                pass
    
    return results

