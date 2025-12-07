"""
Fully Homomorphic Encryption (FHE) Module

Implements FHE operations using TenSEAL CKKS scheme for privacy-preserving
speaker verification. CPU-only implementation.
"""

import time
import numpy as np
import tenseal as ts
from typing import Tuple, Optional


class FHEContext:
    """FHE context manager for CKKS encryption."""
    
    def __init__(self, poly_modulus_degree=8192, coeff_mod_bit_sizes=[60, 40, 40, 60]):
        """
        Initialize FHE context.
        
        Args:
            poly_modulus_degree (int): Polynomial modulus degree (default: 8192)
            coeff_mod_bit_sizes (list): Coefficient modulus bit sizes (default: [60, 40, 40, 60])
        """
        self.context = None
        self.poly_modulus_degree = poly_modulus_degree
        self.coeff_mod_bit_sizes = coeff_mod_bit_sizes
        self._create_context()
    
    def _create_context(self):
        """Create CKKS context."""
        print("Creating CKKS context...")
        start_time = time.time()
        
        # Create CKKS context
        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=self.poly_modulus_degree,
            coeff_mod_bit_sizes=self.coeff_mod_bit_sizes
        )
        
        # Generate keys
        self.context.generate_galois_keys()
        self.context.global_scale = 2**40
        
        elapsed = time.time() - start_time
        print(f"Context created in {elapsed:.4f} seconds")
    
    def get_context(self):
        """Get the FHE context."""
        return self.context


# Global context instance
_global_context = None


def create_context(poly_modulus_degree=8192, coeff_mod_bit_sizes=[60, 40, 40, 60]):
    """
    Create CKKS context for FHE operations.
    
    Args:
        poly_modulus_degree (int): Polynomial modulus degree (default: 8192)
        coeff_mod_bit_sizes (list): Coefficient modulus bit sizes (default: [60, 40, 40, 60])
    
    Returns:
        ts.Context: TenSEAL CKKS context
    """
    global _global_context
    if _global_context is None:
        _global_context = FHEContext(poly_modulus_degree, coeff_mod_bit_sizes)
    return _global_context.get_context()


def encrypt_embedding(embedding, context=None):
    """
    Encrypt speaker embedding vector.
    
    Args:
        embedding (np.ndarray): Speaker embedding vector to encrypt
        context (ts.Context, optional): FHE context. If None, creates new one.
    
    Returns:
        ts.CKKSVector: Encrypted embedding vector
    """
    if context is None:
        context = create_context()
    
    # Convert to numpy array if needed
    embedding = np.array(embedding, dtype=np.float64)
    
    print(f"Encrypting embedding of shape {embedding.shape}...")
    start_time = time.time()
    
    # Encrypt the vector
    encrypted = ts.ckks_vector(context, embedding)
    
    elapsed = time.time() - start_time
    print(f"Encryption completed in {elapsed:.4f} seconds")
    
    return encrypted


def encrypted_cosine_similarity(enc1, enc2):
    """
    Compute cosine similarity between two encrypted embeddings.
    
    Args:
        enc1 (ts.CKKSVector): First encrypted embedding
        enc2 (ts.CKKSVector): Second encrypted embedding
    
    Returns:
        ts.CKKSVector: Encrypted cosine similarity result
    """
    print("Computing encrypted cosine similarity...")
    start_time = time.time()
    
    # Compute dot product (encrypted)
    dot_product = enc1.dot(enc2)
    
    # Compute norms (encrypted)
    norm1_sq = enc1.dot(enc1)  # ||enc1||^2
    norm2_sq = enc2.dot(enc2)  # ||enc2||^2
    
    # For cosine similarity: dot_product / (sqrt(norm1_sq) * sqrt(norm2_sq))
    # Since we can't compute sqrt in encrypted form easily, we'll return the dot product
    # and compute the full cosine similarity after decryption
    # Alternatively, we can approximate: dot_product / (norm1_sq + norm2_sq) * 2
    
    # For now, return dot product and norms separately
    # The caller can decrypt and compute full cosine similarity
    
    elapsed = time.time() - start_time
    print(f"Encrypted computation completed in {elapsed:.4f} seconds")
    
    return dot_product, norm1_sq, norm2_sq


def decrypt_result(encrypted_result):
    """
    Decrypt FHE computation result.
    
    Args:
        encrypted_result (ts.CKKSVector): Encrypted result to decrypt
    
    Returns:
        float: Decrypted result
    """
    print("Decrypting result...")
    start_time = time.time()
    
    # Decrypt
    decrypted = encrypted_result.decrypt()
    
    # Handle different return types
    if isinstance(decrypted, list):
        # If it's a list, take the first element (for scalar results)
        result = float(decrypted[0]) if len(decrypted) > 0 else 0.0
    elif isinstance(decrypted, np.ndarray):
        result = float(decrypted[0]) if decrypted.size > 0 else 0.0
    else:
        result = float(decrypted)
    
    elapsed = time.time() - start_time
    print(f"Decryption completed in {elapsed:.4f} seconds")
    
    return result


def compute_cosine_similarity_fhe(emb1, emb2, context=None):
    print("FHE Cosine Similarity Computation")
    
    # Encrypt embeddings
    enc1 = encrypt_embedding(emb1, context)
    enc2 = encrypt_embedding(emb2, context)
    
    # Compute encrypted cosine similarity components
    dot_product_enc, norm1_sq_enc, norm2_sq_enc = encrypted_cosine_similarity(enc1, enc2)
    
    # Decrypt results
    dot_product = decrypt_result(dot_product_enc)
    norm1_sq = decrypt_result(norm1_sq_enc)
    norm2_sq = decrypt_result(norm2_sq_enc)
    
    # Compute cosine similarity
    norm1 = np.sqrt(norm1_sq)
    norm2 = np.sqrt(norm2_sq)
    
    if norm1 == 0 or norm2 == 0:
        similarity = 0.0
    else:
        similarity = dot_product / (norm1 * norm2)
    
    # Clamp to [0, 1]
    similarity = max(0.0, min(1.0, similarity))
    
    print(f"\nCosine Similarity: {similarity:.4f}")
    print("="*60)
    
    return similarity


def test_fhe_encryption():
    """
    Test FHE encryption on two sample embeddings.
    """
    print("\n" + "="*60)
    print("FHE Encryption Test")
    print("="*60)
    
    # Create two sample embeddings (simulating speaker embeddings)
    np.random.seed(42)
    emb1 = np.random.randn(192).astype(np.float64)  # Typical ECAPA-TDNN embedding size
    emb2 = np.random.randn(192).astype(np.float64)
    
    # Normalize embeddings
    emb1 = emb1 / (np.linalg.norm(emb1) + 1e-8)
    emb2 = emb2 / (np.linalg.norm(emb2) + 1e-8)
    
    print(f"\nTest Embeddings:")
    print(f"  Embedding 1 shape: {emb1.shape}")
    print(f"  Embedding 2 shape: {emb2.shape}")
    
    # Compute plaintext cosine similarity for comparison
    plaintext_sim = np.dot(emb1, emb2)
    print(f"\nPlaintext Cosine Similarity: {plaintext_sim:.4f}")
    
    # Create context
    context = create_context()
    
    # Test FHE operations
    print("\n" + "-"*60)
    print("FHE Operations:")
    print("-"*60)
    
    # Encrypt embeddings
    print("\n1. Encrypting Embedding 1:")
    start_time = time.time()
    enc1 = encrypt_embedding(emb1, context)
    enc1_time = time.time() - start_time
    
    print("\n2. Encrypting Embedding 2:")
    start_time = time.time()
    enc2 = encrypt_embedding(emb2, context)
    enc2_time = time.time() - start_time
    
    # Compute encrypted similarity
    print("\n3. Computing Encrypted Cosine Similarity:")
    start_time = time.time()
    dot_product_enc, norm1_sq_enc, norm2_sq_enc = encrypted_cosine_similarity(enc1, enc2)
    compute_time = time.time() - start_time
    
    # Decrypt results
    print("\n4. Decrypting Dot Product:")
    start_time = time.time()
    dot_product = decrypt_result(dot_product_enc)
    decrypt_dot_time = time.time() - start_time
    
    print("\n5. Decrypting Norm 1:")
    start_time = time.time()
    norm1_sq = decrypt_result(norm1_sq_enc)
    decrypt_norm1_time = time.time() - start_time
    
    print("\n6. Decrypting Norm 2:")
    start_time = time.time()
    norm2_sq = decrypt_result(norm2_sq_enc)
    decrypt_norm2_time = time.time() - start_time
    
    # Compute final cosine similarity
    norm1 = np.sqrt(norm1_sq)
    norm2 = np.sqrt(norm2_sq)
    fhe_similarity = dot_product / (norm1 * norm2) if (norm1 > 0 and norm2 > 0) else 0.0
    fhe_similarity = max(0.0, min(1.0, fhe_similarity))
    
    # Print summary
    print("\n" + "="*60)
    print("FHE Test Results Summary")
    print("="*60)
    print(f"Plaintext Similarity: {plaintext_sim:.6f}")
    print(f"FHE Similarity:      {fhe_similarity:.6f}")
    print(f"Difference:          {abs(plaintext_sim - fhe_similarity):.6f}")
    print()
    print("Runtime Summary:")
    print(f"  Encryption 1:     {enc1_time:.4f} seconds")
    print(f"  Encryption 2:     {enc2_time:.4f} seconds")
    print(f"  Encrypted Compute: {compute_time:.4f} seconds")
    print(f"  Decryption (dot):  {decrypt_dot_time:.4f} seconds")
    print(f"  Decryption (norm1): {decrypt_norm1_time:.4f} seconds")
    print(f"  Decryption (norm2): {decrypt_norm2_time:.4f} seconds")
    print(f"  Total Time:        {enc1_time + enc2_time + compute_time + decrypt_dot_time + decrypt_norm1_time + decrypt_norm2_time:.4f} seconds")
    print("="*60)
    
    return {
        'plaintext_similarity': float(plaintext_sim),
        'fhe_similarity': float(fhe_similarity),
        'difference': float(abs(plaintext_sim - fhe_similarity)),
        'encryption_time_1': float(enc1_time),
        'encryption_time_2': float(enc2_time),
        'computation_time': float(compute_time),
        'decryption_time': float(decrypt_dot_time + decrypt_norm1_time + decrypt_norm2_time),
        'total_time': float(enc1_time + enc2_time + compute_time + decrypt_dot_time + decrypt_norm1_time + decrypt_norm2_time)
    }


if __name__ == "__main__":
    # Run test
    test_fhe_encryption()

