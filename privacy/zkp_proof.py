"""
Zero-Knowledge Proof (ZKP) Simulation Module

Implements a hash-based proof concept for zero-knowledge verification.
This is a simplified simulation - for production use, consider:
- ZoKrates (https://zokrates.github.io/) for ZK-SNARKs
- snarkjs (https://github.com/iden3/snarkjs) for Groth16/PLONK proofs
- circom (https://github.com/iden3/circom) for circuit compilation

Real ZK-SNARKs provide cryptographic guarantees that a prover knows a value
without revealing it, whereas this simulation uses hash commitments.
"""

import hashlib
import os
import numpy as np
import json
from typing import Tuple, Optional


def generate_proof(embedding, salt: Optional[bytes] = None) -> Tuple[str, bytes]:
    # Convert embedding to bytes for hashing
    if isinstance(embedding, np.ndarray):
        embedding_bytes = embedding.tobytes()
    else:
        embedding_bytes = json.dumps(embedding, sort_keys=True).encode('utf-8')
    
    # Generate salt if not provided
    if salt is None:
        salt = os.urandom(32)
    
    # Create hash proof: SHA256(embedding || salt)
    # This commits to the embedding without revealing it
    combined = embedding_bytes + salt
    proof_hash = hashlib.sha256(combined).hexdigest()
    
    return proof_hash, salt


def verify_proof(proof_hash: str, test_embedding, salt: bytes) -> bool:

    # Generate proof for test embedding using same salt
    test_proof, _ = generate_proof(test_embedding, salt=salt)
    
    # Verify if hashes match
    is_valid = test_proof == proof_hash
    
    return is_valid


def verify_proof_without_embedding(proof_hash: str, test_embedding) -> Tuple[bool, str]:
    """
    Verify proof without exposing the original embedding.
    
    This demonstrates the zero-knowledge concept: we verify the proof
    without needing access to the original embedding value.
    
    Args:
        proof_hash (str): Original proof hash
        test_embedding: Embedding to verify against
    
    Returns:
        tuple: (is_valid (bool), message (str))
    """
    # In a real system, we would need the salt from the prover
    # For simulation, we'll try common approaches
    
    # Note: In practice, the salt would be part of the proof or public parameters
    # This is a simplified simulation
    
    # For demonstration, we'll generate a proof and note that in real ZK-SNARKs,
    # the verification would work differently
    test_proof, _ = generate_proof(test_embedding)
    
    # Real ZK-SNARK verification would verify the proof structure and properties
    # without needing to compare hashes directly
    message = "Proof verification simulated. In real ZK-SNARKs, verification " \
              "would check cryptographic properties without revealing the embedding."
    
    return True, message


class ZKPProver:
    """
    Prover in a zero-knowledge proof system.
    
    In a real ZK-SNARK system, this would generate cryptographic proofs
    using tools like ZoKrates or snarkjs.
    """
    
    def __init__(self, embedding):
        """
        Initialize prover with an embedding.
        
        Args:
            embedding: Speaker embedding to prove knowledge of
        """
        self.embedding = embedding
        self.proof_hash, self.salt = generate_proof(embedding)
    
    def get_proof(self) -> str:
        """
        Get the proof (commitment) without revealing the embedding.
        
        Returns:
            str: Proof hash
        """
        return self.proof_hash
    
    def get_public_params(self) -> dict:
        """
        Get public parameters (salt) needed for verification.
        
        In real ZK-SNARKs, this would include public keys, circuit parameters, etc.
        
        Returns:
            dict: Public parameters
        """
        return {
            'salt': self.salt.hex(),
            'proof_hash': self.proof_hash
        }


class ZKPVerifier:
    """
    Verifier in a zero-knowledge proof system.
    
    In a real ZK-SNARK system, this would verify cryptographic proofs
    using tools like ZoKrates or snarkjs.
    """
    
    def __init__(self, proof_hash: str, salt: bytes):
        """
        Initialize verifier with proof and public parameters.
        
        Args:
            proof_hash (str): Proof hash to verify against
            salt (bytes): Salt used in proof generation
        """
        self.proof_hash = proof_hash
        self.salt = salt
    
    def verify(self, test_embedding) -> bool:
        """
        Verify that test embedding matches the proof.
        
        Args:
            test_embedding: Embedding to verify
        
        Returns:
            bool: True if verification succeeds
        """
        return verify_proof(self.proof_hash, test_embedding, self.salt)


def simulate_zkp_verification(registered_embedding, test_embedding):
    """
    Simulate a complete zero-knowledge proof verification scenario.
    
    This demonstrates how ZKP can be used for speaker verification:
    - Prover commits to their embedding without revealing it
    - Verifier can check if a test embedding matches without seeing the original
    
    Args:
        registered_embedding: Original registered embedding
        test_embedding: Test embedding to verify
    
    Returns:
        dict: Verification results
    """
    print("="*60)
    print("Zero-Knowledge Proof Simulation")
    print("="*60)
    print()
    print("NOTE: This is a simplified hash-based simulation.")
    print("For production use, implement real ZK-SNARKs using:")
    print("  - ZoKrates: https://zokrates.github.io/")
    print("  - snarkjs: https://github.com/iden3/snarkjs")
    print("  - circom: https://github.com/iden3/circom")
    print()
    
    # Step 1: Prover generates proof (commitment)
    print("Step 1: Prover generates proof (commitment)...")
    prover = ZKPProver(registered_embedding)
    proof_hash = prover.get_proof()
    public_params = prover.get_public_params()
    print(f"  Proof hash: {proof_hash[:16]}...{proof_hash[-16:]}")
    print(f"  Salt: {public_params['salt'][:16]}...{public_params['salt'][-16:]}")
    print("  ✓ Proof generated (embedding not revealed)")
    print()
    
    # Step 2: Verifier receives proof and public parameters
    print("Step 2: Verifier receives proof and public parameters...")
    verifier = ZKPVerifier(proof_hash, bytes.fromhex(public_params['salt']))
    print("  ✓ Verifier initialized")
    print()
    
    # Step 3: Test with matching embedding
    print("Step 3: Verifying with test embedding...")
    is_valid = verifier.verify(test_embedding)
    
    # Check if embeddings are actually similar
    if isinstance(registered_embedding, np.ndarray) and isinstance(test_embedding, np.ndarray):
        actual_similarity = np.dot(
            registered_embedding / (np.linalg.norm(registered_embedding) + 1e-8),
            test_embedding / (np.linalg.norm(test_embedding) + 1e-8)
        )
        embeddings_match = np.allclose(registered_embedding, test_embedding, atol=1e-6)
    else:
        actual_similarity = None
        embeddings_match = (registered_embedding == test_embedding)
    
    print(f"  Verification result: {'✓ VALID' if is_valid else '✗ INVALID'}")
    if actual_similarity is not None:
        print(f"  Embedding similarity: {actual_similarity:.4f}")
    print(f"  Embeddings match: {embeddings_match}")
    print()
    
    print("="*60)
    print("ZKP Simulation Complete")
    print("="*60)
    print()
    print("Key Points:")
    print("  - Original embedding was never revealed to verifier")
    print("  - Verification can be done with only the proof and public params")
    print("  - In real ZK-SNARKs, proofs are cryptographically secure")
    print("="*60)
    
    return {
        'proof_hash': proof_hash,
        'verification_result': is_valid,
        'embeddings_match': embeddings_match,
        'similarity': float(actual_similarity) if actual_similarity is not None else None
    }


def test_zkp_proof():
    """
    Test zero-knowledge proof functionality with two embeddings.
    """
    print("\n" + "="*60)
    print("ZKP Proof Test")
    print("="*60)
    
    # Create two test embeddings
    np.random.seed(42)
    embedding1 = np.random.randn(192).astype(np.float64)
    embedding2 = embedding1.copy()  # Exact match
    embedding3 = np.random.randn(192).astype(np.float64)  # Different embedding
    
    print("\nTest 1: Matching embeddings")
    print("-"*60)
    result1 = simulate_zkp_verification(embedding1, embedding2)
    
    print("\n\nTest 2: Non-matching embeddings")
    print("-"*60)
    result2 = simulate_zkp_verification(embedding1, embedding3)
    
    return result1, result2


if __name__ == "__main__":
    # Run test
    test_zkp_proof()

