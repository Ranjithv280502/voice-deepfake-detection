"""
Main Pipeline for Voice Deepfake Detection and Privacy-Preserving Authentication

Follows the step-by-step flow:
STEP 1: Dataset & Training (train_deepfake_detector.py)
STEP 2: Speaker Verification (speechbrain/spkrec-ecapa-voxceleb)
STEP 3: Privacy Preservation (DP, FHE, ZKP)
STEP 4: Explainability (SHAP)
STEP 5: Streamlit App (app/streamlit_app.py)
"""

import os
import json
import time
import torch
import numpy as np
from pathlib import Path
from utils.audio_preprocess import load_audio, trim_silence, extract_mfcc, extract_melspec, pad_features
from utils.cpu_config import device
from models.deepfake_model import build_model
from models.speaker_verification import get_embedding, compare_embeddings
from privacy.privacy_controller import get_privacy_metrics


class VoiceAuthenticationPipeline:
    """
    Complete Voice Authentication Pipeline
    
    STEP 1: Deepfake Detection - Classify Real vs Fake
    STEP 2: Speaker Verification - Verify identity using embeddings
    STEP 3: Privacy Preservation - Apply DP, FHE, ZKP
    STEP 4: Explainability - Generate SHAP explanations
    """
    
    def __init__(self, best_model_path='models/best_model.pt', model_type='lstm'):
        """
        Initialize the pipeline.
        
        Args:
            best_model_path (str): Path to best trained model (from STEP 1)
            model_type (str): Model type ('cnn', 'lstm', 'transformer')
        """
        self.best_model_path = best_model_path
        self.model_type = model_type
        self.deepfake_model = None
        self.registered_embedding = None
        self.load_models()
    
    def load_models(self):
        """Load deepfake detection model (from STEP 1 training)."""
        print("="*70)
        print("STEP 1: Loading Deepfake Detection Model")
        print("="*70)
        
        if not os.path.exists(self.best_model_path):
            print(f"⚠ Warning: Best model not found at {self.best_model_path}")
            print("Please train models first: python train_deepfake_detector.py")
            print("Using default LSTM model...")
            self.model_type = 'lstm'
            self.deepfake_model = build_model('lstm', input_dim=40, hidden_dim=128, num_layers=2, dropout=0.2)
        else:
            print(f"Loading best model from {self.best_model_path}...")
            try:
                if self.model_type == 'cnn':
                    self.deepfake_model = build_model('cnn', input_channels=1)
                elif self.model_type == 'lstm':
                    self.deepfake_model = build_model('lstm', input_dim=40, hidden_dim=128, num_layers=2, dropout=0.2)
                elif self.model_type == 'transformer':
                    self.deepfake_model = build_model('transformer', input_dim=40, d_model=256, nhead=8, num_layers=6, max_seq_len=500)
                else:
                    self.model_type = 'lstm'
                    self.deepfake_model = build_model('lstm', input_dim=40, hidden_dim=128, num_layers=2, dropout=0.2)
                
                self.deepfake_model.load_state_dict(torch.load(self.best_model_path, map_location=device))
                self.deepfake_model = self.deepfake_model.to(device)
                self.deepfake_model.eval()
                print(f"✓ {self.model_type.upper()} model loaded successfully")
            except Exception as e:
                print(f"✗ Error loading model: {e}")
                print("Using default LSTM model...")
                self.model_type = 'lstm'
                self.deepfake_model = build_model('lstm', input_dim=40, hidden_dim=128, num_layers=2, dropout=0.2)
        print()
    
    def register_user(self, audio_path):
        """
        Register a user by extracting their speaker embedding.
        Used for STEP 2: Speaker Verification.
        
        Args:
            audio_path (str): Path to user's registration audio file
        """
        print("="*70)
        print("User Registration (for STEP 2: Speaker Verification)")
        print("="*70)
        print(f"Loading registration audio: {audio_path}")
        
        try:
            self.registered_embedding = get_embedding(audio_path)
            print(f"✓ User registered successfully")
            print(f"  Embedding shape: {self.registered_embedding.shape}")
        except Exception as e:
            print(f"✗ Registration failed: {e}")
            self.registered_embedding = None
        print()
    
    def step1_detect_deepfake(self, audio_path):
        """
        STEP 1: Deepfake Detection
        
        Load both real and fake voice clips.
        Extract audio features (MFCCs / Mel-Spectrograms).
        Train model to classify: "Real" → human voice, "Fake" → AI-generated.
        
        Output: Probabilities → Real: 0.89, Fake: 0.11, Result → Real
        
        Goal: Learn how to distinguish synthetic voices from authentic ones.
        
        Args:
            audio_path (str): Path to audio file to test
        
        Returns:
            dict: Detection results with probabilities
        """
        print("="*70)
        print("STEP 1: Deepfake Detection")
        print("="*70)
        print(f"Analyzing: {Path(audio_path).name}")
        print()
        
        try:
            # Load and preprocess audio
            print("  → Loading and preprocessing audio...")
            y = load_audio(audio_path, sr=16000)
            y = trim_silence(y)
            
            # Extract features based on model type
            print("  → Extracting features (MFCC/Mel-spectrogram)...")
            if self.model_type == 'cnn':
                features = extract_melspec(y, sr=16000)
                features = pad_features(features, max_len=500)
                features = torch.FloatTensor(features).unsqueeze(0).unsqueeze(0)  # [1, 1, 128, 500]
            else:
                features = extract_mfcc(y, sr=16000)
                features = pad_features(features, max_len=500)
                features = torch.FloatTensor(features.T).unsqueeze(0)  # [1, 500, 40]
            
            features = features.to(device)
            
            # Get prediction
            print("  → Running model inference...")
            with torch.no_grad():
                outputs = self.deepfake_model(features)
                probs = outputs.cpu().numpy()[0]
                predicted_class = np.argmax(probs)
                confidence = float(probs[predicted_class])
            
            is_real = (predicted_class == 0)
            prob_real = float(probs[0])
            prob_fake = float(probs[1])
            
            print()
            print(f"  Results:")
            print(f"    Probabilities → Real: {prob_real:.2f}, Fake: {prob_fake:.2f}")
            print(f"    Result → {'Real' if is_real else 'Fake'}")
            print(f"    Confidence: {confidence:.2%}")
            
            return {
                'is_real': bool(is_real),
                'confidence': confidence,
                'prob_real': prob_real,
                'prob_fake': prob_fake,
                'predicted_class': int(predicted_class)
            }
            
        except Exception as e:
            print(f"✗ Deepfake detection failed: {e}")
            import traceback
            traceback.print_exc()
            return {
                'is_real': False,
                'confidence': 0.0,
                'prob_real': 0.0,
                'prob_fake': 1.0,
                'predicted_class': 1
            }
    
    def step2_verify_speaker(self, audio_path, threshold=0.75):
        """
        STEP 2: Speaker Verification
        
        Once the clip is labeled as real, check who the person actually is.
        Use pretrained Hugging Face model (speechbrain/spkrec-ecapa-voxceleb)
        to extract speaker embeddings (numerical fingerprints).
        Compare new clip's embedding with stored user embedding using cosine similarity.
        
        Goal: Confirm that the "real" clip actually belongs to the registered speaker.
        This stage needs only real voice samples (registered + test).
        
        Args:
            audio_path (str): Path to audio file to verify
            threshold (float): Similarity threshold (default: 0.75)
        
        Returns:
            dict: Verification results
        """
        print("="*70)
        print("STEP 2: Speaker Verification")
        print("="*70)
        
        if self.registered_embedding is None:
            print("⚠ No registered user. Please register first.")
            return {
                'is_verified': False,
                'similarity': 0.0,
                'threshold': threshold,
                'message': 'No registered user'
            }
        
        try:
            print(f"  → Extracting speaker embedding from: {Path(audio_path).name}")
            test_embedding = get_embedding(audio_path)
            
            print("  → Comparing embeddings using cosine similarity...")
            similarity = compare_embeddings(self.registered_embedding, test_embedding)
            is_verified = similarity >= threshold
            
            print()
            print(f"  Results:")
            print(f"    Similarity Score: {similarity:.3f}")
            print(f"    Threshold: {threshold:.3f}")
            print(f"    Verified: {'✓ YES' if is_verified else '✗ NO'}")
            
            return {
                'is_verified': bool(is_verified),
                'similarity': float(similarity),
                'threshold': threshold
            }
            
        except Exception as e:
            print(f"✗ Speaker verification failed: {e}")
            return {
                'is_verified': False,
                'similarity': 0.0,
                'threshold': threshold,
                'error': str(e)
            }
    
    def step3_apply_privacy(self, test_audio_path):
        """
        STEP 3: Privacy Preservation
        
        Secure all data so no one can misuse it.
        
        Layers:
        - Differential Privacy (DP): Applied during training (optional)
        - Fully Homomorphic Encryption (FHE): Encrypts embeddings during verification
        - Zero-Knowledge Proof (ZKP): Proves identity without revealing embedding
        
        Goal: Make both model training and authentication privacy-preserving.
        Even if system is breached, no raw audio or identifiable biometric info leaks.
        
        Args:
            test_audio_path (str): Path to test audio file
        
        Returns:
            dict: Privacy metrics
        """
        print("="*70)
        print("STEP 3: Privacy Preservation")
        print("="*70)
        
        # Always try to load DP epsilon from training results
        dp_epsilon = None
        privacy_metrics_path = Path("results/privacy_metrics.json")
        if privacy_metrics_path.exists():
            try:
                with open(privacy_metrics_path, 'r') as f:
                    dp_data = json.load(f)
                    dp_epsilon = dp_data.get('final_epsilon')
                    if dp_epsilon is not None:
                        print(f"  → DP: Loaded epsilon (ε) from training: {dp_epsilon:.3f}")
            except Exception as e:
                print(f"  → DP: Could not load training epsilon: {e}")
        
        if self.registered_embedding is None:
            print("  ⚠ No registered user. Demonstrating privacy with test audio only.")
            try:
                # Get test embedding for demonstration
                print("  → Getting test audio embedding for privacy demonstration...")
                test_embedding = get_embedding(test_audio_path)
                
                # Demonstrate FHE and ZKP using test audio (comparing with itself)
                print("  → Applying privacy layers (demo mode):")
                print("     - FHE: Encrypting embeddings for homomorphic comparison")
                print("     - ZKP: Generating zero-knowledge proof")
                
                privacy_results = get_privacy_metrics(
                    emb1=test_embedding,  # Use test embedding for both
                    emb2=test_embedding,  # Comparing with itself (perfect match)
                    embedding=test_embedding,
                    test_embedding=test_embedding
                )
                
                # Set DP epsilon
                privacy_results['differential_privacy_epsilon'] = dp_epsilon
                
                print()
                print("  Privacy Metrics (Demo Mode - no registered user):")
                print(f"    DP Epsilon (ε): {privacy_results.get('differential_privacy_epsilon', 'N/A')}")
                print(f"    FHE Similarity: {privacy_results.get('fhe_similarity', 'N/A')}")
                print(f"    ZKP Verified: {privacy_results.get('zkp_verified', 'N/A')}")
                
                return privacy_results
                
            except Exception as e:
                print(f"  ✗ Privacy demonstration failed: {e}")
                import traceback
                traceback.print_exc()
                return {
                    'differential_privacy_epsilon': dp_epsilon,
                    'fhe_similarity': None,
                    'zkp_verified': None,
                    'message': 'Privacy demo failed - register user for full privacy features',
                    'error': str(e)
                }
        
        try:
            print("  → Getting embeddings for privacy measures...")
            test_embedding = get_embedding(test_audio_path)
            
            print("  → Applying privacy layers:")
            print("     - FHE: Encrypting embeddings for homomorphic comparison")
            print("     - ZKP: Generating zero-knowledge proof")
            
            privacy_results = get_privacy_metrics(
                emb1=self.registered_embedding,
                emb2=test_embedding,
                embedding=self.registered_embedding,
                test_embedding=test_embedding
            )
            
            # Override DP epsilon if we loaded it from training
            if dp_epsilon is not None:
                privacy_results['differential_privacy_epsilon'] = dp_epsilon
            
            print()
            print(f"  Results:")
            
            # Always show all metrics, even if None
            dp_epsilon = privacy_results.get('differential_privacy_epsilon')
            fhe_sim = privacy_results.get('fhe_similarity')
            zkp_ver = privacy_results.get('zkp_verified')
            
            if dp_epsilon is not None:
                print(f"    DP Epsilon (ε): {dp_epsilon:.3f}")
            else:
                print(f"    DP Epsilon (ε): N/A (not applied - requires training)")
            
            if fhe_sim is not None:
                print(f"    FHE Similarity: {fhe_sim:.3f}")
            else:
                print(f"    FHE Similarity: N/A (failed or not computed)")
            
            if zkp_ver is not None:
                print(f"    ZKP Verified: {'✓ YES' if zkp_ver else '✗ NO'}")
            else:
                print(f"    ZKP Verified: N/A (failed or not computed)")
            
            # Ensure all keys are present in return value
            return {
                'differential_privacy_epsilon': dp_epsilon,
                'fhe_similarity': fhe_sim,
                'zkp_verified': zkp_ver
            }
            
        except Exception as e:
            print(f"✗ Privacy measures failed: {e}")
            import traceback
            traceback.print_exc()
            return {
                'differential_privacy_epsilon': None,
                'fhe_similarity': None,
                'zkp_verified': None,
                'error': str(e)
            }
    
    def step4_generate_explanations(self, audio_path):
        """
        STEP 4: Explainability
        
        Apply SHAP to visualize why the model said "fake" or "real".
        Increases trust and helps show model isn't biased toward certain voice characteristics.
        
        Args:
            audio_path (str): Path to audio file to explain
        
        Returns:
            dict: Explanation results
        """
        print("="*70)
        print("STEP 4: Explainability (SHAP)")
        print("="*70)
        
        try:
            from explainability.shap_explainer import load_best_model, get_sample_data, compute_shap_values, plot_shap_waterfall, plot_shap_heatmap
            
            print("  → Loading best model for SHAP...")
            model, model_type = load_best_model(str(self.best_model_path))
            
            print("  → Getting sample data...")
            X_sample, y_sample = get_sample_data()
            
            print("  → Computing SHAP values...")
            shap_values = compute_shap_values(model, X_sample, model_type)
            
            print("  → Generating visualizations...")
            plot_shap_waterfall(shap_values, X_sample, y_sample, model_type)
            plot_shap_heatmap(shap_values, X_sample, y_sample, model_type)
            
            print()
            print("  ✓ SHAP explanations generated")
            print("    Saved to: results/explanations/")
            
            return {
                'shap_generated': True,
                'shap_values_shape': list(shap_values.shape),
                'plots_saved': True
            }
            
        except Exception as e:
            print(f"⚠ SHAP explanation skipped: {e}")
            return {
                'shap_generated': False,
                'error': str(e)
            }
    
    def process_audio(self, audio_path, register_user=False, generate_shap=False):
        """
        Complete pipeline following all steps.
        
        STEP 1: Deepfake Detection
        STEP 2: Speaker Verification (if real)
        STEP 3: Privacy Preservation (if real and verified)
        STEP 4: Explainability (optional)
        
        Args:
            audio_path (str): Path to audio file to process
            register_user (bool): If True, register this audio as the user
            generate_shap (bool): If True, generate SHAP explanations
        
        Returns:
            dict: Complete processing results
        """
        start_time = time.time()
        
        print("\n" + "="*70)
        print("VOICE AUTHENTICATION PIPELINE")
        print("="*70)
        print(f"Processing: {Path(audio_path).name}")
        print()
        
        results = {
            'audio_path': str(audio_path),
            'step1_deepfake_detection': {},
            'step2_speaker_verification': {},
            'step3_privacy_preservation': {},
            'step4_explainability': {},
            'final_decision': '',
            'runtime_seconds': 0.0
        }
        
        # Register user if requested
        if register_user:
            self.register_user(audio_path)
            results['registered'] = True
        
        # STEP 1: Deepfake Detection
        deepfake_result = self.step1_detect_deepfake(audio_path)
        results['step1_deepfake_detection'] = deepfake_result
        
        is_real = deepfake_result['is_real']
        
        # STEP 2: Speaker Verification (only if real)
        if is_real:
            print("\n" + "="*70)
            print("Real Voice Detected - Proceeding to STEP 2")
            print("="*70)
            
            if self.registered_embedding is not None:
                verification_result = self.step2_verify_speaker(audio_path)
                results['step2_speaker_verification'] = verification_result
                
                is_verified = verification_result.get('is_verified', False)
                
                # STEP 3: Privacy Preservation (only if verified)
                if is_verified:
                    print("\n" + "="*70)
                    print("Speaker Verified - Proceeding to STEP 3")
                    print("="*70)
                    
                    privacy_result = self.step3_apply_privacy(audio_path)
                    results['step3_privacy_preservation'] = privacy_result
                else:
                    # Still show DP epsilon even if verification failed
                    dp_epsilon = None
                    privacy_metrics_path = Path("results/privacy_metrics.json")
                    if privacy_metrics_path.exists():
                        try:
                            with open(privacy_metrics_path, 'r') as f:
                                dp_data = json.load(f)
                                dp_epsilon = dp_data.get('final_epsilon')
                        except Exception as e:
                            pass
                    
                    results['step3_privacy_preservation'] = {
                        'differential_privacy_epsilon': dp_epsilon,
                        'fhe_similarity': None,
                        'zkp_verified': None,
                        'message': 'Speaker verification failed - only showing DP epsilon (training metric)'
                    }
            else:
                results['step2_speaker_verification'] = {
                    'message': 'No registered user - skipping verification'
                }
                # Privacy demo will be handled by step3_apply_privacy
                privacy_result = self.step3_apply_privacy(audio_path)
                results['step3_privacy_preservation'] = privacy_result
        else:
            results['step2_speaker_verification'] = {
                'message': 'Fake voice detected - skipping verification'
            }
            # Still show DP epsilon even for fake voices (it's a training metric)
            dp_epsilon = None
            privacy_metrics_path = Path("results/privacy_metrics.json")
            if privacy_metrics_path.exists():
                try:
                    with open(privacy_metrics_path, 'r') as f:
                        dp_data = json.load(f)
                        dp_epsilon = dp_data.get('final_epsilon')
                except Exception as e:
                    pass
            
            results['step3_privacy_preservation'] = {
                'differential_privacy_epsilon': dp_epsilon,
                'fhe_similarity': None,
                'zkp_verified': None,
                'message': 'Fake voice detected - only showing DP epsilon (training metric)'
            }
        
        # STEP 4: Explainability (optional)
        if generate_shap:
            print("\n" + "="*70)
            print("Generating STEP 4: Explainability")
            print("="*70)
            
            shap_result = self.step4_generate_explanations(audio_path)
            results['step4_explainability'] = shap_result
        
        # Final decision
        if not is_real:
            results['final_decision'] = "❌ Fake voice — Access denied."
        elif self.registered_embedding is None:
            results['final_decision'] = "✅ Real voice — No registered user for comparison."
        elif results['step2_speaker_verification'].get('is_verified', False):
            results['final_decision'] = "✅ Real voice — User authenticated securely."
        else:
            results['final_decision'] = "❌ Real voice — Speaker verification failed. Access denied."
        
        # Calculate runtime
        runtime = time.time() - start_time
        results['runtime_seconds'] = float(runtime)
        
        # Print final decision
        print("\n" + "="*70)
        print("FINAL DECISION")
        print("="*70)
        print(results['final_decision'])
        print(f"\nRuntime: {runtime:.2f} seconds")
        print("="*70)
        
        return results


def main():
    """Main function to run the pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Voice Deepfake Detection and Authentication Pipeline')
    parser.add_argument('--audio', type=str, help='Path to audio file to process')
    parser.add_argument('--register', type=str, help='Path to audio file for user registration')
    parser.add_argument('--model', type=str, default='models/best_model.pt', help='Path to best model')
    parser.add_argument('--model-type', type=str, default='lstm', choices=['cnn', 'lstm', 'transformer'], 
                       help='Model type')
    parser.add_argument('--shap', action='store_true', help='Generate SHAP explanations')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = VoiceAuthenticationPipeline(
        best_model_path=args.model,
        model_type=args.model_type
    )
    
    # Register user if provided
    if args.register:
        pipeline.register_user(args.register)
    
    # Process audio file
    if args.audio:
        results = pipeline.process_audio(args.audio, generate_shap=args.shap)
        
        # Save results
        os.makedirs('results', exist_ok=True)
        results_file = 'results/pipeline_results.json'
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to {results_file}")
    else:
        print("Error: Please provide --audio file to process")
        print("Usage: python main_pipeline.py --audio <file> [--register <file>] [--shap]")


if __name__ == "__main__":
    main()
