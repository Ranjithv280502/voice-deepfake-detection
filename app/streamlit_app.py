"""
STEP 5: Streamlit App

Interactive web interface that packages everything:
- Upload a voice clip
- System runs: STEP 1 (Detection) → STEP 2 (Verification) → STEP 3 (Privacy) → STEP 4 (Explainability)
- Shows visual outputs + privacy report

CPU-only implementation with support for audio upload/recording.
"""

import streamlit as st
import os
import sys
import json
import numpy as np
import librosa
import matplotlib.pyplot as plt
from pathlib import Path
import tempfile

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from main_pipeline import VoiceAuthenticationPipeline
from utils.audio_preprocess import visualize_waveform, load_audio
try:
    from explainability.shap_explainer import load_best_model, get_sample_data, compute_shap_values, plot_shap_waterfall
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


# Page configuration
st.set_page_config(
    page_title="Voice Deepfake & Privacy-Preserving Auth Demo",
    page_icon="🎤",
    layout="wide"
)

# Title
st.title("🎤 Voice Deepfake Detection & Privacy-Preserving Auth Demo")
st.markdown("---")

# Initialize session state
if 'pipeline' not in st.session_state:
    st.session_state.pipeline = None
if 'registered_user' not in st.session_state:
    st.session_state.registered_user = None
if 'results' not in st.session_state:
    st.session_state.results = None

# Sidebar for configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Model selection
    model_path = st.text_input("Model Path", value="models/best_model.pt")
    model_type = st.selectbox("Model Type", ["lstm", "cnn", "transformer"], index=0)
    
    # Speaker verification threshold
    verification_threshold = st.slider("Verification Threshold", 0.0, 1.0, 0.75, 0.05)
    
    # Initialize pipeline button
    if st.button("Initialize Pipeline"):
        with st.spinner("Loading models..."):
            try:
                st.session_state.pipeline = VoiceAuthenticationPipeline(
                    best_model_path=model_path,
                    model_type=model_type
                )
                st.success("Pipeline initialized successfully!")
            except Exception as e:
                st.error(f"Error initializing pipeline: {e}")

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📁 Audio Input")
    
    # Audio upload/record options
    input_method = st.radio(
        "Choose input method:",
        ["Upload Audio File", "Record Audio"],
        horizontal=True
    )
    
    audio_file = None
    audio_bytes = None
    audio_uploaded_file = None
    
    # Initialize tmp_audio_path in session state if not exists
    if 'tmp_audio_path' not in st.session_state:
        st.session_state.tmp_audio_path = None
    
    if input_method == "Upload Audio File":
        uploaded_file = st.file_uploader(
            "Upload audio file",
            type=['wav', 'mp3', 'flac', 'm4a'],
            help="Upload an audio file to analyze",
            key="audio_uploader"
        )
        if uploaded_file is not None:
            audio_bytes = uploaded_file.read()
            audio_file = uploaded_file.name
            audio_uploaded_file = uploaded_file
            
            # Save to temp file immediately
            if hasattr(audio_bytes, 'read'):
                audio_bytes = audio_bytes.read()
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                tmp_file.write(audio_bytes)
                st.session_state.tmp_audio_path = tmp_file.name
    else:
        # Audio recording - st.audio_input returns UploadedFile object
        audio_uploaded_file = st.audio_input("Record audio", key="audio_recorder")
        if audio_uploaded_file is not None:
            audio_bytes = audio_uploaded_file.read()
            audio_file = "recorded_audio.wav"
            
            # Save to temp file immediately
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                tmp_file.write(audio_bytes)
                st.session_state.tmp_audio_path = tmp_file.name
    
    # User registration section
    st.subheader("👤 User Registration")
    register_audio = st.file_uploader(
        "Register user (upload reference audio)",
        type=['wav', 'mp3', 'flac', 'm4a'],
        help="Upload a reference audio file to register a user"
    )
    
    if register_audio is not None and st.session_state.pipeline is not None:
        if st.button("Register User"):
            with st.spinner("Registering user..."):
                try:
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                        tmp_file.write(register_audio.read())
                        tmp_path = tmp_file.name
                    
                    st.session_state.pipeline.register_user(tmp_path)
                    st.session_state.registered_user = tmp_path
                    st.success("User registered successfully!")
                    
                    # Clean up
                    if os.path.exists(tmp_path):
                        try:
                            os.unlink(tmp_path)
                        except:
                            pass  # Ignore cleanup errors
                except Exception as e:
                    st.error(f"Registration failed: {e}")
                    import traceback
                    st.code(traceback.format_exc())

with col2:
    st.header("📊 Audio Visualization")
    
    if st.session_state.tmp_audio_path is not None and os.path.exists(st.session_state.tmp_audio_path):
        try:
            # Load and visualize audio
            y, sr = librosa.load(st.session_state.tmp_audio_path, sr=16000)
            
            # Create waveform plot
            fig, ax = plt.subplots(figsize=(10, 4))
            time = np.arange(len(y)) / sr
            ax.plot(time, y)
            ax.set_xlabel('Time (seconds)')
            ax.set_ylabel('Amplitude')
            ax.set_title('Audio Waveform')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            
            st.pyplot(fig)
            plt.close(fig)
            
            # Audio info
            duration = len(y) / sr
            st.info(f"**Duration:** {duration:.2f} seconds | **Sample Rate:** {sr} Hz")
            st.success(f"✓ Audio file ready: {os.path.basename(st.session_state.tmp_audio_path)}")
            
        except Exception as e:
            st.error(f"Error loading audio: {e}")
            import traceback
            st.code(traceback.format_exc())
    else:
        st.info("Upload or record an audio file to see visualization")

# Analysis section
st.markdown("---")
st.header("🔍 Analysis")

# Check if ready for analysis
is_ready = (st.session_state.tmp_audio_path is not None and 
           os.path.exists(st.session_state.tmp_audio_path) and 
           st.session_state.pipeline is not None)

if not is_ready:
    if st.session_state.tmp_audio_path is None or not os.path.exists(st.session_state.tmp_audio_path):
        st.warning("⚠️ Please upload or record an audio file first")
    if st.session_state.pipeline is None:
        st.warning("⚠️ Please initialize the pipeline first (click 'Initialize Pipeline' in sidebar)")

if st.button("🚀 Run Analysis", type="primary", disabled=not is_ready):
    with st.spinner("Running analysis... This may take a while (CPU-only)..."):
        try:
            # Verify file exists
            if not os.path.exists(st.session_state.tmp_audio_path):
                st.error(f"Audio file not found: {st.session_state.tmp_audio_path}")
            else:
                # Run pipeline with SHAP (set to False for faster processing, can enable later)
                results = st.session_state.pipeline.process_audio(
                    st.session_state.tmp_audio_path, 
                    generate_shap=False  # Set to True if you want SHAP (slower)
                )
                st.session_state.results = results
                
                st.success("✅ Analysis complete!")
                
                # Don't delete temp file yet - keep it for potential re-analysis
                # It will be cleaned up on next upload/record
                
        except Exception as e:
            st.error(f"❌ Analysis failed: {e}")
            import traceback
            with st.expander("See error details"):
                st.code(traceback.format_exc())

# Display results
if st.session_state.results is not None:
    results = st.session_state.results
    
    st.markdown("---")
    st.header("📋 Results")
    
    # STEP 1: Deepfake Detection
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("STEP 1: 🎯 Deepfake Detection")
        step1 = results.get('step1_deepfake_detection', {})
        is_real = step1.get('is_real', False)
        confidence = step1.get('confidence', 0.0)
        prob_real = step1.get('prob_real', 0.0)
        prob_fake = step1.get('prob_fake', 0.0)
        
        if is_real:
            st.success(f"✅ **Real voice detected**")
        else:
            st.error(f"❌ **Fake voice detected**")
        
        st.write(f"Probabilities → Real: {prob_real:.2f}, Fake: {prob_fake:.2f}")
        st.write(f"Result → {'Real' if is_real else 'Fake'}")
        st.progress(confidence)
    
    with col2:
        st.metric("Confidence", f"{confidence:.2%}")
        st.metric("Runtime", f"{results.get('runtime_seconds', 0):.2f}s")
    
    # STEP 2: Speaker Verification
    step2 = results.get('step2_speaker_verification', {})
    if step2.get('is_verified') is not None or step2.get('message'):
        st.subheader("STEP 2: 🔐 Speaker Verification")
        
        if step2.get('message'):
            st.info(step2['message'])
        else:
            is_verified = step2.get('is_verified', False)
            similarity = step2.get('similarity', 0.0)
            
            if is_verified:
                st.success(f"✅ **User authenticated** (Similarity: {similarity:.2%})")
            else:
                st.warning(f"⚠️ **Verification failed** (Similarity: {similarity:.2%})")
            
            st.progress(similarity)
    
    # STEP 3: Privacy Preservation
    st.subheader("STEP 3: 🔒 Privacy Preservation")
    privacy_metrics = results.get('step3_privacy_preservation', {})
    
    if privacy_metrics:
        # Display metrics in a user-friendly format
        col1, col2, col3 = st.columns(3)
        
        with col1:
            dp_epsilon = privacy_metrics.get('differential_privacy_epsilon')
            if dp_epsilon is not None:
                st.metric("DP ε (Epsilon)", f"{dp_epsilon:.3f}")
                st.caption("Lower = more private")
            else:
                st.metric("DP ε (Epsilon)", "N/A")
                st.caption("Not available")
        
        with col2:
            fhe_sim = privacy_metrics.get('fhe_similarity')
            if fhe_sim is not None:
                st.metric("FHE Similarity", f"{fhe_sim:.3f}")
                st.caption("Encrypted comparison")
            else:
                st.metric("FHE Similarity", "N/A")
                st.caption("Not available")
        
        with col3:
            zkp_verified = privacy_metrics.get('zkp_verified')
            if zkp_verified is not None:
                status = "✓ Verified" if zkp_verified else "✗ Failed"
                st.metric("ZKP Proof", status)
                st.caption("Zero-knowledge proof")
            else:
                st.metric("ZKP Proof", "N/A")
                st.caption("Not available")
        
        # Show message if available
        if privacy_metrics.get('message'):
            st.info(privacy_metrics['message'])
        
        # Show full JSON in expander
        with st.expander("View Full Privacy Metrics (JSON)"):
            st.json(privacy_metrics)
        
        # Create metrics cards
        col1, col2, col3 = st.columns(3)
        
        with col1:
            dp_epsilon = privacy_metrics.get('differential_privacy_epsilon')
            if dp_epsilon is not None:
                st.metric("DP ε", f"{dp_epsilon:.4f}")
            else:
                st.metric("DP ε", "N/A")
        
        with col2:
            fhe_sim = privacy_metrics.get('fhe_similarity')
            if fhe_sim is not None:
                st.metric("FHE Similarity", f"{fhe_sim:.2%}")
            else:
                st.metric("FHE Similarity", "N/A")
        
        with col3:
            zkp_verified = privacy_metrics.get('zkp_verified')
            if zkp_verified is not None:
                status = "✅ Verified" if zkp_verified else "❌ Failed"
                st.metric("ZKP Proof", status)
            else:
                st.metric("ZKP Proof", "N/A")
    else:
        st.info("Privacy metrics not available for this analysis")
    
    # STEP 4: Explainability
    st.subheader("STEP 4: 📈 Explainability (SHAP)")
    
    step4 = results.get('step4_explainability', {})
    if step4.get('shap_generated'):
        st.success("✅ SHAP explanations generated")
        st.info("Check results/explanations/ for visualization plots")
    elif step4.get('error'):
        st.warning(f"⚠️ SHAP generation skipped: {step4['error']}")
    else:
        st.info("SHAP explanations not generated. Enable with --shap flag or in pipeline.")
    
    if not SHAP_AVAILABLE:
        st.info("SHAP explainability module not available")
    elif st.button("Generate SHAP Plot", disabled=(not is_real)):
        if is_real:
            with st.spinner("Generating SHAP explanation... This may take a while..."):
                try:
                    # Load best model for SHAP
                    model, model_type = load_best_model('models/best_model.pt', model_type='lstm')
                    
                    # Get sample data
                    real_samples, fake_samples, background_samples, _, _ = get_sample_data(
                        data_dir='data',
                        n_real=1,
                        n_fake=1,
                        n_background=5,
                        max_len=500
                    )
                    
                    if len(real_samples) > 0:
                        # Compute SHAP values
                        shap_values, _ = compute_shap_values(
                            model, 
                            model_type, 
                            [real_samples[0]], 
                            background_samples[:5]
                        )
                        
                        # Handle different SHAP values formats
                        if isinstance(shap_values, list):
                            shap_values = shap_values[0]
                        
                        # Create SHAP plot
                        fig, ax = plt.subplots(figsize=(10, 6))
                        
                        # Simple bar plot of SHAP values (flattened)
                        if len(shap_values.shape) > 1:
                            shap_flat = shap_values.flatten()[:50]  # Limit to 50 features for display
                        else:
                            shap_flat = shap_values[:50]
                        
                        ax.barh(range(len(shap_flat)), shap_flat)
                        ax.set_xlabel('SHAP Value')
                        ax.set_ylabel('Feature Index')
                        ax.set_title('SHAP Feature Importance')
                        ax.grid(True, alpha=0.3)
                        plt.tight_layout()
                        
                        st.pyplot(fig)
                        plt.close(fig)
                    else:
                        st.warning("Could not generate SHAP plot: insufficient sample data")
                        
                except Exception as e:
                    st.error(f"SHAP plot generation failed: {e}")
                    import traceback
                    st.code(traceback.format_exc())
        else:
            st.info("SHAP explanation only available for real voice samples")
    
    # Final decision
    st.markdown("---")
    st.header("🎯 Final Decision")
    
    final_decision = results.get('final_decision', 'No decision available')
    
    if '✅' in final_decision:
        st.success(f"### {final_decision}")
    elif '❌' in final_decision:
        st.error(f"### {final_decision}")
    else:
        st.info(f"### {final_decision}")
    
    # Download results
    st.markdown("---")
    st.subheader("💾 Download Results")
    
    results_json = json.dumps(results, indent=2)
    st.download_button(
        label="Download Results (JSON)",
        data=results_json,
        file_name="analysis_results.json",
        mime="application/json"
    )

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        <p>Voice Deepfake Detection & Privacy-Preserving Authentication System</p>
        <p>CPU-only implementation | Uses ALL available data</p>
        <p>STEP 1: Detection → STEP 2: Verification → STEP 3: Privacy → STEP 4: Explainability</p>
    </div>
    """,
    unsafe_allow_html=True
)

