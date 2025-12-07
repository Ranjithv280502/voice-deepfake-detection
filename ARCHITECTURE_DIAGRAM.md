# System Architecture Diagram

## Voice Deepfake Detection & Privacy-Preserving Authentication System

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    SYSTEM ARCHITECTURE OVERVIEW                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                              TRAINING PHASE                                 │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  Real Audio Data          Fake Audio Data                           │    │
│  │  (In-the-Wild Dataset)    (Generated + Dataset)                     │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                              ↓ Feature Extraction                            │
│                         (MFCC / Mel-Spectrogram)                             │
│                              ↓ Model Training                                │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐                                  │
│  │   CNN    │  │   LSTM   │  │Transformer│                                  │
│  │  ~85%    │  │  ~89% ✓  │  │  ~87%    │                                  │
│  └──────────┘  └──────────┘  └──────────┘                                  │
│                              ↓ Best Model Selection                         │
│                    models/best_model.pt (LSTM)                               │
│                              ↓ DP Training (Optional)                       │
│                    Differential Privacy (ε = 1.82)                          │
└─────────────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                           INFERENCE PIPELINE                                 │
└─────────────────────────────────────────────────────────────────────────────┘

┌──────────────┐
│ Audio Input  │  ← User uploads/records audio (WAV/MP3/FLAC)
│  (WAV/MP3)   │
└──────┬───────┘
       │
       ↓
┌──────────────────────────────────────────────────────────────────────────────┐
│                    STEP 1: DEEPFAKE DETECTION                                │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │  Audio Preprocessing                                                 │  │
│  │  • Load Audio → Trim Silence → Extract Features (MFCC)              │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                              ↓                                               │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐                                 │
│  │   CNN    │  │   LSTM   │  │Transformer│                                 │
│  │  Model   │  │  Model   │  │  Model   │                                 │
│  └──────────┘  └──────────┘  └──────────┘                                 │
│                              ↓                                               │
│                    Best Model: LSTM (89% Accuracy)                          │
│                              ↓                                               │
│              Output: {Real: 0.89, Fake: 0.11} + Confidence                  │
└──────────────────────────────────────────────────────────────────────────────┘
       │
       ↓
    ┌───────┐
    │ Real? │  ← Decision Point
    └───┬───┘
        │
    ┌───┴───┐
    │       │
   YES     NO → ┌──────────────┐
    │           │   REJECT     │
    │           │  (Fake Voice)│
    │           └──────────────┘
    ↓
┌──────────────────────────────────────────────────────────────────────────────┐
│                  STEP 2: SPEAKER VERIFICATION                                │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │  SpeechBrain ECAPA-TDNN Model                                        │  │
│  │  (speechbrain/spkrec-ecapa-voxceleb)                                  │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                              ↓                                               │
│                    Extract Speaker Embedding                                 │
│                    (192-dimensional vector)                                  │
│                              ↓                                               │
│              Compare with Registered User Embedding                          │
│                    (Cosine Similarity)                                       │
│                              ↓                                               │
│              Output: Similarity Score (0-1) + Threshold Check                │
└──────────────────────────────────────────────────────────────────────────────┘
       │
       ↓
    ┌──────────┐
    │Verified? │  ← Decision Point
    └────┬─────┘
         │
    ┌────┴────┐
    │         │
   YES       NO → ┌──────────────┐
    │             │   REJECT     │
    │             │ (Not Verified)│
    │             └──────────────┘
    ↓
┌──────────────────────────────────────────────────────────────────────────────┐
│                STEP 3: PRIVACY PRESERVATION                                  │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │  Layer 1: Differential Privacy (DP)                                  │  │
│  │  • Applied during training                                            │  │
│  │  • Epsilon (ε) = 1.82 (high privacy)                                │  │
│  │  • Adds noise to gradients                                            │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │  Layer 2: Fully Homomorphic Encryption (FHE)                        │  │
│  │  • Encrypt embeddings (TenSEAL)                                     │  │
│  │  • Compute similarity on encrypted data                             │  │
│  │  • No decryption needed                                              │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │  Layer 3: Zero-Knowledge Proofs (ZKP)                                │  │
│  │  • Prove identity without revealing embedding                        │  │
│  │  • Cryptographic proof generation                                    │  │
│  │  • Verification without data exposure                                │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                              ↓                                               │
│              Output: {DP ε, FHE Similarity, ZKP Verified}                   │
└──────────────────────────────────────────────────────────────────────────────┘
       │
       ↓
┌──────────────────────────────────────────────────────────────────────────────┐
│                    STEP 4: EXPLAINABILITY (SHAP)                             │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │  SHAP (SHapley Additive exPlanations)                                │  │
│  │  • Kernel Explainer                                                  │  │
│  │  • Feature Importance Analysis                                       │  │
│  │  • Waterfall Plot (per-sample)                                       │  │
│  │  • Heatmap (feature importance)                                       │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                              ↓                                               │
│              Output: SHAP Values + Visualization Plots                       │
└──────────────────────────────────────────────────────────────────────────────┘
       │
       ↓
┌──────────────────────────────────────────────────────────────────────────────┐
│                         AUTHENTICATION RESULT                                │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │  ✓ Verified / ✗ Rejected                                             │  │
│  │  • Deepfake Detection Result                                         │  │
│  │  • Speaker Verification Status                                        │  │
│  │  • Privacy Metrics (DP, FHE, ZKP)                                    │  │
│  │  • SHAP Explanations                                                 │  │
│  │  • Confidence Scores                                                 │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────┘
       │
       ↓
┌──────────────────────────────────────────────────────────────────────────────┐
│                      STREAMLIT WEB INTERFACE                                 │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │  • Audio Upload/Recording                                            │  │
│  │  • Real-time Analysis                                                │  │
│  │  • Step-by-step Results Display                                      │  │
│  │  • Privacy Metrics Dashboard                                         │  │
│  │  • SHAP Visualization Plots                                           │  │
│  │  • Download Results (JSON)                                           │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                            DATA STORAGE                                      │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  • models/best_model.pt          (Trained model weights)            │   │
│  │  • results/model_evaluations.json (Model performance metrics)       │   │
│  │  • results/privacy_metrics.json   (DP epsilon, FHE, ZKP results)     │   │
│  │  • results/epsilon_comparison.json (DP configuration comparison)    │   │
│  │  • results/explanations/           (SHAP plots)                      │   │
│  │  • Registered user embeddings      (Speaker verification)            │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. **Training Phase**
- **Input**: Real audio (In-the-Wild dataset) + Fake audio (generated + dataset)
- **Feature Extraction**: MFCC (40 coefficients) or Mel-Spectrogram
- **Models**: CNN, LSTM, Transformer
- **Selection**: Best model (LSTM, 89% accuracy) saved to `models/best_model.pt`
- **Privacy**: Optional DP training with epsilon optimization

### 2. **STEP 1: Deepfake Detection**
- **Input**: Raw audio file
- **Preprocessing**: Load → Trim silence → Extract MFCC features
- **Model**: Best trained model (LSTM)
- **Output**: Real/Fake classification + confidence scores

### 3. **STEP 2: Speaker Verification**
- **Model**: SpeechBrain ECAPA-TDNN (pretrained)
- **Process**: Extract 192-dim embedding → Compare with registered user
- **Metric**: Cosine similarity (threshold: 0.7)
- **Output**: Verified/Not verified

### 4. **STEP 3: Privacy Preservation**
- **DP**: Training-time privacy (ε = 1.82)
- **FHE**: Runtime encryption for embeddings (TenSEAL)
- **ZKP**: Zero-knowledge identity proofs
- **Output**: Privacy metrics for all three layers

### 5. **STEP 4: Explainability**
- **Tool**: SHAP (Kernel Explainer)
- **Visualizations**: Waterfall plots, heatmaps
- **Output**: Feature importance analysis

### 6. **Streamlit Interface**
- **Features**: Upload, record, visualize, download
- **Real-time**: Complete pipeline execution
- **Display**: All results in interactive dashboard

## Data Flow

```
Audio Input
    ↓
[Preprocessing] → MFCC Features
    ↓
[Deepfake Detection] → Real/Fake Decision
    ↓ (if Real)
[Speaker Verification] → Embedding Comparison
    ↓ (if Verified)
[Privacy Preservation] → DP + FHE + ZKP
    ↓
[Explainability] → SHAP Analysis
    ↓
[Results Display] → Streamlit Dashboard
```

## Key Technologies

- **Deep Learning**: PyTorch, CNN, LSTM, Transformer
- **Speaker Recognition**: SpeechBrain ECAPA-TDNN
- **Privacy**: Opacus (DP), TenSEAL (FHE), Custom ZKP
- **Explainability**: SHAP
- **Interface**: Streamlit
- **Audio Processing**: librosa, torchaudio

## Performance Metrics

- **Detection Accuracy**: 89.27% (LSTM)
- **DP Epsilon**: 1.82 (high privacy)
- **Processing Time**: <30 seconds (CPU-only)
- **Privacy Layers**: 3 (DP, FHE, ZKP)

