"""
Transformer Model for Deepfake Detection

Architecture:
- 6 × TransformerEncoderLayer(d_model = 256, nhead = 8)
- Positional encoding + LayerNorm
- Mean-pool output → Dense(512) → Dropout(0.2) → Dense(256) → Dropout(0.2) → Dense(2, Softmax)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""
    
    def __init__(self, d_model, max_len=500):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x shape: [batch, seq_len, d_model]
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return x


class TinyTransformer(nn.Module):
    """Transformer for deepfake detection."""
    
    def __init__(self, d_model=256, nhead=8, num_layers=6, input_dim=40, max_seq_len=500):
        super(TinyTransformer, self).__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # LayerNorm
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Mean-pool output → Dense(512) → Dropout(0.2) → Dense(256) → Dropout(0.2) → Dense(2, Softmax)
        self.fc1 = nn.Linear(d_model, 512)
        self.dropout1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.2)
        self.fc3 = nn.Linear(256, 2)
    
    def forward(self, x):
        # x shape: [batch, seq_len, features]
        x = self.input_proj(x) * np.sqrt(self.d_model)  # Scale input
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = self.layer_norm(x)
        
        # Mean pooling over sequence length
        x = x.mean(dim=1)  # [batch, d_model]
        
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return F.softmax(x, dim=1)

