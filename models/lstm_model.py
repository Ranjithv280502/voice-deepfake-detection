"""
Bi-LSTM Model for Deepfake Detection

Architecture:
- Input: MFCC sequence
- Two Bi-LSTM layers (hidden = 128, dropout = 0.2)
- Last hidden state → Dense(64) → Dense(2, Softmax)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BiLSTM(nn.Module):
    """Bi-LSTM for deepfake detection using MFCC sequences."""
    def __init__(self, input_dim=40, hidden_dim=128, num_layers=2, dropout=0.2):
        super(BiLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc1 = nn.Linear(hidden_dim * 2, 64)  # *2 for bidirectional
        self.fc2 = nn.Linear(64, 2)
    
    def forward(self, x):
        lstm_out, (hidden, cell) = self.lstm(x)
 
        last_hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        
        x = F.relu(self.fc1(last_hidden))
        x = self.fc2(x)
        return F.softmax(x, dim=1)

