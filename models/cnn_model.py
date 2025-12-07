"""
CNN Model for Deepfake Detection

Architecture:
- Conv2D(1→64, 3×3) → ReLU → MaxPool(2×2)
- Conv2D(64→128, 3×3) → ReLU → MaxPool(2×2)
- Conv2D(128→256, 3×3) → ReLU → MaxPool(2×2)
- Conv2D(256→512, 3×3) → ReLU → MaxPool(2×2)
- Flatten → Dense(512) → Dropout(0.3) → Dense(256) → Dropout(0.3) → Dense(2, Softmax)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    """CNN for deepfake detection using spectrogram features."""
    
    def __init__(self, input_channels=1):
        super(SmallCNN, self).__init__()
        # Conv2D(1→64, 3×3) → ReLU → MaxPool(2×2)
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        # Conv2D(64→128, 3×3) → ReLU → MaxPool(2×2)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # Conv2D(128→256, 3×3) → ReLU → MaxPool(2×2)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # Conv2D(256→512, 3×3) → ReLU → MaxPool(2×2)
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.pool4 = nn.MaxPool2d(2, 2)
        
        # Adaptive pooling to handle variable input sizes
        self.adaptive_pool = nn.AdaptiveAvgPool2d((8, 8))
        
        # Flatten → Dense(512) → Dropout(0.3) → Dense(256) → Dropout(0.3) → Dense(2, Softmax)
        self.fc1 = nn.Linear(512 * 8 * 8, 512)
        self.dropout1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(256, 2)
    
    def forward(self, x):
        # x shape: [batch, channels, height, width]
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        x = self.pool4(F.relu(self.conv4(x)))
        x = self.adaptive_pool(x)  # Ensure fixed size
        x = x.view(x.size(0), -1)  # Flatten
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return F.softmax(x, dim=1)

