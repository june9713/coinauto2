"""
Hybrid CNN-LSTM-Transformer Model
Combines spatial (CNN), temporal (LSTM), and attention (Transformer) mechanisms
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class CNNBlock(nn.Module):
    """CNN block for spatial feature extraction"""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5):
        super(CNNBlock, self).__init__()

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        # x shape: (batch, channels, sequence)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.conv2(x)))
        return x


class LSTMBlock(nn.Module):
    """LSTM block for temporal sequence modeling"""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 2, dropout: float = 0.2):
        super(LSTMBlock, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: (batch, sequence, features)
        lstm_out, (hidden, cell) = self.lstm(x)
        return self.dropout(lstm_out), (hidden, cell)


class TransformerBlock(nn.Module):
    """Transformer block for attention-based sequence modeling"""

    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1
    ):
        super(TransformerBlock, self).__init__()

        self.d_model = d_model

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout)

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        # x shape: (batch, sequence, features)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        return x


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))

        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class HybridModel(nn.Module):
    """
    Hybrid CNN-LSTM-Transformer model for cryptocurrency prediction

    Architecture:
    1. CNN: Extract spatial patterns from technical indicators
    2. LSTM: Model temporal dependencies
    3. Transformer: Capture long-range dependencies with attention
    4. Fusion: Combine outputs from all three branches
    """

    def __init__(
        self,
        input_size: int,
        sequence_length: int,
        output_size: int = 1,
        cnn_channels: list = [64, 128, 256],
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        transformer_heads: int = 8,
        transformer_layers: int = 4,
        transformer_dim: int = 256,
        dropout: float = 0.2
    ):
        super(HybridModel, self).__init__()

        self.input_size = input_size
        self.sequence_length = sequence_length
        self.output_size = output_size

        # CNN branch
        self.cnn_branch = nn.ModuleList()
        in_channels = input_size
        for out_channels in cnn_channels:
            self.cnn_branch.append(CNNBlock(in_channels, out_channels))
            in_channels = out_channels
        self.cnn_final_channels = cnn_channels[-1]

        # LSTM branch
        self.lstm_branch = LSTMBlock(
            input_size=input_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            dropout=dropout
        )

        # Transformer branch
        # Project input to transformer dimension
        self.transformer_projection = nn.Linear(input_size, transformer_dim)
        self.transformer_branch = TransformerBlock(
            d_model=transformer_dim,
            nhead=transformer_heads,
            num_layers=transformer_layers,
            dim_feedforward=transformer_dim * 4,
            dropout=dropout
        )

        # Fusion layer
        fusion_input_size = self.cnn_final_channels + lstm_hidden + transformer_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_size)
        )

    def forward(self, x):
        """
        Forward pass

        Args:
            x: Input tensor of shape (batch, sequence, features)

        Returns:
            Output tensor of shape (batch, output_size)
        """
        batch_size = x.size(0)

        # CNN branch - process spatial patterns
        # Reshape for Conv1d: (batch, features, sequence)
        cnn_input = x.permute(0, 2, 1)
        cnn_out = cnn_input
        for cnn_layer in self.cnn_branch:
            cnn_out = cnn_layer(cnn_out)
        # Global average pooling over sequence dimension
        cnn_out = torch.mean(cnn_out, dim=2)  # (batch, channels)

        # LSTM branch - process temporal sequences
        lstm_out, (hidden, cell) = self.lstm_branch(x)
        # Take the last hidden state
        lstm_out = lstm_out[:, -1, :]  # (batch, hidden)

        # Transformer branch - attention mechanism
        transformer_input = self.transformer_projection(x)
        transformer_out = self.transformer_branch(transformer_input)
        # Take the last output
        transformer_out = transformer_out[:, -1, :]  # (batch, transformer_dim)

        # Fusion - combine all branches
        combined = torch.cat([cnn_out, lstm_out, transformer_out], dim=1)
        output = self.fusion(combined)

        return output

    def get_attention_weights(self, x):
        """Extract attention weights from transformer (for interpretability)"""
        transformer_input = self.transformer_projection(x)
        # Note: Would need to modify TransformerBlock to return attention weights
        return None


class EnsembleHybridModel(nn.Module):
    """Ensemble of multiple hybrid models for better predictions"""

    def __init__(self, models: list, weights: Optional[list] = None):
        super(EnsembleHybridModel, self).__init__()

        self.models = nn.ModuleList(models)

        if weights is None:
            weights = [1.0 / len(models)] * len(models)
        self.weights = torch.tensor(weights)

    def forward(self, x):
        outputs = []
        for model in self.models:
            outputs.append(model(x))

        # Weighted average
        stacked = torch.stack(outputs, dim=0)
        weights = self.weights.to(stacked.device).view(-1, 1, 1)
        ensemble_output = torch.sum(stacked * weights, dim=0)

        return ensemble_output


if __name__ == "__main__":
    # Example usage
    batch_size = 32
    sequence_length = 100
    input_size = 50  # Number of features

    # Create model
    model = HybridModel(
        input_size=input_size,
        sequence_length=sequence_length,
        output_size=1,  # Predict next price movement
        cnn_channels=[64, 128, 256],
        lstm_hidden=128,
        lstm_layers=2,
        transformer_heads=8,
        transformer_layers=4,
        transformer_dim=256
    )

    # Create dummy input
    x = torch.randn(batch_size, sequence_length, input_size)

    # Forward pass
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
