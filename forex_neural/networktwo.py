
import torch
import torch.nn as nn
import math

from torch import Tensor


class PositionalEncoding(nn.Module):

    def __init__(
        self,
        d_model: int,
        max_len: int = 5000
    ) -> None:

        super().__init__()

        position = torch.arange(
            max_len,
            dtype=torch.float32
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)

        pe[:, 0::2] = torch.sin(position * div_term)

        pe[:, 1::2] = torch.cos(
            position * div_term[:pe[:, 1::2].shape[1]]
        )

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x: Tensor) -> Tensor:

        return x + self.pe[:, :x.size(1), :]


class ForexTransformerNetwork(nn.Module):

    FEATURES = 6
    WINDOW = 60

    def __init__(self) -> None:

        super().__init__()

        torch.manual_seed(123)

        self.d_model = 64

        # Project Forex features into embedding dimensions.
        self.embedding = nn.Linear(
            self.FEATURES,
            self.d_model
        )

        # Positional encoding.
        self.positional_encoding = PositionalEncoding(
            d_model=self.d_model,
            max_len=self.WINDOW
        )

        # Transformer encoder layer.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
            norm_first=True
        )

        # Stack transformer encoder layers.
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        # Final classification layer.
        self.output = nn.Linear(
            self.d_model,
            3
        )

    def forward(self, inputs: Tensor) -> Tensor:

        # Input: [batch, features, time]
        sequence = inputs.transpose(1, 2)

        # [batch, time, 6] -> [batch, time, 64]
        sequence = self.embedding(sequence)

        # Add positional information.
        sequence = self.positional_encoding(sequence)

        # Transformer self-attention.
        sequence = self.transformer(sequence)

        # Select the last candle representation.
        sequence = sequence[:, -1, :]

        # Classification.
        logits = self.output(sequence)

        return torch.softmax(logits, dim=-1)

    def get_network(self) -> "ForexTransformerNetwork":

        return self
