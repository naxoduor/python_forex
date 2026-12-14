import torch
from torch import Tensor, nn


class ForexNeuralNetwork(nn.Module):
    FEATURES = 6
    WINDOW = 60

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(123)
        self.lstm1 = nn.LSTM(
            input_size=self.FEATURES,
            hidden_size=64,
            batch_first=True,
        )
        self.lstm2 = nn.LSTM(
            input_size=64,
            hidden_size=32,
            batch_first=True,
        )
        self.output = nn.Linear(32, 3)

    def forward(self, inputs: Tensor) -> Tensor:
        # Accept [batch, features, time] to match the Java/ND4J layout.
        sequence = inputs.transpose(1, 2)
        sequence, _ = self.lstm1(sequence)
        sequence, _ = self.lstm2(sequence)
        return torch.softmax(self.output(sequence), dim=-1)

    def get_network(self) -> "ForexNeuralNetwork":
        return self
