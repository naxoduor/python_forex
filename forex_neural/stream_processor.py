from collections import deque
from threading import Lock

import torch
from torch import nn

from .candle import ForexCandle
from .feature_extractor import ForexFeatureExtractor
from .network import ForexNeuralNetwork


class ForexStreamProcessor:
    SIGNALS = ("SELL", "HOLD", "BUY")

    def __init__(self, network: nn.Module, symbol: str = "EURUSD") -> None:
        self.network = network
        self.symbol = symbol
        self._feature_window: deque[list[float]] = deque(
            maxlen=ForexNeuralNetwork.WINDOW
        )
        self._previous_candle: ForexCandle | None = None
        self._lock = Lock()

    def on_candle(self, candle: ForexCandle) -> None:
        with self._lock:
            if self._previous_candle is None:
                self._previous_candle = candle
                return

            if not candle.timestamp > self._previous_candle.timestamp:
                return

            features = ForexFeatureExtractor.extract(
                self._previous_candle, candle
            )
            self._previous_candle = candle
            self._feature_window.append(features)

            if len(self._feature_window) < ForexNeuralNetwork.WINDOW:
                return

            self._predict(candle)

    def _predict(self, candle: ForexCandle) -> None:
        values = list(self._feature_window)
        # [batch, features, time] to match the Java ND4J input.
        input_tensor = torch.tensor(
            [values],
            dtype=torch.float32,
        ).transpose(1, 2)

        self.network.eval()
        with torch.no_grad():
            outputs = self.network(input_tensor)
            logits = outputs[0, -1] if outputs.ndim == 3 else outputs[0]
            probabilities = torch.softmax(logits, dim=-1)

        prediction = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[prediction].item())
        signal = (
            self.SIGNALS[prediction]
            if 0 <= prediction < len(self.SIGNALS)
            else "UNKNOWN"
        )

        print(
            f"{candle.timestamp} | {self.symbol} | Close: {candle.close:.5f} "
            f"| Signal: {signal} | Confidence: {confidence:.4f}"
        )
