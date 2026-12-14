from abc import ABC, abstractmethod
from collections.abc import Callable

from .candle import ForexCandle


class ForexCandleStream(ABC):
    @abstractmethod
    def subscribe(
        self,
        symbol: str,
        timeframe: str,
        listener: Callable[[ForexCandle], None],
    ) -> None:
        pass

    @abstractmethod
    def disconnect(self) -> None:
        pass
