from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class ForexCandle:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    tick_volume: float
