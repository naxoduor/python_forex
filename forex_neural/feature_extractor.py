import math

from .candle import ForexCandle


class ForexFeatureExtractor:
    FEATURES = 6

    @staticmethod
    def extract(previous: ForexCandle, current: ForexCandle) -> list[float]:
        close = current.close
        close_return = (close - previous.close) / previous.close
        range_value = (current.high - current.low) / close
        body = (current.close - current.open) / close
        upper_wick = (
            current.high - max(current.open, current.close)
        ) / close
        lower_wick = (
            min(current.open, current.close) - current.low
        ) / close
        volume_change = math.log(
            (current.tick_volume + 1.0)
            / (previous.tick_volume + 1.0)
        )

        return [
            close_return * 1000,
            range_value * 1000,
            body * 1000,
            upper_wick * 1000,
            lower_wick * 1000,
            volume_change,
        ]
