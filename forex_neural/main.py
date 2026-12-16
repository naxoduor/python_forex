import asyncio
import os
from collections.abc import Callable

from dotenv import load_dotenv
from metaapi_cloud_sdk import MetaApi, SynchronizationListener
from metaapi_cloud_sdk.metaapi.models import MetatraderCandle

from .candle import ForexCandle
from .network import ForexNeuralNetwork
from .stream_processor import ForexStreamProcessor
from .training import train_model


def _to_forex_candle(candle: MetatraderCandle) -> ForexCandle:
    return ForexCandle(
        timestamp=candle["time"],
        open=float(candle["open"]),
        high=float(candle["high"]),
        low=float(candle["low"]),
        close=float(candle["close"]),
        tick_volume=float(candle["tickVolume"]),
    )


class _MetaApiCandleListener(SynchronizationListener):
    def __init__(
        self, symbol: str, on_candle: Callable[[ForexCandle], None]
    ) -> None:
        self._symbol = symbol
        self._on_candle = on_candle

    async def on_candles_updated(
        self,
        instance_index: str,
        candles: list[MetatraderCandle],
        equity: float | None = None,
        margin: float | None = None,
        free_margin: float | None = None,
        margin_level: float | None = None,
        account_currency_exchange_rate: float | None = None,
    ) -> None:
        for candle in candles:
            if candle["symbol"] == self._symbol:
                self._on_candle(_to_forex_candle(candle))


async def run_network(model: nn.Module) -> None:
    token = os.environ.get("METAAPI_TOKEN")
    account_id = os.environ.get("METAAPI_ACCOUNT_ID")
    if not token or not account_id:
        raise ValueError(
            "Set METAAPI_TOKEN and METAAPI_ACCOUNT_ID before running."
        )

    symbol = os.environ.get("METAAPI_SYMBOL", "EURUSD")
    timeframe = os.environ.get("METAAPI_TIMEFRAME", "1m")
    processor = ForexStreamProcessor(model, symbol=symbol)
    api = MetaApi(token)
    connection = None

    try:
        account = await api.metatrader_account_api.get_account(account_id)
        if account.state != "DEPLOYED":
            await account.deploy()
        if account.connection_status != "CONNECTED":
            await account.wait_connected()

        historical_candles = await account.get_historical_candles(
            symbol, timeframe, start_time=None, limit=1000
        )
        ordered_candles = sorted(
            (_to_forex_candle(candle) for candle in historical_candles),
            key=lambda candle: candle.timestamp,
        )
        loss = train_model(model, ordered_candles)
        print(
            f"Trained on {len(ordered_candles)} HTTP candles for {symbol}; "
            f"final loss: {loss:.4f}."
        )
        for candle in ordered_candles:
            processor.on_candle(candle)

        connection = account.get_streaming_connection()
        connection.add_synchronization_listener(
            _MetaApiCandleListener(symbol, processor.on_candle)
        )
        await connection.connect()
        await connection.wait_synchronized()
        await connection.subscribe_to_market_data(
            symbol,
            [
                {
                    "type": "candles",
                    "timeframe": timeframe,
                    "intervalInMilliseconds": 10_000,
                }
            ],
        )
        print(f"Streaming {symbol} {timeframe} candles.")

        while True:
            await asyncio.sleep(1)
    finally:
        if connection is not None:
            await connection.close()


def main() -> None:
    load_dotenv()
    asyncio.run(run_network(ForexNeuralNetwork()))


if __name__ == "__main__":
    main()
