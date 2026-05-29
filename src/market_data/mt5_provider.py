import os
from datetime import datetime
from typing import List

import pandas as pd

from src.market_data.base import MarketDataProvider
from src.market_data.schemas import NormalizedCandle


MT5_TIMEFRAMES = {
    "1m": "TIMEFRAME_M1",
    "5m": "TIMEFRAME_M5",
    "15m": "TIMEFRAME_M15",
    "30m": "TIMEFRAME_M30",
    "1h": "TIMEFRAME_H1",
    "4h": "TIMEFRAME_H4",
    "1d": "TIMEFRAME_D1",
}


class MT5Provider(MarketDataProvider):
    def __init__(
        self,
        terminal_path: str | None = None,
        login: int | None = None,
        password: str | None = None,
        server: str | None = None,
        use_closed_candles: bool | None = None,
    ):
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise RuntimeError(
                "MetaTrader5 package is not installed. Install it only in a "
                "broker-enabled runtime, or use CSVReplayProvider for replay."
            ) from exc

        self.mt5 = mt5
        self.terminal_path = terminal_path or os.getenv("XAU_MT5_TERMINAL_PATH") or None
        self.login = login or _env_int("XAU_MT5_LOGIN")
        self.password = password or os.getenv("XAU_MT5_PASSWORD") or None
        self.server = server or os.getenv("XAU_MT5_SERVER") or None
        self.use_closed_candles = (
            use_closed_candles
            if use_closed_candles is not None
            else _env_bool("XAU_MT5_USE_CLOSED_CANDLES", default=True)
        )

        init_kwargs = {}
        if self.terminal_path:
            init_kwargs["path"] = self.terminal_path

        if not self.mt5.initialize(**init_kwargs):
            raise RuntimeError(f"MT5 initialize failed: {self.mt5.last_error()}")

        if self.login is not None:
            login_kwargs = {"login": self.login}
            if self.password:
                login_kwargs["password"] = self.password
            if self.server:
                login_kwargs["server"] = self.server
            if not self.mt5.login(**login_kwargs):
                raise RuntimeError(f"MT5 login failed: {self.mt5.last_error()}")

    def fetch_historical_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> List[NormalizedCandle]:
        self._ensure_symbol(symbol)
        tf = self._timeframe(timeframe)
        start_pos = 1 if self.use_closed_candles else 0
        rates = self.mt5.copy_rates_from_pos(symbol, tf, start_pos, limit)
        return self._rates_to_candles(rates, symbol, timeframe)

    def fetch_candles_between(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> List[NormalizedCandle]:
        self._ensure_symbol(symbol)
        tf = self._timeframe(timeframe)
        rates = self.mt5.copy_rates_range(symbol, tf, start, end)
        return self._rates_to_candles(rates, symbol, timeframe)

    def latest_candle(self, symbol: str, timeframe: str) -> NormalizedCandle:
        candles = self.fetch_historical_candles(symbol, timeframe, limit=1)
        if not candles:
            raise ValueError(f"No MT5 candles returned for {symbol} {timeframe}")
        return candles[-1]

    def _timeframe(self, timeframe: str):
        if timeframe not in MT5_TIMEFRAMES:
            raise ValueError(f"Unsupported MT5 timeframe: {timeframe}")
        return getattr(self.mt5, MT5_TIMEFRAMES[timeframe])

    def _ensure_symbol(self, symbol: str) -> None:
        info = self.mt5.symbol_info(symbol)
        if info is None:
            raise ValueError(
                f"MT5 symbol not found: {symbol}. Check broker symbol naming, "
                "for example XAUUSD, XAUUSDm, GOLD, or XAUUSD.a."
            )
        if not info.visible and not self.mt5.symbol_select(symbol, True):
            raise RuntimeError(f"MT5 symbol_select failed for {symbol}: {self.mt5.last_error()}")

    def status(self, symbol: str, timeframe: str) -> dict:
        account = self.mt5.account_info()
        terminal = self.mt5.terminal_info()
        latest = self.latest_candle(symbol, timeframe)
        return {
            "connected": True,
            "authorized": account is not None,
            "login": getattr(account, "login", None) if account else None,
            "server": getattr(account, "server", None) if account else self.server,
            "terminal_connected": getattr(terminal, "connected", None) if terminal else None,
            "terminal_path": getattr(terminal, "path", None) if terminal else self.terminal_path,
            "use_closed_candles": self.use_closed_candles,
            "latest_candle": latest.model_dump(mode="json"),
        }

    @staticmethod
    def _rates_to_candles(rates, symbol: str, timeframe: str) -> List[NormalizedCandle]:
        if rates is None:
            return []

        df = pd.DataFrame(rates)
        if df.empty:
            return []

        df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
        volume_col = "tick_volume" if "tick_volume" in df.columns else "real_volume"

        return [
            NormalizedCandle(
                timestamp=row["timestamp"].to_pydatetime(),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row.get(volume_col, 0.0)),
                symbol=symbol,
                timeframe=timeframe,
                source="mt5",
            )
            for _, row in df.iterrows()
        ]


def _env_int(name: str) -> int | None:
    value = os.getenv(name)
    if not value:
        return None
    return int(value)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
