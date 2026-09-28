import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timezone, timedelta

class MT5Client:
    def connect(self) -> None:
        if not mt5.initialize():
            raise RuntimeError(f"MT5 initialize() failed: {mt5.last_error()}")

    def shutdown(self) -> None:
        try: mt5.shutdown()
        except: pass

    def select_symbol(self, symbol: str):
        info = mt5.symbol_info(symbol)
        if info is None or not info.visible:
            if not mt5.symbol_select(symbol, True):
                raise RuntimeError(f"Cannot select symbol {symbol}")

    def get_ohlc(self, symbol: str, interval: str = "1h", days: int = 30) -> pd.DataFrame:
        tf_map = {"1h": mt5.TIMEFRAME_H1, "4h": mt5.TIMEFRAME_H4, "1d": mt5.TIMEFRAME_D1}
        bars_per_day = {"1h": 24, "4h": 6, "1d": 1}
        tf_seconds = {"1h": 3600, "4h": 14400, "1d": 86400}
        if interval not in tf_map: raise ValueError(f"Invalid interval: {interval}")

        self.connect()
        try:
            self.select_symbol(symbol)
            count = days * bars_per_day[interval] + 2
            rates = mt5.copy_rates_from_pos(symbol, tf_map[interval], 0, count)
            if rates is None or len(rates) == 0:
                raise RuntimeError("No data retrieved from MT5.")
        finally:
            self.shutdown()

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.set_index("time").sort_index()
        now_utc = pd.Timestamp.now(tz="UTC")
        last_open = df.index[-1]
        if now_utc < last_open + pd.Timedelta(seconds=tf_seconds[interval]):
            df = df.iloc[:-1]
        df = df.rename(columns=str.capitalize)[["Open","High","Low","Close"]].round(2)
        df["Ticker"] = f"MT5:{symbol}"
        df.attrs["interval"] = interval
        df.attrs["period"] = f"{days}d"
        return df

    def get_open_positions(self, symbol: str):
        return list(mt5.positions_get(symbol=symbol) or [])

    def place_market_order(self, symbol: str, side: str, lots: float, sl: float, tp: float,
                           deviation: int = 50, magic: int = 123456):
        self.connect()
        try:
            self.select_symbol(symbol)
            tick = mt5.symbol_info_tick(symbol)
            if tick is None: raise RuntimeError("No tick data")
            if side == "long":
                price=tick.ask; order_type=mt5.ORDER_TYPE_BUY
            else:
                price=tick.bid; order_type=mt5.ORDER_TYPE_SELL
            req = {
                "action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": float(lots),
                "type": order_type, "price": price, "sl": float(sl), "tp": float(tp),
                "deviation": deviation, "magic": magic, "comment": "auto_trader_openrouter",
                "type_time": mt5.ORDER_TIME_GTC, "type_filling": mt5.ORDER_FILLING_FOK
            }
            res = mt5.order_send(req)
            if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
                raise RuntimeError(f"Order failed: {res}")
            return res
        finally:
            self.shutdown()
