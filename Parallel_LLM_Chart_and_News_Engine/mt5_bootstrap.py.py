# mt5_bootstrap.py
import os
import MetaTrader5 as mt5

def mt5_bootstrap(symbol: str) -> None:
    """
    Bind this Python process to a specific MT5 terminal (and optionally log in).
    Set these per-process env vars BEFORE running each script:

      MT5_PATH       -> e.g. C:\MT5_B\terminal64.exe  (or ...\MT5_A\terminal64.exe)
      MT5_LOGIN      -> 12345678   (optional if terminal already logged in)
      MT5_PASSWORD   -> your-pass  (optional if terminal already logged in)
      MT5_SERVER     -> Broker-ServerName (optional if terminal already logged in)
    """
    kwargs = {}
    path      = os.getenv("MT5_PATH")
    login_str = os.getenv("MT5_LOGIN")
    password  = os.getenv("MT5_PASSWORD")
    server    = os.getenv("MT5_SERVER")

    if path:      kwargs["path"] = path
    if login_str: kwargs["login"] = int(login_str)
    if password:  kwargs["password"] = password
    if server:    kwargs["server"] = server

    if not mt5.initialize(**kwargs):
        raise RuntimeError(f"mt5.initialize failed: {mt5.last_error()} (path={path})")

    acc = mt5.account_info()
    if acc:
        print(f"[info] MT5 connected: login={acc.login} server={acc.server}")
    else:
        print("[warn] MT5: using the terminal’s active session (no explicit login via Python).")

    sym = mt5.symbol_info(symbol)
    if sym is None or not sym.visible:
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"Failed to select symbol {symbol}")
