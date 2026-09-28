# mt5_bootstrap.py
import os, time, subprocess, platform
import MetaTrader5 as mt5

def mt5_bootstrap(symbol: str, attempts: int = 3, wait_sec: float = 2.0, force_path: str | None = None) -> None:
    """
    Bind this process to a specific MT5 terminal.
    Priority: force_path (if given) > MT5_PATH env > error.

    Optional auto-launch: if terminal isn't running, we try to start it in /portable once.
    """
    path      = force_path or os.getenv("MT5_PATH")
    login_str = os.getenv("MT5_LOGIN")
    password  = os.getenv("MT5_PASSWORD")
    server    = os.getenv("MT5_SERVER")

    if not path:
        raise RuntimeError("MT5_PATH not set and no force_path given. Set MT5_PATH or pass force_path.")

    # Try to auto-start the terminal (helps avoid IPC timeout if not running)
    try:
        subprocess.Popen([path, "/portable"], close_fds=(platform.system() != "Windows"))
        time.sleep(1.0)
    except Exception:
        # ignore; initialize() can still attach
        pass

    kwargs = {"path": path}
    if login_str: kwargs["login"] = int(login_str)
    if password:  kwargs["password"] = password
    if server:    kwargs["server"] = server

    last_err = None
    for i in range(1, attempts + 1):
        if mt5.initialize(**kwargs):
            acc = mt5.account_info()
            if acc:
                print(f"[info] MT5 connected: login={acc.login} server={acc.server} path={path}")
            else:
                print(f"[warn] MT5: using terminal’s active session. path={path}")
            sym = mt5.symbol_info(symbol)
            if sym is None or not sym.visible:
                if not mt5.symbol_select(symbol, True):
                    raise RuntimeError(f"Failed to select symbol {symbol}")
            return
        last_err = mt5.last_error()
        print(f"[warn] mt5.initialize attempt {i}/{attempts} failed: {last_err} path={path}")
        time.sleep(wait_sec)

    raise RuntimeError(f"mt5.initialize failed after {attempts} attempts: {last_err} (path={path})")
