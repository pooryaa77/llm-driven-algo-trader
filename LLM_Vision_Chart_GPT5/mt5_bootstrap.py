# mt5_bootstrap.py
import os, time, subprocess, platform
import MetaTrader5 as mt5

def _exists(p: str) -> bool:
    try:
        return bool(p) and os.path.exists(p)
    except Exception:
        return False

def mt5_bootstrap(symbol: str,
                  attempts: int = 4,
                  wait_sec: float = 2.5,
                  force_path: str | None = None,
                  allow_fallback_attach: bool = True) -> None:
    """
    Bind this process to a specific MT5 terminal.

    Priority:
      1) force_path (argument)
      2) MT5_PATH env var
      3) (optional) fallback attach without path to the active terminal

    Env (optional): MT5_LOGIN, MT5_PASSWORD, MT5_SERVER
    """

    path      = force_path or os.getenv("MT5_PATH")
    login_str = os.getenv("MT5_LOGIN")
    password  = os.getenv("MT5_PASSWORD")
    server    = os.getenv("MT5_SERVER")

    # Validate path if provided
    if path and not _exists(path):
        raise RuntimeError(f"MT5_PATH points to a non-existent file: {path}")

    def _initialize(use_path: bool) -> tuple[bool, tuple[int, str] | None]:
        kwargs = {}
        if use_path and path:
            kwargs["path"] = path
        if login_str: kwargs["login"] = int(login_str)
        if password:  kwargs["password"] = password
        if server:    kwargs["server"] = server
        ok = mt5.initialize(**kwargs)
        return ok, (None if ok else mt5.last_error())

    # Auto-start (harmless if already running)
    if path:
        try:
            subprocess.Popen([path, "/portable"],
                             close_fds=(platform.system() != "Windows"))
            time.sleep(1.0)
        except Exception:
            pass

    last_err = None

    # 1) Try with the provided path
    for i in range(1, attempts + 1):
        ok, err = _initialize(use_path=True)
        if ok:
            acc = mt5.account_info()
            if acc:
                print(f"[info] MT5 connected (with path): login={acc.login} server={acc.server} path={path}")
            else:
                print(f"[warn] MT5 connected (with path) but no account_info; using active session. path={path}")
            sym = mt5.symbol_info(symbol)
            if sym is None or not sym.visible:
                if not mt5.symbol_select(symbol, True):
                    raise RuntimeError(f"Failed to select symbol {symbol}")
            return
        last_err = err
        print(f"[warn] mt5.initialize attempt {i}/{attempts} failed: {err} path={path}")
        try:
            mt5.shutdown()
        except Exception:
            pass
        time.sleep(wait_sec)

    # 2) Optional fallback: try without path (attach to whichever terminal is active)
    if allow_fallback_attach:
        print("[info] Falling back to mt5.initialize() without a path…")
        for i in range(1, 3):
            ok, err = _initialize(use_path=False)
            if ok:
                acc = mt5.account_info()
                if acc:
                    print(f"[info] MT5 connected (fallback attach): login={acc.login} server={acc.server}")
                else:
                    print(f"[warn] MT5 connected (fallback attach) but no account_info; using active session.")
                sym = mt5.symbol_info(symbol)
                if sym is None or not sym.visible:
                    if not mt5.symbol_select(symbol, True):
                        raise RuntimeError(f"Failed to select symbol {symbol}")
                return
            last_err = err
            print(f"[warn] fallback initialize attempt {i}/2 failed: {err}")
            try:
                mt5.shutdown()
            except Exception:
                pass
            time.sleep(wait_sec)

    raise RuntimeError(f"mt5.initialize failed after retries. Last error: {last_err} (path={path})")
