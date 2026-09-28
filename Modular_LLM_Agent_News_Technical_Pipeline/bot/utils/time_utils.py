from datetime import datetime, timedelta, timezone

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def wait_next_bar(interval: str = "1h", sleep_fn=None):
    """
    Blocks until the next bar open by sleeping in one shot.
    Provide a custom sleep_fn in tests.
    """
    now = datetime.now(timezone.utc).replace(microsecond=0)
    if interval == "1h":
        nxt = now.replace(minute=0, second=0) + timedelta(hours=1)
    elif interval == "4h":
        base = now.replace(minute=0, second=0)
        add = (4 - (base.hour % 4)) % 4
        nxt = base + timedelta(hours=add or 4)
    elif interval == "1d":
        nxt = now.replace(hour=0, minute=0, second=0) + timedelta(days=1)
    else:
        nxt = now + timedelta(minutes=60)
    delta = int((nxt - now).total_seconds())
    if sleep_fn:
        sleep_fn(max(5, delta))
    else:
        import time; time.sleep(max(5, delta))
