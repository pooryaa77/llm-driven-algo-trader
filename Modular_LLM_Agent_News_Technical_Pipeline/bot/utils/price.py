def snap(price: float, tick_size: float = 0.01) -> float:
    steps = round(float(price) / tick_size)
    return round(steps * tick_size, 2)

def rr(entry: float, sl: float, tp: float) -> float:
    risk = abs(entry - sl)
    reward = abs(tp - entry)
    return (reward / risk) if risk > 0 else 0.0
