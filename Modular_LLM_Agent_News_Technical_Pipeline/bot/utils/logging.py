import logging, sys

def get_logger(name: str = "bot") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers: return logger
    logger.setLevel(logging.INFO)
    h = logging.StreamHandler(sys.stdout)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", "%Y-%m-%dT%H:%M:%SZ")
    h.setFormatter(fmt)
    logger.addHandler(h)
    logger.propagate = False
    return logger
