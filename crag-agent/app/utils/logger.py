import logging
import sys

logger = logging.getLogger("crag-agent")
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    logger.addHandler(handler)


def get_logger(name: str = "crag-agent") -> logging.Logger:
    return logging.getLogger(name)
