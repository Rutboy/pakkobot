import logging
import sys

from pakko.request import request_id


class ApplicationLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # SDK records can embed URLs, provider error bodies or raw Telegram updates.
        if not record.name.startswith("pakko."):
            return False
        record.request_id = request_id.get()
        return True


def configure_logging(level: str) -> None:
    stream = logging.StreamHandler(sys.stdout)
    stream.addFilter(ApplicationLogFilter())
    stream.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s request=%(request_id)s %(message)s")
    )
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO), handlers=[stream], force=True
    )
