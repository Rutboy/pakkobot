import asyncio
import logging

from pydantic import ValidationError
from pydantic_settings import SettingsError

from pakko.config import load_settings, removed_env_keys
from pakko.logging import configure_logging
from pakko.telegram.bot import run_bot

logger = logging.getLogger("pakko.main")


async def main() -> None:
    try:
        settings = load_settings()
    except ValidationError as exc:
        configure_logging("ERROR")
        for error in exc.errors(include_url=False, include_context=False, include_input=False):
            field = ".".join(str(item) for item in error["loc"]) or "settings"
            logger.error("invalid_configuration field=%s reason=%s", field, error["msg"])
        raise SystemExit(2) from None
    except SettingsError:
        configure_logging("ERROR")
        logger.error("invalid_configuration reason=environment decoding failed")
        raise SystemExit(2) from None
    configure_logging(settings.log_level)
    if obsolete := removed_env_keys():
        logger.warning(
            "Ignored removed settings: %s. See docs/core-cleanup.md",
            ", ".join(obsolete),
        )
    logger.info("starting Pakko bot")
    try:
        await run_bot(settings)
    except Exception as exc:
        logger.error("bot_stopped error=%s", type(exc).__name__)
        raise SystemExit(1) from None


def run() -> None:
    asyncio.run(main())


if __name__ == "__main__":
    run()
