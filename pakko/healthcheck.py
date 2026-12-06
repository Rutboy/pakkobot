from time import time

from pakko.config import load_settings


def healthy() -> bool:
    settings = load_settings()
    heartbeat = settings.healthcheck_path
    if not heartbeat:
        return False
    try:
        return (
            time() - heartbeat.stat().st_mtime < settings.healthcheck_max_age_seconds
            and heartbeat.read_text(encoding="ascii") == "polling"
        )
    except OSError:
        return False


if __name__ == "__main__":
    raise SystemExit(0 if healthy() else 1)
