# src/gatetools/logging_config.py
import logging
from pathlib import Path
import platformdirs

def setup_logging(
    level: int = logging.INFO,
    log_dir: str | None = None,
    to_console: bool = True,
) -> None:
    """
    Optional convenience function to configure logging for GateTools.
    Call this at the start of your script if you don't have your own
    logging setup.
    """
    if log_dir is None:
        log_dir = Path(platformdirs.user_log_dir("gatetools"))
    else:
        log_dir = Path(log_dir)

    log_dir.mkdir(parents=True, exist_ok=True)

    handlers = [logging.FileHandler(log_dir / "gatetools.log")]
    if to_console:
        handlers.append(logging.StreamHandler())

    logging.basicConfig(
        level=level,
        format="[%(levelname)s] (%(asctime)s) %(name)s : %(message)s",
        handlers=handlers,
    )