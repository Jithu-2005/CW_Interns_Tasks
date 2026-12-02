'''Operational logging: console + optional rotating file.'''

from __future__ import annotations
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
_FMT = '%(asctime)s | %(levelname)-7s | %(name)s | %(message)s'

def setup_logging(level: str='INFO', log_file: Path | None=None) -> None:
    root = logging.getLogger()
    if getattr(root, '_hr_assistant_configured', False):
        return
    root.setLevel(level)
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_FMT))
    root.addHandler(console)
    if log_file:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(log_file, maxBytes=2000000, backupCount=3, encoding='utf-8')
            fh.setFormatter(logging.Formatter(_FMT))
            root.addHandler(fh)
        except OSError:
            root.warning('Could not open log file %s; logging to console only', log_file)
    logging.getLogger('httpx').setLevel(logging.WARNING)
    root._hr_assistant_configured = True

