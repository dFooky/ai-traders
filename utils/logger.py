"""
统一日志模块
"""
import logging
import sys
import os

_loggers = {}
_initialized = False


def _init_root_logger():
    global _initialized
    if _initialized:
        return
    _initialized = True

    from utils.config import config

    level_name = config.get('logging.level', 'INFO')
    log_file = config.get('logging.log_file', 'data/trader.log')
    console_enabled = config.get('logging.console', True)

    level = getattr(logging, level_name.upper(), logging.INFO)

    root = logging.getLogger('trader')
    root.setLevel(logging.DEBUG)

    if console_enabled:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
        ch.setFormatter(logging.Formatter(
            '%(asctime)s [%(levelname)s] %(name)s: %(message)s',
            datefmt='%H:%M:%S'
        ))
        root.addHandler(ch)

    if log_file:
        log_dir = os.path.dirname(log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            '%(asctime)s [%(levelname)s] %(name)s: %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        ))
        root.addHandler(fh)


def get_logger(name):
    _init_root_logger()
    if name not in _loggers:
        _loggers[name] = logging.getLogger(f'trader.{name}')
    return _loggers[name]
