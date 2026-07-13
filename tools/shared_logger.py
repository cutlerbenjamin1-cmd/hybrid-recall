"""
Shared logger.

Writes to data/logs/hybrid-recall.log with auto-pruning at 1000 lines.
Optimized to avoid O(n) file scan on every write.
"""

import os
import sys
from pathlib import Path
from datetime import datetime
from threading import Lock

LOG_DIR = Path(__file__).parent.parent / "data" / "logs"
LOG_FILE = LOG_DIR / "hybrid-recall.log"
MAX_LINES = 1000
PRUNE_INTERVAL = 100  # Only check for pruning every N writes

_lock = Lock()
_write_count = 0  # Track writes since last prune check
_initialized = False


def _init_counter():
    """Initialize write counter based on current file size (once on first log)."""
    global _write_count, _initialized
    if _initialized:
        return
    
    _initialized = True
    if LOG_FILE.exists():
        try:
            # Estimate line count from file size (avg ~100 bytes/line)
            size = LOG_FILE.stat().st_size
            estimated_lines = size // 100
            # If we're likely over threshold, trigger prune soon
            if estimated_lines > MAX_LINES * 0.8:
                _write_count = PRUNE_INTERVAL - 10  # Will prune in ~10 writes
        except Exception:
            pass


def _prune_if_needed():
    """Prune log file if over MAX_LINES. Only called every PRUNE_INTERVAL writes."""
    if not LOG_FILE.exists():
        return
    
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()
        
        if len(lines) > MAX_LINES:
            # Keep last 800 lines (leaves room before next prune)
            with open(LOG_FILE, "w", encoding="utf-8") as f:
                f.writelines(lines[-800:])
    except Exception as e:
        # Emit warning to stderr once (not to log file to avoid recursion)
        print(f"[shared_logger] Prune failed: {e}", file=sys.stderr)


def log(level: str, component: str, message: str, **kwargs):
    """Log to shared file."""
    global _write_count
    
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    extra = " ".join(f"{k}={v}" for k, v in kwargs.items()) if kwargs else ""
    line = f"[{timestamp}] [{level}] [{component}] {message} {extra}".rstrip() + "\n"
    
    with _lock:
        _init_counter()
        
        # Only prune every PRUNE_INTERVAL writes
        _write_count += 1
        if _write_count >= PRUNE_INTERVAL:
            _prune_if_needed()
            _write_count = 0
        
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line)


def log_info(component: str, message: str, **kwargs):
    log("INFO", component, message, **kwargs)


def log_debug(component: str, message: str, **kwargs):
    log("DEBUG", component, message, **kwargs)


def log_warn(component: str, message: str, **kwargs):
    log("WARN", component, message, **kwargs)


def log_error(component: str, message: str, **kwargs):
    log("ERROR", component, message, **kwargs)
