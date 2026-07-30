"""
run_logger.py — Centralized run logging.
Every significant event is appended to run_log.txt with timestamp.
"""

import os
from datetime import datetime
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def _log(msg: str):
    """Append timestamped message to run_log.txt and print."""
    from config import LOG_FILE
    ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def log_start(model_name: str, seed: int, mode: str, n_epochs: int):
    _log(f"START  {model_name:20s} seed={seed:4d}  mode={mode}  epochs={n_epochs}")


def log_epoch(model_name: str, seed: int, mode: str, epoch: int,
              n_epochs: int, mae_2d: float, loss: float):
    _log(f"EPOCH  {model_name:20s} seed={seed:4d}  mode={mode}  "
         f"ep={epoch:3d}/{n_epochs}  MAE={mae_2d:.3f}m  loss={loss:.4f}")


def log_seed_done(model_name: str, seed: int, mode: str,
                  mae_2d: float, train_sec: float):
    _log(f"SEED✓  {model_name:20s} seed={seed:4d}  mode={mode}  "
         f"MAE={mae_2d:.3f}m  time={train_sec:.0f}s")


def log_model_done(model_name: str, mode: str, mae_2d: float,
                   mae_std: float, n_seeds: int):
    _log(f"MODEL✓ {model_name:20s} mode={mode}  "
         f"MAE={mae_2d:.3f}m±{mae_std:.3f}m  ({n_seeds} seeds)")


def log_resume(model_name: str, seed: int, mode: str, from_epoch: int):
    _log(f"RESUME {model_name:20s} seed={seed:4d}  mode={mode}  "
         f"from_epoch={from_epoch} (crash recovery)")


def log_skip(model_name: str, seed: int, mode: str):
    _log(f"SKIP   {model_name:20s} seed={seed:4d}  mode={mode}  "
         f"(training_complete=True)")


def log_reloc(model_name: str, mode: str, mae_2d: float, total_sec: float):
    _log(f"RELOC✓ {model_name:20s} mode={mode}  "
         f"MAE={mae_2d:.3f}m  time={total_sec:.0f}s")


def log_error(model_name: str, seed: int, msg: str):
    _log(f"ERROR  {model_name:20s} seed={seed:4d}  {msg}")


def log_section(title: str):
    sep = "─" * 55
    _log(f"\n{sep}\n  {title}\n{sep}")
