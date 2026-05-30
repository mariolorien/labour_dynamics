import os
import csv
import json
import logging
from logging import FileHandler
from logging.handlers import RotatingFileHandler

def initialize_logger(
    logger_name,
    log_dir,
    log_filename,
    level=logging.INFO,
    *,
    to_stdout= False,
    rotate=True,
    max_bytes=5 * 1024 * 1024,
    backup_count=3,
    fmt="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
):
    """
    Initialize and return a configured logger.

    Args:
        logger_name (str): Unique logger name.
        log_dir (str): Directory for the log file.
        log_filename (str): Log file name.
        level (int): Logging level (e.g., logging.INFO).
        to_stdout (bool): Also log to stdout (useful for CLI).
        rotate (bool): Use RotatingFileHandler if True, else FileHandler.
        max_bytes (int): Rotate when log file exceeds this size (if rotate=True).
        backup_count (int): Number of rotated backups to keep (if rotate=True).
        fmt (str): Log message format.

    Returns:
        logging.Logger
    """
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)

  
    if logger.handlers:
        return logger

    log_path = os.path.join(log_dir, log_filename)

    # File handler (rotating or plain)
    if rotate:
        file_handler = RotatingFileHandler(
            log_path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
        )
    else:
        file_handler = FileHandler(log_path, encoding="utf-8")

    formatter = logging.Formatter(fmt)
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Optional console handler (for terminal runs)
    if to_stdout:
        console = logging.StreamHandler()
        console.setLevel(level)
        console.setFormatter(formatter)
        logger.addHandler(console)

    # Don't propagate to root to prevent duplicate prints
    logger.propagate = False
    return logger


def initialize_data_logger(file_path, file_type="csv", columns=None):
    """
    Create a lightweight data logger that appends rows to CSV or JSON-Lines.

    Args:
        file_path (str): Output file path.
        file_type (str): 'csv' or 'json'.
        columns (list[str] | None): For CSV, fixed column order. If None, inferred at first write.

    Returns:
        function: log(data) where `data` is a dict or list[dict].
    """
    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)

    # Track header status for CSV
    header_written = os.path.exists(file_path) and os.path.getsize(file_path) > 0
    inferred_columns = list(columns) if columns else None

    # If CSV and file doesn't exist yet and columns provided, write header now
    if file_type.lower() == "csv" and not header_written and columns:
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
        header_written = True

    def _ensure_iterable(payload):
        if payload is None:
            return []
        return payload if isinstance(payload, (list, tuple)) else [payload]

    def _filter_cols(row, cols):
        # Return a dict with exactly the specified columns
        return {col: row.get(col, "") for col in cols}

    def log_row(data):
        nonlocal header_written, inferred_columns

        rows = _ensure_iterable(data)
        if not rows:
            print(f"⚠ Warning: Attempted to log empty data to {file_path}")
            return

        # CSV path
        if file_type.lower() == "csv":
            # Infer columns from first row if not provided
            if inferred_columns is None:
                inferred_columns = list(rows[0].keys())

            # If header not written yet (new file / inferred), write it
            if not header_written:
                with open(file_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=inferred_columns)
                    writer.writeheader()
                header_written = True

            # Append rows
            with open(file_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=inferred_columns)
                for row in rows:
                    out = _filter_cols(row, inferred_columns)
                    writer.writerow(out)
            return

        # JSON-Lines path
        if file_type.lower() == "json":
            with open(file_path, "a", encoding="utf-8") as f:
                for row in rows:
                    # If CSV columns were provided, we mirror that filtering for consistency
                    if columns:
                        row = _filter_cols(row, columns)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return

        # Fallback (shouldn't happen)
        print(f"⚠ Unknown file_type '{file_type}' for {file_path}; nothing logged.")

    return log_row

