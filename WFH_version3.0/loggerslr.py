
import os
from collections import defaultdict
import heapq
import matplotlib
matplotlib.use("agg")
import logging
from logging import FileHandler


def initialize_logger(logger_name, log_dir, log_filename, level=logging.INFO):
    """
    Initializes and returns a logger with a RotatingFileHandler.

    Args:
        logger_name (str): The name of the logger.
        log_dir (str): The directory where the log file will be stored.
        log_filename (str): The name of the log file.
        level (int): Logging level (e.g., logging.INFO).

    Returns:
        logging.Logger: Configured logger.

    """

    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    log_path= os.path.join(log_dir, log_filename)

    handler = FileHandler(log_path, encoding = 'utf-8')
    handler.setLevel(level)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    logger.propagate = False

    return logger


def initialize_data_logger(file_path, file_type='csv', columns=None):
    """
    Initializes a data logger for structured data (CSV/JSON).

    Args:
        file_path (str): Path to the output file.
        file_type (str): File format ('csv' or 'json').
        columns (list): Column headers (for CSV).

    Returns:
        function: Logger function to append data rows.
    """
    directory = os.path.dirname(file_path)
    if directory and not os.path.exists(directory):
       os.makedirs(os.path.dirname(file_path), exist_ok=True)

    if not os.path.exists(file_path):
        with open(file_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()


    def log_row(data):
        if not data:
            print(f"⚠ Warning: Attempted to log empty data to {file_path}")
            return
       

        with open(file_path, 'a', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writerow(data)

    return log_row
