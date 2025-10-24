import logging
import os
import os.path as op
import json
from pathlib import Path
import psutil
import yaml

import humanize
from pympler import asizeof

from src.helpers.log import get_handler


handler = get_handler()

log = logging.getLogger(__name__)
log.handlers[:] = []
log.addHandler(handler)
log.setLevel(logging.DEBUG)


def load_config(path: Path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def read_json(file_path):
    """Reads the json file and returns the data"""
    with open(file_path, "r") as file:
        data = json.load(file)
    return data


def save_json(file_path, data):
    """Saves the given data as JSON to the specified file path."""
    os.makedirs(op.dirname(file_path), exist_ok=True)
    with open(file_path, "w") as file:
        json.dump(data, file, indent=2)


def calculate_memory_usage(data):
    """Calculates and prints the total memory usage of the given data."""
    total_memory_usage = asizeof.asizeof(data)
    print(f"Total memory usage: {humanize.naturalsize(total_memory_usage)}")


def get_current_memory_usage():
    """Return current process memory usage in bytes."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss
