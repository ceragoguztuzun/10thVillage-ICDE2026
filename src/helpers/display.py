import sys
import logging
from typing import Union
from datetime import datetime
from zoneinfo import ZoneInfo

from pandas import DataFrame
from IPython.display import display


from src.helpers.log import get_handler


handler = get_handler()
handler_simple = get_handler(log_type="simple")

log = logging.getLogger(__name__)
log.handlers[:] = []
log.addHandler(handler)
log.setLevel(logging.DEBUG)

log_simple = logging.getLogger(__name__)
log_simple.handlers[:] = []
log_simple.addHandler(handler_simple)
log_simple.setLevel(logging.DEBUG)


def display_data(data: DataFrame, head_row=3, hide_columns=None):
    log_simple.debug(f"Data dimensions: {data.shape}")
    if hide_columns:
        data = data.drop(columns=hide_columns)

    if head_row == "all":
        display(data)
    else:
        display(data.head(head_row))


def display_time(time: Union[str, datetime]):
    if time is None:
        return None

    if isinstance(time, str):
        time = datetime.fromisoformat(time.replace("Z", "+00:00"))

    # convert to Eastern Time
    time_est = time.astimezone(ZoneInfo("America/New_York"))

    # format: YYYY-MM-DD HH:MM:SS EST/EDT
    time_formatted = time_est.strftime("%Y-%m-%d %H:%M:%S %Z")
    display(time_formatted)


def progressbar_data(it, count=10, prefix="", size=20, file=sys.stdout):
    def show(j):
        x = int(size * j / count)
        file.write("%s[%s%s] %i/%i\r" % (prefix, "#" * x, "-" * (size - x), j, count))
        file.flush()

    show(0)
    for i, item in enumerate(it):
        yield item
        show(i + 1)
    file.write("\n")
    file.flush()


def progressbar(it, prefix="", size=30, file=sys.stdout):
    count = len(it)

    def show(j):
        x = int(size * j / count)
        file.write("%s[%s%s] %i/%i\r" % (prefix, "#" * x, "-" * (size - x), j, count))
        file.flush()

    # show(0)  # commented out because of duplicate output.
    for i, item in enumerate(it):
        yield item
        show(i + 1)
    file.write("\n")
    file.flush()


def print_annotation(s):
    print(f"\n{s}\n{'-' * len(s)}")
