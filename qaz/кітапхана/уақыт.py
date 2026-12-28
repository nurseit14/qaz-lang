"""уақыт: уақытты өлшеу."""
import time as _time


def қазір():
    return _time.time()


def күт(секунд):
    _time.sleep(секунд)


def мерзім():
    return _time.strftime("%Y-%m-%d %H:%M:%S")
