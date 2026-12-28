"""жүйе: бағдарлама аргументтері, шығу, орта айнымалылары."""
import os as _os
import sys as _sys


def аргументтер():
    return list(_sys.argv)


def шығу(код=0):
    _sys.exit(код)


def орта(аты, әдепкі=None):
    return _os.environ.get(аты, әдепкі)


def қате_шығар(*мәндер):
    print(*мәндер, file=_sys.stderr)
