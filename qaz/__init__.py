"""Qaz: қазақша кілт сөздері бар бағдарламалау тілі."""
from .lexer import QazSyntaxError, tokenize
from .parser import parse
from .runtime import compile_qaz, install, run_file, run_source, to_python

__version__ = "0.1.0"
__all__ = ["QazSyntaxError", "tokenize", "parse", "compile_qaz", "install", "run_file",
           "run_source", "to_python"]
