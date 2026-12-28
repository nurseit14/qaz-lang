"""Пайдалану:
    python -m qaz файл.qaz [аргументтер]   бағдарламаны іске қосу
    python -m qaz --питон файл.qaz        Python баламасын көрсету
    python -m qaz                         интерактивті режим
"""
import sys

from .lexer import QazSyntaxError
from .runtime import format_error, install, make_globals, run_file, to_python, compile_qaz


def repl():
    install()
    g = make_globals()
    print("Qaz 0.1 · шығу үшін Ctrl+D")
    buf = []
    while True:
        try:
            line = input("... " if buf else ">>> ")
        except EOFError:
            print()
            return
        buf.append(line)
        if line.rstrip().endswith(":") or (len(buf) > 1 and line.strip()):
            continue
        source = "\n".join(buf) + "\n"
        buf = []
        if not source.strip():
            continue
        try:
            # Жалғыз өрнек болса, мәнін көрсету
            try:
                import ast
                from .parser import parse
                tree = parse(source)
                if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
                    value = eval(compile(ast.Expression(tree.body[0].value), "<qaz>", "eval"), g)
                    if value is not None:
                        g["шығар"](value)
                    continue
            except QazSyntaxError:
                raise
            exec(compile_qaz(source), g)
        except Exception as exc:  # noqa: BLE001
            print(format_error(exc), file=sys.stderr)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        repl()
        return 0
    if argv[0] in ("--питон", "--python"):
        with open(argv[1], encoding="utf-8") as f:
            print(to_python(f.read(), argv[1]))
        return 0
    try:
        run_file(argv[0], argv)
    except Exception as exc:  # noqa: BLE001
        print(format_error(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
