"""Qaz орындау ортасы: қазақша кіріктірілген функциялар, .qaz модульдерін жүктеу, іске қосу."""
import builtins
import importlib.abc
import importlib.util
import os
import sys
import traceback

from .lexer import QazSyntaxError
from .parser import parse

LIB_DIR = os.path.join(os.path.dirname(__file__), "кітапхана")


def _shygar(*мәндер, бөлгіш=" ", соңы="\n"):
    print(*[_kaz_repr(m) if isinstance(m, (bool, type(None))) else m for m in мәндер],
          sep=бөлгіш, end=соңы)


def _kaz_repr(value):
    if value is True:
        return "шын"
    if value is False:
        return "жалған"
    if value is None:
        return "бос"
    return value


def _zhol(value=""):
    if isinstance(value, (bool, type(None))):
        return _kaz_repr(value)
    return str(value)


from .parser import METHOD_NAMES, ATTR_HELPER


_BUILTIN_TYPES = frozenset([list, dict, set, frozenset, str, tuple, bytes])


_KW_NAMES = {"кілт": "key", "кері": "reverse", "әдепкі": "default"}


def _kazakh_kwargs(func):
    """Кірістірілген функциялардың атаулы аргументтерін қазақша беру: сұрыпта(т, кілт=..., кері=шын)."""
    def wrapper(*args, **kwargs):
        return func(*args, **{_KW_NAMES.get(k, k): v for k, v in kwargs.items()})
    wrapper.__name__ = func.__name__
    wrapper.__doc__ = func.__doc__
    return wrapper


def _qaz_attr(obj, name):
    if type(obj) in _BUILTIN_TYPES:
        return getattr(obj, METHOD_NAMES[name])
    try:
        return getattr(obj, name)
    except AttributeError:
        return getattr(obj, METHOD_NAMES[name])


QAZ_BUILTINS = {
    ATTR_HELPER: _qaz_attr,
    "шығар": _shygar,
    "енгіз": input,
    "аралық": range,
    "ұзындық": len,
    "тізім": list,
    "сөздік": dict,
    "жиын": set,
    "кортеж": tuple,
    "бүтін": int,
    "нақты": float,
    "жол": _zhol,
    "логикалық": bool,
    "қосынды": sum,
    "ең_үлкен": _kazakh_kwargs(max),
    "ең_кіші": _kazakh_kwargs(min),
    "модуль_мәні": abs,
    "дөңгелекте": round,
    "дәреже": pow,
    "нөмірле": enumerate,
    "жұпта": zip,
    "сұрыпта": _kazakh_kwargs(sorted),
    "кері": reversed,
    "бейнеле": map,
    "сүзгі": filter,
    "бәрі": all,
    "кез_келген": any,
    "түрі": type,
    "түрі_ме": isinstance,
    "ұрпақ_па": issubclass,
    "атрибуты_бар": hasattr,
    "атрибут_ал": getattr,
    "атрибут_қой": setattr,
    "ашу": open,
    "таңба": chr,
    "код": ord,
    "келесі": next,
    "итератор": iter,
    "нысан": object,
    "сипат": property,
    "статикалық": staticmethod,
    "сынып_әдісі": classmethod,
    "мәтін_түрі": repr,
    "хэш": hash,
    "айнымалылары": vars,
    "кесінді_жаса": slice,
    "сөздік_түрі": dict,
    "жол_түрі": str,
    # Қателер
    "Қателік": Exception,
    "МәнҚатесі": ValueError,
    "ТүрҚатесі": TypeError,
    "ИндексҚатесі": IndexError,
    "КілтҚатесі": KeyError,
    "АтауҚатесі": NameError,
    "АтрибутҚатесі": AttributeError,
    "НөлгеБөлуҚатесі": ZeroDivisionError,
    "ТексеруҚатесі": AssertionError,
    "ФайлТабылмады": FileNotFoundError,
    "ІскеАсырылмаған": NotImplementedError,
    "ИтерацияТоқтады": StopIteration,
}

ERROR_NAMES = {v: k for k, v in QAZ_BUILTINS.items() if isinstance(v, type) and issubclass(v, BaseException)}
ERROR_NAMES[RecursionError] = "РекурсияҚатесі"
ERROR_NAMES[ModuleNotFoundError] = "МодульТабылмады"
ERROR_NAMES[ImportError] = "ИмпортҚатесі"
ERROR_NAMES[OverflowError] = "АсыпТолуҚатесі"
ERROR_NAMES[RuntimeError] = "ОрындауҚатесі"
ERROR_NAMES[MemoryError] = "ЖадҚатесі"
ERROR_NAMES[KeyboardInterrupt] = "Тоқтатылды"


def make_globals(name="__main__", filename="<qaz>"):
    g = {"__name__": name, "__file__": filename, "__builtins__": builtins}
    g.update(QAZ_BUILTINS)
    g["__басты__"] = "__main__"
    return g


def compile_qaz(source, filename="<qaz>"):
    tree = parse(source, filename)
    return compile(tree, filename, "exec")


def to_python(source, filename="<qaz>"):
    """Qaz кодының Python баламасы (көрсету үшін)."""
    import ast
    return ast.unparse(parse(source, filename))


class QazLoader(importlib.abc.Loader):
    def __init__(self, path):
        self.path = path

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        with open(self.path, encoding="utf-8") as f:
            source = f.read()
        code = compile_qaz(source, self.path)
        module.__dict__.update(QAZ_BUILTINS)
        module.__dict__["__басты__"] = "__main__"
        exec(code, module.__dict__)


class QazFinder(importlib.abc.MetaPathFinder):
    """`қолдан модуль` жазылғанда модуль.qaz файлын іздейді."""

    def find_spec(self, fullname, path, target=None):
        parts = fullname.split(".")
        search = path if path else sys.path
        for base in search:
            base = base or os.getcwd()
            file = os.path.join(base, parts[-1] + ".qaz")
            if os.path.isfile(file):
                return importlib.util.spec_from_file_location(fullname, file, loader=QazLoader(file))
            pkg_init = os.path.join(base, parts[-1], "__бастау__.qaz")
            if os.path.isfile(pkg_init):
                return importlib.util.spec_from_file_location(
                    fullname, pkg_init, loader=QazLoader(pkg_init),
                    submodule_search_locations=[os.path.join(base, parts[-1])])
        return None


def install():
    if not any(isinstance(f, QazFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, QazFinder())
    if LIB_DIR not in sys.path:
        sys.path.insert(0, LIB_DIR)


_MESSAGES = [
    (r"division by zero|float division by zero|integer division or modulo by zero", "нөлге бөлуге болмайды"),
    (r"name '(.+)' is not defined", r"«\1» атауы анықталмаған"),
    (r"list index out of range", "тізім индексі шектен тыс"),
    (r"string index out of range", "жол индексі шектен тыс"),
    (r"'(.+)' object has no attribute '(.+)'", r"«\1» нысанында «\2» атрибуты жоқ"),
    (r"unsupported operand type\(s\) for (.+): '(.+)' and '(.+)'", r"«\1» амалын «\2» және «\3» түрлеріне қолдануға болмайды"),
    (r"No module named '(.+)'", r"«\1» модулі табылмады"),
    (r"maximum recursion depth exceeded.*", "рекурсия тым терең"),
]


def _translate_message(text):
    import re
    for pattern, repl in _MESSAGES:
        if re.fullmatch(pattern, text):
            return re.sub(pattern, repl, text)
    return text


def format_error(exc):
    """Қатені қазақша көрсету: тек .qaz файлдарындағы жолдар."""
    if isinstance(exc, QazSyntaxError):
        return str(exc)
    lines = ["Қате орын алды (соңғы шақыру төменде):"]
    for frame in traceback.extract_tb(exc.__traceback__):
        if frame.filename.endswith(".qaz") or frame.filename == "<qaz>":
            where = "негізгі бағдарлама" if frame.name == "<module>" else f"«{frame.name}» ішінде"
            lines.append(f"  {os.path.basename(frame.filename)}, {frame.lineno}-жол, {where}")
            if frame.line:
                lines.append(f"    {frame.line.strip()}")
    kind = ERROR_NAMES.get(type(exc))
    if kind is None:
        for cls in type(exc).__mro__:
            if cls in ERROR_NAMES:
                kind = ERROR_NAMES[cls]
                break
    kind = kind or type(exc).__name__
    lines.append(f"{kind}: {_translate_message(str(exc))}")
    return "\n".join(lines)


def run_source(source, filename="<qaz>", argv=None):
    install()
    if filename not in ("<qaz>",):
        d = os.path.dirname(os.path.abspath(filename))
        if d not in sys.path:
            sys.path.insert(0, d)
    code = compile_qaz(source, filename)
    g = make_globals("__main__", filename)
    if argv is not None:
        sys.argv = argv
    exec(code, g)
    return g


def run_file(path, argv=None):
    with open(path, encoding="utf-8") as f:
        source = f.read()
    return run_source(source, path, argv)
