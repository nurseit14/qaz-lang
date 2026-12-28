"""Qaz тілінің лексері: бастапқы мәтінді токендерге бөледі.

Отступтарды INDENT/DEDENT токендеріне айналдырады (Python сияқты).
Атаулар тек қазақ әліпбиінің кириллица әріптерінен, цифрлардан және `_` белгісінен тұрады.
"""
from dataclasses import dataclass

# Қазақ әліпбиі (42 әріп), бас және кіші әріптер
_KAZ_UPPER = "АӘБВГҒДЕЁЖЗИЙКҚЛМНҢОӨПРСТУҰҮФХҺЦЧШЩЪЫІЬЭЮЯ"
KAZAKH_LETTERS = frozenset(_KAZ_UPPER + _KAZ_UPPER.lower())

KEYWORDS = {
    "егер", "әйтпесе", "әзірге", "әр", "ішінде", "анықта", "қайтар", "сынып",
    "шын", "жалған", "бос", "және", "немесе", "емес", "тоқта", "жалғастыр",
    "өткіз", "қолдан", "ретінде", "бастап", "бірге", "байқа", "қате", "көтер",
    "тексер", "лямбда", "бұл", "жаһандық", "бер",
}

OPERATORS = sorted([
    "**=", "//=", ">>=", "<<=", "...", ">>", "<<", "==", "!=", "<=", ">=", "**", "//", "+=", "-=", "*=",
    "/=", "%=", "@=", "->", "+", "-", "*", "/", "%", "@", "<", ">", "=", "(",
    ")", "[", "]", "{", "}", ",", ":", ".", ";", "~", "&", "|", "^",
], key=len, reverse=True)


class QazSyntaxError(SyntaxError):
    """Синтаксис қатесі: қазақша хабарламамен."""

    def __init__(self, message, line, col, filename="<qaz>", source_line=""):
        self.qaz_message = message
        super().__init__(message, (filename, line, col + 1, source_line))

    def __str__(self):
        text = f"{self.filename}, {self.lineno}-жол: Синтаксис қатесі: {self.qaz_message}"
        if self.text:
            text += f"\n    {self.text.rstrip()}\n    {' ' * (self.offset - 1)}^"
        return text


@dataclass
class Token:
    kind: str      # NAME, KEYWORD, NUMBER, STRING, FSTRING, OP, NEWLINE, INDENT, DEDENT, EOF
    value: str
    line: int
    col: int

    def __repr__(self):
        return f"{self.kind}({self.value!r})@{self.line}:{self.col}"


def _is_ident_start(ch):
    return ch in KAZAKH_LETTERS or ch == "_"


def _is_ident_char(ch):
    return ch in KAZAKH_LETTERS or ch == "_" or ch.isdigit() and ch.isascii()


def tokenize(source, filename="<qaz>"):
    lines = source.splitlines()
    tokens = []
    indents = [0]
    depth = 0           # жақшалар ішіндегі тереңдік: ішінде жол ауысуы елеусіз
    i = 0
    line = 1
    col = 0
    at_line_start = True
    n = len(source)

    def error(msg, l=None, c=None):
        l = line if l is None else l
        c = col if c is None else c
        text = lines[l - 1] if 0 < l <= len(lines) else ""
        raise QazSyntaxError(msg, l, c, filename, text)

    while i < n:
        ch = source[i]

        if at_line_start and depth == 0:
            # Жол басындағы бос орындарды санау
            width = 0
            j = i
            while j < n and source[j] in " \t":
                width += 4 if source[j] == "\t" else 1
                j += 1
            if j >= n:
                break
            if source[j] in "\n#" or source[j] == "\r":
                # Бос жол немесе тек түсініктеме
                while j < n and source[j] != "\n":
                    j += 1
                i = j + 1
                line += 1
                col = 0
                continue
            col = j - i
            i = j
            if width > indents[-1]:
                indents.append(width)
                tokens.append(Token("INDENT", "", line, 0))
            else:
                while width < indents[-1]:
                    indents.pop()
                    tokens.append(Token("DEDENT", "", line, 0))
                if width != indents[-1]:
                    error("шегініс алдыңғы деңгейлердің ешқайсысына сәйкес келмейді", line, 0)
            at_line_start = False
            continue

        if ch == "\n":
            if depth == 0:
                tokens.append(Token("NEWLINE", "", line, col))
                at_line_start = True
            i += 1
            line += 1
            col = 0
            continue
        if ch in " \t\r":
            i += 1
            col += 1
            continue
        if ch == "\\" and i + 1 < n and source[i + 1] == "\n":
            i += 2
            line += 1
            col = 0
            continue
        if ch == "#":
            while i < n and source[i] != "\n":
                i += 1
            continue

        start_col = col
        # Сандар
        if ch.isdigit() and ch.isascii() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            j = i
            while j < n and (source[j].isdigit() or source[j] == "_"):
                j += 1
            if j < n and source[j] == "." and not (j + 1 < n and source[j + 1] == "."):
                j += 1
                while j < n and (source[j].isdigit() or source[j] == "_"):
                    j += 1
            if j < n and source[j] in "eEеЕ":     # 1е-3 (кириллица е да болады)
                k = j + 1
                if k < n and source[k] in "+-":
                    k += 1
                if k < n and source[k].isdigit():
                    j = k
                    while j < n and source[j].isdigit():
                        j += 1
            text = source[i:j].replace("е", "e").replace("Е", "e")
            if j < n and _is_ident_char(source[j]):
                error("сан ішінде әріп болмауы керек", line, start_col)
            tokens.append(Token("NUMBER", text, line, start_col))
            col += j - i
            i = j
            continue

        # f-жолдар: ф"..." немесе Ф"..."
        is_fstring = ch in "фФ" and i + 1 < n and source[i + 1] in "\"'"
        # Жолдар
        if ch in "\"'" or is_fstring:
            j = i + 1 if is_fstring else i
            quote = source[j]
            triple = source[j:j + 3] == quote * 3
            q = quote * 3 if triple else quote
            k = j + len(q)
            start_line = line
            while True:
                if k >= n:
                    error("жол жабылмаған", start_line, start_col)
                c = source[k]
                if c == "\\":
                    k += 2
                    continue
                if c == "\n":
                    if not triple:
                        error("жол жабылмаған", start_line, start_col)
                    line += 1
                if source.startswith(q, k):
                    k += len(q)
                    break
                k += 1
            raw = source[j:k]
            tokens.append(Token("FSTRING" if is_fstring else "STRING", raw, start_line, start_col))
            if line != start_line:
                col = k - (source.rfind("\n", 0, k) + 1)
            else:
                col += k - i
            i = k
            continue

        # Атаулар
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            word = source[i:j]
            for pos, c in enumerate(word):
                if not (_is_ident_char(c) if pos else _is_ident_start(c)):
                    error(f"«{word}» атауында қазақ әліпбиінде жоқ «{c}» таңбасы бар. "
                          "Атаулар тек қазақ әріптерінен, цифрлардан және _ белгісінен тұрады",
                          line, start_col + pos)
            kind = "KEYWORD" if word in KEYWORDS else "NAME"
            tokens.append(Token(kind, word, line, start_col))
            col += j - i
            i = j
            continue

        # Операторлар
        for op in OPERATORS:
            if source.startswith(op, i):
                if op in "([{":
                    depth += 1
                elif op in ")]}":
                    depth = max(0, depth - 1)
                tokens.append(Token("OP", op, line, start_col))
                i += len(op)
                col += len(op)
                break
        else:
            error(f"белгісіз таңба «{ch}»")

    if tokens and tokens[-1].kind not in ("NEWLINE", "DEDENT", "INDENT"):
        tokens.append(Token("NEWLINE", "", line, col))
    while len(indents) > 1:
        indents.pop()
        tokens.append(Token("DEDENT", "", line, 0))
    tokens.append(Token("EOF", "", line, 0))
    return tokens
