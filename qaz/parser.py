"""Qaz тілінің талдаушысы (парсер).

Рекурсивті түсу әдісімен токендерден Python AST ағашын құрады.
Содан кейін ағаш Python байт-кодына компиляцияланады, сондықтан Qaz
Python жылдамдығымен жұмыс істейді.
"""
import ast

from .lexer import QazSyntaxError, tokenize

# Қазақша арнайы әдістер -> Python арнайы әдістері
SPECIAL_NAMES = {
    "бастау": "__init__",
    "ата": "super",
    "__шақыру__": "__call__",
    "__мәтін__": "__repr__",
    "__жол__": "__str__",
    "__ұзындық__": "__len__",
    "__элемент__": "__getitem__",
    "__элемент_қой__": "__setitem__",
    "__итер__": "__iter__",
    "__келесі__": "__next__",
    "__құрамында__": "__contains__",
    "__қосу__": "__add__", "__оң_қосу__": "__radd__",
    "__азайту__": "__sub__", "__оң_азайту__": "__rsub__",
    "__көбейту__": "__mul__", "__оң_көбейту__": "__rmul__",
    "__бөлу__": "__truediv__", "__оң_бөлу__": "__rtruediv__",
    "__дәреже__": "__pow__", "__оң_дәреже__": "__rpow__",
    "__матрица__": "__matmul__", "__оң_матрица__": "__rmatmul__",
    "__теріс__": "__neg__",
    "__тең__": "__eq__", "__кіші__": "__lt__", "__үлкен__": "__gt__",
    "__кіші_тең__": "__le__", "__үлкен_тең__": "__ge__",
    "__хэш__": "__hash__",
    "__кіру__": "__enter__", "__шығу__": "__exit__",
    "__аты__": "__name__",
}


# Python кіріктірілген түрлерінің әдістері (тізім, сөздік, жиын, жол, файл)
METHOD_NAMES = {
    # тізім
    "соңына_қос": "append", "алып_таста": "pop", "кеңейт": "extend", "кірістір": "insert",
    "жой": "remove", "тазала": "clear", "сұрыптау": "sort", "кері_айналдыр": "reverse",
    "индексі": "index", "санау": "count", "көшір": "copy",
    # сөздік
    "кілттер": "keys", "мәндер": "values", "элементтер": "items", "ал": "get",
    "жаңарт": "update", "әдепкі_қой": "setdefault",
    # жиын
    "енгіз": "add", "айырма": "difference", "бірігу": "union", "қиылысу": "intersection",
    # жол
    "бөлшекте": "split", "біріктір": "join", "алмастыр": "replace", "тазарт": "strip",
    "оң_тазарт": "rstrip", "сол_тазарт": "lstrip", "кіші_әріп": "lower", "бас_әріп": "upper",
    "басталады": "startswith", "аяқталады": "endswith", "табу": "find", "пішімде": "format",
    "кодта": "encode", "декодта": "decode", "жолдарға_бөл": "splitlines",
    "әріп_пе": "isalpha", "сан_ба": "isdigit", "бос_орын_ба": "isspace",
    # файл
    "оқы": "read", "жаз": "write", "жап": "close", "жолдарды_оқы": "readlines", "жолды_оқы": "readline",
}


def py_name(name):
    return SPECIAL_NAMES.get(name, name)


ATTR_HELPER = "__qaz_attr__"


BINOPS = {
    "+": ast.Add, "-": ast.Sub, "*": ast.Mult, "/": ast.Div, "//": ast.FloorDiv,
    "%": ast.Mod, "@": ast.MatMult, "**": ast.Pow,
    "&": ast.BitAnd, "|": ast.BitOr, "^": ast.BitXor, "<<": ast.LShift, ">>": ast.RShift,
}
AUGOPS = {op + "=": cls for op, cls in BINOPS.items()}
CMPOPS = {"<": ast.Lt, ">": ast.Gt, "==": ast.Eq, "!=": ast.NotEq, "<=": ast.LtE, ">=": ast.GtE}


class Parser:
    def __init__(self, source, filename="<qaz>"):
        self.source = source
        self.filename = filename
        self.lines = source.splitlines()
        self.tokens = tokenize(source, filename)
        self.pos = 0
        self.in_class = False

    # ---- көмекші әдістер ----
    @property
    def tok(self):
        return self.tokens[self.pos]

    def peek(self, k=1):
        return self.tokens[min(self.pos + k, len(self.tokens) - 1)]

    def advance(self):
        t = self.tokens[self.pos]
        self.pos += 1
        return t

    def check(self, kind, value=None, tok=None):
        t = tok or self.tok
        return t.kind == kind and (value is None or t.value == value)

    def check_op(self, *ops):
        return self.tok.kind == "OP" and self.tok.value in ops

    def check_kw(self, *words):
        return self.tok.kind == "KEYWORD" and self.tok.value in words

    def accept(self, kind, value=None):
        if self.check(kind, value):
            return self.advance()
        return None

    def error(self, message, tok=None):
        t = tok or self.tok
        text = self.lines[t.line - 1] if 0 < t.line <= len(self.lines) else ""
        raise QazSyntaxError(message, t.line, t.col, self.filename, text)

    def describe(self, t):
        if t.kind == "NEWLINE":
            return "жол соңы"
        if t.kind == "EOF":
            return "файл соңы"
        if t.kind in ("INDENT", "DEDENT"):
            return "шегініс"
        return f"«{t.value}»"

    def expect(self, kind, value=None, what=None):
        if self.check(kind, value):
            return self.advance()
        need = what or (f"«{value}»" if value else kind)
        self.error(f"{need} күтілді, бірақ {self.describe(self.tok)} табылды")

    def expect_op(self, op):
        return self.expect("OP", op)

    def raw_name(self):
        # Нүктеден кейін кілт сөздер де атрибут атауы бола алады (сн.біріктір т.б.)
        t = self.tok
        if t.kind in ("NAME", "KEYWORD"):
            self.advance()
            return t.value
        return self.name()

    def name(self):
        t = self.tok
        if t.kind == "NAME":
            self.advance()
            return py_name(t.value)
        if t.kind == "KEYWORD":
            self.error(f"«{t.value}» кілт сөз, оны атау ретінде қолдануға болмайды")
        self.error(f"атау күтілді, бірақ {self.describe(t)} табылды")

    def loc(self, node, tok):
        node.lineno = tok.line
        node.col_offset = tok.col
        node.end_lineno = tok.line
        node.end_col_offset = tok.col
        return node

    # ---- модуль және блоктар ----
    def parse_module(self):
        body = []
        while not self.check("EOF"):
            if self.accept("NEWLINE"):
                continue
            if self.check("INDENT"):
                self.error("күтпеген шегініс")
            body.extend(self.statement())
        mod = ast.Module(body=body, type_ignores=[])
        ast.fix_missing_locations(mod)
        return mod

    def block(self):
        self.expect_op(":")
        if not self.accept("NEWLINE"):
            stmts = self.simple_statement()
            return stmts
        if not self.accept("INDENT"):
            self.error("блок үшін шегініс күтілді")
        body = []
        while not self.check("DEDENT") and not self.check("EOF"):
            if self.accept("NEWLINE"):
                continue
            body.extend(self.statement())
        self.accept("DEDENT")
        return body

    # ---- нұсқаулықтар ----
    def statement(self):
        t = self.tok
        if self.check_op("@"):
            # Безендіргіштер (декораторлар): @сипат
            decorators = []
            while self.accept("OP", "@"):
                decorators.append(self.postfix())
                self.expect("NEWLINE", what="жол соңы")
                while self.accept("NEWLINE"):
                    pass
            if not self.check_kw("анықта", "сынып"):
                self.error("безендіргіштен кейін «анықта» немесе «сынып» күтілді")
            node = self.def_stmt() if self.check_kw("анықта") else self.class_stmt()
            node.decorator_list = decorators
            return [node]
        if t.kind == "KEYWORD":
            handler = {
                "егер": self.if_stmt, "әзірге": self.while_stmt, "әр": self.for_stmt,
                "анықта": self.def_stmt, "сынып": self.class_stmt, "бірге": self.with_stmt,
                "байқа": self.try_stmt,
            }.get(t.value)
            if handler:
                return [handler()]
        return self.simple_statement()

    def simple_statement(self):
        stmts = [self.small_statement()]
        while self.accept("OP", ";"):
            if self.check("NEWLINE"):
                break
            stmts.append(self.small_statement())
        if not self.check("EOF"):
            self.expect("NEWLINE", what="жол соңы")
        return stmts

    def small_statement(self):
        t = self.tok
        if t.kind == "KEYWORD":
            v = t.value
            if v == "қайтар":
                self.advance()
                value = None
                if not self.check("NEWLINE") and not self.check_op(";") and not self.check("EOF"):
                    value = self.exprlist()
                return self.loc(ast.Return(value=value), t)
            if v == "бер":
                self.advance()
                value = None
                if not self.check("NEWLINE") and not self.check("EOF"):
                    value = self.exprlist()
                return self.loc(ast.Expr(self.loc(ast.Yield(value=value), t)), t)
            if v == "тоқта":
                self.advance()
                return self.loc(ast.Break(), t)
            if v == "жалғастыр":
                self.advance()
                return self.loc(ast.Continue(), t)
            if v == "өткіз":
                self.advance()
                return self.loc(ast.Pass(), t)
            if v == "көтер":
                self.advance()
                exc = None if self.check("NEWLINE") else self.expr()
                return self.loc(ast.Raise(exc=exc, cause=None), t)
            if v == "тексер":
                self.advance()
                test = self.expr()
                msg = self.expr() if self.accept("OP", ",") else None
                return self.loc(ast.Assert(test=test, msg=msg), t)
            if v == "жаһандық":
                self.advance()
                names = [self.name()]
                while self.accept("OP", ","):
                    names.append(self.name())
                return self.loc(ast.Global(names=names), t)
            if v == "қолдан":
                self.advance()
                names = [self.import_alias()]
                while self.accept("OP", ","):
                    names.append(self.import_alias())
                return self.loc(ast.Import(names=names), t)
            if v == "бастап":
                # бастап модуль қолдан а, б ретінде в
                self.advance()
                module = self.dotted_name()
                self.expect("KEYWORD", "қолдан")
                names = []
                if self.accept("OP", "*"):
                    names.append(ast.alias(name="*", asname=None))
                else:
                    paren = self.accept("OP", "(")
                    names.append(self.import_alias(dotted=False))
                    while self.accept("OP", ","):
                        if paren and self.check_op(")"):
                            break
                        names.append(self.import_alias(dotted=False))
                    if paren:
                        self.expect_op(")")
                return self.loc(ast.ImportFrom(module=module, names=names, level=0), t)
        return self.expr_statement()

    def dotted_name(self):
        parts = [self.name()]
        while self.accept("OP", "."):
            parts.append(self.name())
        return ".".join(parts)

    def import_alias(self, dotted=True):
        name = self.dotted_name() if dotted else self.name()
        asname = self.name() if self.accept("KEYWORD", "ретінде") else None
        return ast.alias(name=name, asname=asname)

    def expr_statement(self):
        t = self.tok
        first = self.exprlist()
        if self.check_op("="):
            targets = [first]
            while self.accept("OP", "="):
                targets.append(self.exprlist())
            value = targets.pop()
            for tg in targets:
                self.to_store(tg)
            return self.loc(ast.Assign(targets=targets, value=value), t)
        if self.tok.kind == "OP" and self.tok.value in AUGOPS:
            op = AUGOPS[self.advance().value]
            self.to_store(first)
            if isinstance(first, ast.Tuple):
                self.error("бірнеше атауға бірден толықтырып меншіктеуге болмайды", t)
            value = self.exprlist()
            return self.loc(ast.AugAssign(target=first, op=op(), value=value), t)
        return self.loc(ast.Expr(value=first), t)

    def to_store(self, node):
        if hasattr(node, "qaz_attr"):
            obj, raw = node.qaz_attr
            new = ast.Attribute(value=obj, attr=raw, ctx=ast.Store())
            ast.copy_location(new, node)
            node.__class__ = ast.Attribute
            node.__dict__.clear()
            node.__dict__.update(new.__dict__)
            return
        if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
            node.ctx = ast.Store()
        elif isinstance(node, (ast.Tuple, ast.List)):
            node.ctx = ast.Store()
            for e in node.elts:
                self.to_store(e)
        elif isinstance(node, ast.Starred):
            node.ctx = ast.Store()
            self.to_store(node.value)
        else:
            self.error("бұл өрнекке мән меншіктеуге болмайды",
                       type("T", (), {"line": node.lineno, "col": node.col_offset})())

    def if_stmt(self):
        t = self.advance()   # егер
        test = self.expr()
        body = self.block()
        orelse = []
        if self.check_kw("әйтпесе"):
            et = self.advance()
            if self.check_kw("егер"):
                orelse = [self.if_stmt()]   # әйтпесе егер ... (elif)
            else:
                orelse = self.block()
        return self.loc(ast.If(test=test, body=body, orelse=orelse), t)

    def while_stmt(self):
        t = self.advance()
        test = self.expr()
        body = self.block()
        orelse = []
        if self.accept("KEYWORD", "әйтпесе"):
            orelse = self.block()
        return self.loc(ast.While(test=test, body=body, orelse=orelse), t)

    def target_list(self):
        t = self.tok
        items = [self.target()]
        trailing = False
        while self.accept("OP", ","):
            if self.check_kw("ішінде"):
                trailing = True
                break
            items.append(self.target())
        if len(items) == 1 and not trailing:
            node = items[0]
        else:
            node = self.loc(ast.Tuple(elts=items, ctx=ast.Store()), t)
        self.to_store(node)
        return node

    def target(self):
        if self.check_op("*"):
            t = self.advance()
            return self.loc(ast.Starred(value=self.postfix(), ctx=ast.Store()), t)
        return self.postfix()

    def for_stmt(self):
        t = self.advance()   # әр
        target = self.target_list()
        self.expect("KEYWORD", "ішінде")
        iter_ = self.exprlist()
        body = self.block()
        orelse = []
        if self.accept("KEYWORD", "әйтпесе"):
            orelse = self.block()
        return self.loc(ast.For(target=target, iter=iter_, body=body, orelse=orelse), t)

    def def_stmt(self):
        t = self.advance()   # анықта
        name = self.name()
        self.expect_op("(")
        args = self.parameters(")")
        self.expect_op(")")
        if self.accept("OP", "->"):
            self.expr()      # түр белгісі елеусіз
        saved, self.in_class = self.in_class, False
        body = self.block()
        self.in_class = saved
        return self.loc(ast.FunctionDef(name=name, args=args, body=body, decorator_list=[],
                                        returns=None, type_params=[]), t)

    def parameters(self, closer):
        posargs, defaults, kwonly, kw_defaults = [], [], [], []
        vararg = kwarg = None
        star_seen = False
        while not self.check_op(closer):
            if self.accept("OP", "**"):
                kwarg = ast.arg(arg=self.name())
            elif self.accept("OP", "*"):
                star_seen = True
                if self.check("NAME"):
                    vararg = ast.arg(arg=self.name())
            else:
                pt = self.tok
                a = ast.arg(arg=self.name())
                default = None
                if self.accept("OP", "="):
                    default = self.expr()
                if star_seen:
                    kwonly.append(a)
                    kw_defaults.append(default)
                else:
                    if default is None and defaults:
                        self.error("әдепкі мәні жоқ параметр әдепкі мәні бар параметрден кейін тұра алмайды", pt)
                    posargs.append(a)
                    if default is not None:
                        defaults.append(default)
            if not self.accept("OP", ","):
                break
        return ast.arguments(posonlyargs=[], args=posargs, vararg=vararg, kwonlyargs=kwonly,
                             kw_defaults=kw_defaults, kwarg=kwarg, defaults=defaults)

    def class_stmt(self):
        t = self.advance()   # сынып
        name = self.name()
        bases, keywords = [], []
        if self.accept("OP", "("):
            bases, keywords = self.call_args()
            self.expect_op(")")
        saved, self.in_class = self.in_class, True
        body = self.block()
        self.in_class = saved
        return self.loc(ast.ClassDef(name=name, bases=bases, keywords=keywords, body=body,
                                     decorator_list=[], type_params=[]), t)

    def with_stmt(self):
        t = self.advance()   # бірге
        items = []
        while True:
            ctx = self.expr()
            var = None
            if self.accept("KEYWORD", "ретінде"):
                var = self.target()
                self.to_store(var)
            items.append(ast.withitem(context_expr=ctx, optional_vars=var))
            if not self.accept("OP", ","):
                break
        body = self.block()
        return self.loc(ast.With(items=items, body=body), t)

    def try_stmt(self):
        t = self.advance()   # байқа
        body = self.block()
        handlers = []
        while self.check_kw("қате"):
            ht = self.advance()
            typ = name = None
            if not self.check_op(":"):
                typ = self.expr()
                if self.accept("KEYWORD", "ретінде"):
                    name = self.name()
            handlers.append(self.loc(ast.ExceptHandler(type=typ, name=name, body=self.block()), ht))
        finalbody = []
        if self.check("NAME", "соңында"):
            self.advance()
            finalbody = self.block()
        if not handlers and not finalbody:
            self.error("«байқа» блогынан кейін «қате» блогы күтілді")
        return self.loc(ast.Try(body=body, handlers=handlers, orelse=[], finalbody=finalbody), t)

    # ---- өрнектер ----
    def exprlist(self):
        """а, б, в -> кортеж"""
        t = self.tok
        first = self.star_or_expr()
        if not self.check_op(","):
            return first
        items = [first]
        while self.accept("OP", ","):
            if self.check("NEWLINE") or self.check_op("=", ")", ":") or self.check("EOF") \
                    or (self.tok.kind == "OP" and self.tok.value in AUGOPS):
                break
            items.append(self.star_or_expr())
        return self.loc(ast.Tuple(elts=items, ctx=ast.Load()), t)

    def star_or_expr(self):
        if self.check_op("*"):
            t = self.advance()
            return self.loc(ast.Starred(value=self.or_expr(), ctx=ast.Load()), t)
        return self.expr()

    def expr(self):
        t = self.tok
        if self.check_kw("лямбда"):
            self.advance()
            args = self.parameters(":")
            self.expect_op(":")
            return self.loc(ast.Lambda(args=args, body=self.expr()), t)
        node = self.or_expr()
        if self.check_kw("егер"):
            # а егер шарт әйтпесе б
            self.advance()
            test = self.or_expr()
            self.expect("KEYWORD", "әйтпесе")
            orelse = self.expr()
            node = self.loc(ast.IfExp(test=test, body=node, orelse=orelse), t)
        return node

    def or_expr(self):
        t = self.tok
        values = [self.and_expr()]
        while self.accept("KEYWORD", "немесе"):
            values.append(self.and_expr())
        if len(values) == 1:
            return values[0]
        return self.loc(ast.BoolOp(op=ast.Or(), values=values), t)

    def and_expr(self):
        t = self.tok
        values = [self.not_expr()]
        while self.accept("KEYWORD", "және"):
            values.append(self.not_expr())
        if len(values) == 1:
            return values[0]
        return self.loc(ast.BoolOp(op=ast.And(), values=values), t)

    def not_expr(self):
        t = self.tok
        if self.check_kw("емес") and not self.check("KEYWORD", "ішінде", self.peek()):
            self.advance()
            return self.loc(ast.UnaryOp(op=ast.Not(), operand=self.not_expr()), t)
        return self.comparison()

    def comparison(self):
        t = self.tok
        left = self.bitor()
        ops, comps = [], []
        while True:
            if self.tok.kind == "OP" and self.tok.value in CMPOPS:
                ops.append(CMPOPS[self.advance().value]())
            elif self.check_kw("ішінде"):
                self.advance()
                ops.append(ast.In())
            elif self.check_kw("емес") and self.check("KEYWORD", "ішінде", self.peek()):
                self.advance()
                self.advance()
                ops.append(ast.NotIn())
            elif self.check_kw("бұл"):
                self.advance()
                ops.append(ast.IsNot() if self.accept("KEYWORD", "емес") else ast.Is())
            else:
                break
            comps.append(self.bitor())
        if not ops:
            return left
        return self.loc(ast.Compare(left=left, ops=ops, comparators=comps), t)

    def _binary(self, ops, nxt):
        t = self.tok
        node = nxt()
        while self.tok.kind == "OP" and self.tok.value in ops:
            op = self.advance().value
            node = self.loc(ast.BinOp(left=node, op=ops[op](), right=nxt()), t)
        return node

    def bitor(self):
        return self._binary({"|": ast.BitOr}, self.bitxor)

    def bitxor(self):
        return self._binary({"^": ast.BitXor}, self.bitand)

    def bitand(self):
        return self._binary({"&": ast.BitAnd}, self.shift)

    def shift(self):
        return self._binary({"<<": ast.LShift, ">>": ast.RShift}, self.arith)

    def arith(self):
        return self._binary({"+": ast.Add, "-": ast.Sub}, self.term)

    def term(self):
        return self._binary({"*": ast.Mult, "/": ast.Div, "//": ast.FloorDiv, "%": ast.Mod,
                             "@": ast.MatMult}, self.factor)

    def factor(self):
        t = self.tok
        if self.check_op("-", "+", "~"):
            op = {"-": ast.USub, "+": ast.UAdd, "~": ast.Invert}[self.advance().value]
            return self.loc(ast.UnaryOp(op=op(), operand=self.factor()), t)
        return self.power()

    def power(self):
        t = self.tok
        base = self.postfix()
        if self.accept("OP", "**"):
            return self.loc(ast.BinOp(left=base, op=ast.Pow(), right=self.factor()), t)
        return base

    def postfix(self):
        node = self.atom()
        while True:
            t = self.tok
            if self.accept("OP", "("):
                args, keywords = self.call_args()
                self.expect_op(")")
                node = self.loc(ast.Call(func=node, args=args, keywords=keywords), t)
            elif self.accept("OP", "["):
                node = self.loc(ast.Subscript(value=node, slice=self.subscript(), ctx=ast.Load()), t)
                self.expect_op("]")
            elif self.accept("OP", "."):
                node = self.attribute(node, t)
            else:
                return node

    def attribute(self, obj, t):
        raw = self.raw_name()
        if raw in METHOD_NAMES:
            # Кіріктірілген түрлердің әдістері орындау кезінде шешіледі:
            # нысанда қазақша атау болса соны, әйтпесе Python баламасын алады.
            node = self.loc(ast.Call(func=ast.Name(id=ATTR_HELPER, ctx=ast.Load()),
                                     args=[obj, ast.Constant(value=raw)], keywords=[]), t)
            node.qaz_attr = (obj, raw)
            return node
        return self.loc(ast.Attribute(value=obj, attr=py_name(raw), ctx=ast.Load()), t)

    def call_args(self):
        args, keywords = [], []
        while not self.check_op(")"):
            t = self.tok
            if self.accept("OP", "**"):
                keywords.append(ast.keyword(arg=None, value=self.expr()))
            elif self.accept("OP", "*"):
                args.append(self.loc(ast.Starred(value=self.expr(), ctx=ast.Load()), t))
            elif self.check("NAME") and self.check("OP", "=", self.peek()):
                name = self.name()
                self.advance()
                keywords.append(ast.keyword(arg=name, value=self.expr()))
            else:
                if keywords:
                    self.error("позициялық аргумент атаулы аргументтен кейін тұра алмайды")
                value = self.expr()
                if self.check_kw("әр"):
                    value = self.comprehension(ast.GeneratorExp, value, t)
                args.append(value)
            if not self.accept("OP", ","):
                break
        return args, keywords

    def subscript(self):
        t = self.tok
        items = [self.slice_item()]
        while self.accept("OP", ","):
            if self.check_op("]"):
                break
            items.append(self.slice_item())
        if len(items) == 1:
            return items[0]
        return self.loc(ast.Tuple(elts=items, ctx=ast.Load()), t)

    def slice_item(self):
        t = self.tok
        lower = upper = step = None
        if self.check_op("..."):
            self.advance()
            return self.loc(ast.Constant(value=Ellipsis), t)
        if not self.check_op(":"):
            lower = self.expr()
            if not self.check_op(":"):
                return lower
        self.expect_op(":")
        if not self.check_op(":", ",", "]"):
            upper = self.expr()
        if self.accept("OP", ":"):
            if not self.check_op(",", "]"):
                step = self.expr()
        return self.loc(ast.Slice(lower=lower, upper=upper, step=step), t)

    def comprehension(self, kind, elt, t, value=None):
        generators = []
        while self.accept("KEYWORD", "әр"):
            target = self.target_list()
            self.expect("KEYWORD", "ішінде")
            iter_ = self.or_expr()
            ifs = []
            while self.accept("KEYWORD", "егер"):
                ifs.append(self.or_expr())
            generators.append(ast.comprehension(target=target, iter=iter_, ifs=ifs, is_async=0))
        if kind is ast.DictComp:
            return self.loc(ast.DictComp(key=elt, value=value, generators=generators), t)
        return self.loc(kind(elt=elt, generators=generators), t)

    def atom(self):
        t = self.tok
        k = t.kind
        if k == "NAME":
            self.advance()
            return self.loc(ast.Name(id=py_name(t.value), ctx=ast.Load()), t)
        if k == "NUMBER":
            self.advance()
            text = t.value.replace("_", "")
            value = float(text) if any(c in text for c in ".e") else int(text)
            return self.loc(ast.Constant(value=value), t)
        if k in ("STRING", "FSTRING"):
            parts = []
            while self.check("STRING") or self.check("FSTRING"):
                parts.append(self.advance())
            if all(p.kind == "STRING" for p in parts):
                return self.loc(ast.Constant(value="".join(self.string_value(p) for p in parts)), t)
            values = []
            for p in parts:
                if p.kind == "STRING":
                    values.append(ast.Constant(value=self.string_value(p)))
                else:
                    values.extend(self.fstring(p))
            return self.loc(ast.JoinedStr(values=values), t)
        if k == "KEYWORD":
            consts = {"шын": True, "жалған": False, "бос": None}
            if t.value in consts:
                self.advance()
                return self.loc(ast.Constant(value=consts[t.value]), t)
        if k == "OP":
            if t.value == "(":
                self.advance()
                if self.accept("OP", ")"):
                    return self.loc(ast.Tuple(elts=[], ctx=ast.Load()), t)
                first = self.star_or_expr()
                if self.check_kw("әр"):
                    node = self.comprehension(ast.GeneratorExp, first, t)
                    self.expect_op(")")
                    return node
                if self.accept("OP", ")"):
                    return first
                items = [first]
                while self.accept("OP", ","):
                    if self.check_op(")"):
                        break
                    items.append(self.star_or_expr())
                self.expect_op(")")
                return self.loc(ast.Tuple(elts=items, ctx=ast.Load()), t)
            if t.value == "[":
                self.advance()
                if self.accept("OP", "]"):
                    return self.loc(ast.List(elts=[], ctx=ast.Load()), t)
                first = self.star_or_expr()
                if self.check_kw("әр"):
                    node = self.comprehension(ast.ListComp, first, t)
                    self.expect_op("]")
                    return node
                items = [first]
                while self.accept("OP", ","):
                    if self.check_op("]"):
                        break
                    items.append(self.star_or_expr())
                self.expect_op("]")
                return self.loc(ast.List(elts=items, ctx=ast.Load()), t)
            if t.value == "{":
                self.advance()
                if self.accept("OP", "}"):
                    return self.loc(ast.Dict(keys=[], values=[]), t)
                key = self.expr()
                if not self.accept("OP", ":"):
                    if self.check_kw("әр"):
                        node = self.comprehension(ast.SetComp, key, t)
                        self.expect_op("}")
                        return node
                    items = [key]
                    while self.accept("OP", ","):
                        if self.check_op("}"):
                            break
                        items.append(self.expr())
                    self.expect_op("}")
                    return self.loc(ast.Set(elts=items), t)
                value = self.expr()
                if self.check_kw("әр"):
                    node = self.comprehension(ast.DictComp, key, t, value)
                    self.expect_op("}")
                    return node
                keys, values = [key], [value]
                while self.accept("OP", ","):
                    if self.check_op("}"):
                        break
                    keys.append(self.expr())
                    self.expect_op(":")
                    values.append(self.expr())
                self.expect_op("}")
                return self.loc(ast.Dict(keys=keys, values=values), t)
            if t.value == "...":
                self.advance()
                return self.loc(ast.Constant(value=Ellipsis), t)
        if k == "KEYWORD":
            self.error(f"«{t.value}» кілт сөзі бұл жерде тұра алмайды")
        self.error(f"өрнек күтілді, бірақ {self.describe(t)} табылды")

    def string_value(self, tok):
        try:
            return ast.literal_eval(tok.value)
        except (SyntaxError, ValueError):
            self.error("жол дұрыс жазылмаған", tok)

    def fstring(self, tok):
        """ф"сәлем {аты}!" -> JoinedStr бөліктері"""
        raw = tok.value
        q = raw[:3] if raw[:3] in ('"""', "'''") else raw[0]
        body = raw[len(q):-len(q)]
        values, buf, i = [], "", 0
        while i < len(body):
            c = body[i]
            if c == "{" and body[i:i + 2] == "{{":
                buf += "{"
                i += 2
            elif c == "}" and body[i:i + 2] == "}}":
                buf += "}"
                i += 2
            elif c == "{":
                if buf:
                    values.append(ast.Constant(value=ast.literal_eval(q + buf + q)))
                    buf = ""
                depth, j, spec_at = 1, i + 1, None
                while j < len(body) and depth:
                    if body[j] in "([{":
                        depth += 1
                    elif body[j] in ")]}":
                        depth -= 1
                    elif body[j] == ":" and depth == 1 and spec_at is None:
                        spec_at = j
                    j += 1
                if depth:
                    self.error("ф-жолда «}» жетіспейді", tok)
                inner_end = j - 1
                code = body[i + 1:spec_at if spec_at is not None else inner_end]
                spec = body[spec_at + 1:inner_end] if spec_at is not None else None
                sub = Parser(code.strip(), self.filename)
                expr = sub.expr()
                spec_node = ast.JoinedStr(values=[ast.Constant(value=spec)]) if spec else None
                values.append(ast.FormattedValue(value=expr, conversion=-1, format_spec=spec_node))
                i = j
            else:
                buf += c
                i += 1
        if buf:
            values.append(ast.Constant(value=ast.literal_eval(q + buf + q)))
        return values


def parse(source, filename="<qaz>"):
    return Parser(source, filename).parse_module()
