"""
cellab/rules/expression.py
--------------------------
Mini-limbaj de expresii SIGUR folosit de regula generală (GeneralRule).

Expresiile sunt scrise cu sintaxă Python restrânsă, de exemplu:

    count(FIRE) >= 1
    cell - (4 if cell >= 4 else 0) + sum(1 for x in neighbors if x >= 4)
    nb('S') in (AW_W, AB_E)

Expresia este parsată cu `ast`, apoi fiecare nod este verificat contra unei
liste albe (fără acces la atribute, fără indexare, fără lambda, fără nume
care încep cu '_'). Abia apoi este compilată și evaluată cu `__builtins__`
gol, deci nu se poate executa cod arbitrar.
"""

from __future__ import annotations

import ast

# Nodurile AST permise într-o expresie
_ALLOWED_NODES: tuple[type, ...] = (
    ast.Expression,
    ast.BoolOp, ast.And, ast.Or,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor,
    ast.UnaryOp, ast.Not, ast.USub, ast.UAdd, ast.Invert,
    ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.IfExp,
    ast.Call,
    ast.Name, ast.Load, ast.Store,
    ast.Constant,
    ast.Tuple, ast.List, ast.Set,
    ast.GeneratorExp, ast.ListComp, ast.comprehension,
)


class ExpressionError(ValueError):
    """Eroare de sintaxă sau de validare într-o expresie de regulă."""


class Expression:
    """O expresie compilată și validată, gata de evaluat pe un context."""

    def __init__(self, source: str | int | float):
        if isinstance(source, bool) or not isinstance(source, (str, int, float)):
            raise ExpressionError(f"Expresie invalidă: {source!r} (trebuie text sau număr).")
        self.source = str(source)

        try:
            tree = ast.parse(self.source.strip(), mode="eval")
        except SyntaxError as exc:
            raise ExpressionError(f"Eroare de sintaxă în expresia '{self.source}': {exc.msg}") from None

        local_names: set[str] = set()
        used_names: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_NODES):
                raise ExpressionError(
                    f"Construcție nepermisă în expresia '{self.source}': {type(node).__name__}"
                )
            if isinstance(node, ast.Name):
                if node.id.startswith("_"):
                    raise ExpressionError(f"Numele '{node.id}' nu este permis în expresii.")
                if isinstance(node.ctx, ast.Store):
                    local_names.add(node.id)
                else:
                    used_names.add(node.id)
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name):
                    raise ExpressionError(
                        f"În expresia '{self.source}' se pot apela doar funcții simple, ex. count(FIRE)."
                    )
                if node.keywords:
                    raise ExpressionError(f"Argumentele cu nume nu sunt permise: '{self.source}'.")

        # Numele "libere" = cele care trebuie să existe în context
        self.names: frozenset[str] = frozenset(used_names - local_names)
        self._code = compile(tree, f"<regula: {self.source}>", "eval")

    def evaluate(self, context: dict):
        """Evaluează expresia. `context` trebuie să conțină '__builtins__': {}."""
        try:
            return eval(self._code, context)  # noqa: S307 — AST validat mai sus
        except ZeroDivisionError:
            raise ExpressionError(f"Împărțire la zero în expresia '{self.source}'.") from None
        except NameError as exc:
            raise ExpressionError(f"Nume necunoscut în expresia '{self.source}': {exc}") from None

    def __repr__(self) -> str:
        return f"Expression({self.source!r})"
