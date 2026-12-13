"""The tool: extracting the program from a model output and running it in a sandbox"""
from __future__ import annotations

import ast
import builtins
import decimal
import math
import re
import signal
from decimal import Decimal
from fractions import Fraction

from .eval import canon_value


CODE_RE = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)


def extract_code(text: str) -> str | None:
    """The program in the model output: the last ```python block that sets `answer` (or the last block)"""
    if not text:
        return None
    blocks = CODE_RE.findall(text)
    if not blocks:  # unclosed block (hit max_new_tokens) or bare code
        m = re.search(r"```(?:python|py|Python)?[ \t]*\n(.*)$", text, re.S)
        if m:
            blocks = [m.group(1)]
        elif re.search(r"^\s*answer\s*=", text, re.M):
            blocks = [text]
    if not blocks:
        return None
    with_answer = [b for b in blocks if re.search(r"\banswer\s*=", b)]
    return (with_answer or blocks)[-1].strip()


_ALLOWED_MODULES = {"math", "fractions", "decimal", "statistics", "itertools", "functools"}


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in _ALLOWED_MODULES:
        raise ImportError(f"import of {name} is not allowed")
    return builtins.__import__(name, globals, locals, fromlist, level)


_SAFE_BUILTINS = {
    k: getattr(builtins, k)
    for k in ("abs all any bool dict divmod enumerate filter float int isinstance len list map max min pow "
              "range reversed round set sorted str sum tuple zip ValueError ZeroDivisionError "
              "ArithmeticError Exception TypeError IndexError KeyError").split()
}


_SAFE_BUILTINS["__import__"] = _safe_import


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout("the program ran too long")


def _check_ast(code: str):
    """Rejects programs that could hang inside C code (huge powers) or import other modules"""
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            r = node.right
            if isinstance(r, ast.BinOp) and isinstance(r.op, ast.Pow):
                raise ValueError("nested power is not allowed")
            if isinstance(r, ast.Constant) and isinstance(r.value, (int, float)) and abs(r.value) > 1000:
                raise ValueError("power is too large")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
            if (mod or "").split(".")[0] not in _ALLOWED_MODULES:
                raise ImportError(f"import of {mod} is not allowed")


def run_code(code: str | None, timeout: float = 2.0) -> dict:
    """The tool: runs the model's program in a restricted namespace (math, Fraction, Decimal only).

    Returns {'ok', 'answer' (canonical str or None), 'raw', 'error'}. The answer is the variable
    `answer` (or the last printed value). Its Python type gives the format: Fraction -> a/b,
    Decimal -> 17.7, int -> 1220.
    """
    res = {"ok": False, "answer": None, "raw": None, "error": None, "type": None, "float_vars": []}
    if not code:
        res["error"] = "no code block in the output"
        return res
    printed = []

    def _print(*a, **k):
        printed.append(" ".join(str(x) for x in a))

    env = {"__builtins__": {**_SAFE_BUILTINS, "print": _print}, "math": math, "Fraction": Fraction,
           "Decimal": Decimal, "gcd": math.gcd, "lcm": math.lcm, "isqrt": math.isqrt}
    use_alarm = hasattr(signal, "setitimer")
    try:
        _check_ast(code)
        decimal.setcontext(decimal.Context(prec=50))
        if use_alarm:
            try:
                old = signal.signal(signal.SIGALRM, _alarm)
                signal.setitimer(signal.ITIMER_REAL, timeout)
            except ValueError:  # not in the main thread
                use_alarm = False
        try:
            exec(compile(code, "<model>", "exec"), env)
        finally:
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, old)
        val = env.get("answer", None)
        if val is None and printed:
            val = printed[-1]
        res["raw"] = repr(val)[:80]
        res["type"] = type(val).__name__
        res["float_vars"] = sorted(k for k, v in env.items() if isinstance(v, float) and not k.startswith("__"))
        res["answer"] = canon_value(val)
        res["ok"] = res["answer"] is not None
        if not res["ok"]:
            res["error"] = "the variable answer is missing" if val is None else f"answer is not a number: {res['raw']}"
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001  (model code may raise anything)
        res["error"] = f"{type(e).__name__}: {str(e)[:150]}"
    finally:
        decimal.setcontext(decimal.Context(prec=50))
    return res


def is_hardcoded(code: str, answer: str, statement: str) -> bool:
    """True if a program just writes the gold answer as a number that is not in the statement"""
    if re.search(rf"answer\s*=\s*\(?\s*{re.escape(answer)}\s*\)?\s*(#.*)?$", code, re.M):
        return True
    code_nums = set(re.findall(r"\d+(?:\.\d+)?", code))
    stmt_nums = {x.replace(",", ".") for x in re.findall(r"\d+(?:,\d+)?", statement)}
    return len(answer.replace("/", "")) >= 2 and answer in code_nums and answer not in stmt_nums
