"""Own generator of grade-5 problems with reference Python programs (synthetic SFT data).

Written by hand from the phrasing of train.csv (it does not use the dataset original generators).
Every template has
    text  - statement with slots: {a} number, {d1} decimal ("5,7"), {nums:and} / {nums:units:см} lists,
            {a~стілець|стільці|стільців} - noun that agrees with the number a;
    prog  - the reference program (what the model should learn to write);
    gen   - draws numbers that give a "nice" answer.
The answer of a synthetic problem is the result of running its program with mathslm.run_code.

The same templates can parse a statement back (Tpl.parse); check_on_train() uses this to show that
the reference programs reproduce the gold answers of train.csv. The templates are in templates.py.
"""
from __future__ import annotations

import random
import re

from .tool import run_code

SKILL_TITLES = {
    'AVG': 'Середнє арифметичне',
    'D-ADD': 'Додавання десяткових дробів',
    'D-MUL10': 'Множення й ділення десяткових на 10, 100, 1000',
    'D-SUB': 'Віднімання десяткових дробів',
    'EQ-ADD-SUB': 'Рівняння: додавання й віднімання',
    'EQ-MUL': 'Рівняння: множення й ділення',
    'F-MIXED': 'Неправильний дріб і мішане число',
    'F-REDUCE': 'Скорочення дробів',
    'G-AREA': 'Площа прямокутника й квадрата',
    'G-PERIM': 'Периметр прямокутника й квадрата',
    'G-VOL': "Об'єм прямокутного паралелепіпеда",
    'MOTION': 'Задачі на рух',
    'N-ADD-MULTI': 'Додавання багатоцифрових чисел стовпчиком',
    'N-DIV-MULTI': 'Ділення багатоцифрового числа на число',
    'N-DIVREM': 'Ділення з остачею',
    'N-DIVTEST': 'Ознаки подільності',
    'N-GCD': 'Найбільший спільний дільник',
    'N-LCM': 'Найменше спільне кратне',
    'N-MUL-MULTI': 'Множення багатоцифрового числа на одноцифрове й двоцифрове',
    'N-ORDER': 'Порядок дій у виразах з додаванням і множенням',
    'N-POWER': 'Степінь числа',
    'N-ROUND': 'Округлення натуральних чисел',
    'N-SUB-MULTI': 'Віднімання багатоцифрових чисел стовпчиком',
    'P-PCT': 'Відсотки',
    'U-LEN': 'Одиниці довжини: від міліметра до кілометра',
    'U-MASS': 'Одиниці маси: грам, кілограм, центнер, тонна',
    'U-TIME': 'Одиниці часу: секунда, хвилина, година, доба',
    'WORD-1': 'Текстові задачі в одну дію',
    'WORD-2': 'Текстові задачі у дві дії',
}

SLOT_RE = re.compile(r"\{(\w+)(?:~([^}]+)|:(and|units|comma)(?::([^}]+))?)?}")


def plural(n: int, forms) -> str:
    """Ukrainian noun form after a number: (1, 2-4, 5+) e.g. ('стілець', 'стільці', 'стільців')"""
    if isinstance(forms, str):
        forms = forms.split("|")
    n = abs(int(n)) % 100
    if 11 <= n <= 14:
        return forms[2]
    n %= 10
    return forms[0] if n == 1 else forms[1] if 2 <= n <= 4 else forms[2]


def lit(v) -> str:
    """Slot value -> Python literal for the program (decimals -> Decimal("5.7"))"""
    if isinstance(v, list):
        return "[" + ", ".join(lit(x) for x in v) + "]"
    if isinstance(v, str):
        return f'Decimal("{v.replace(",", ".")}")' if "," in v else str(int(v))
    return str(v)


def is_int(v) -> bool:
    return isinstance(v, int) or (isinstance(v, str) and "," not in v)


class Tpl:
    def __init__(self, skill, text, prog, gen, kinds=("int",), weight=1.0, extra=False):
        self.skill, self.text, self.prog, self.gen = skill, text, prog, gen
        self.kinds, self.weight, self.extra = set(kinds), weight, extra
        self._re = None

    # statement <-> values
    def render(self, v: dict) -> str:
        def sub(m):
            name, forms, lst, unit = m.groups()
            x = v[name]
            if forms:
                return plural(int(x), forms)
            if lst == "and":
                xs = [str(i) for i in x]
                return ", ".join(xs[:-1]) + " і " + xs[-1]
            if lst == "units":
                return ", ".join(f"{i} {unit}" for i in x)
            if lst == "comma":
                return ", ".join(str(i) for i in x)
            return str(x)

        return SLOT_RE.sub(sub, self.text)

    @property
    def regex(self):
        if self._re is None:
            parts, pos = [], 0
            for m in SLOT_RE.finditer(self.text):
                parts.append(re.escape(self.text[pos:m.start()]))
                name, forms, lst, unit = m.groups()
                if forms:
                    parts.append("(?:" + "|".join(re.escape(f) for f in forms.split("|")) + ")")
                elif lst == "and":
                    parts.append(rf"(?P<{name}>\d+(?:, \d+)* і \d+)")
                elif lst == "comma":
                    parts.append(rf"(?P<{name}>\d+(?:, \d+)*)")
                elif lst == "units":
                    u = re.escape(unit)
                    parts.append(rf"(?P<{name}>\d+ {u}(?:, \d+ {u})*)")
                elif name.startswith("d"):
                    parts.append(rf"(?P<{name}>\d+(?:,\d+)?)")
                else:
                    parts.append(rf"(?P<{name}>\d+)")
                pos = m.end()
            parts.append(re.escape(self.text[pos:]))
            self._re = re.compile("".join(parts))
        return self._re

    def parse(self, statement: str) -> dict | None:
        m = self.regex.fullmatch(statement.strip())
        if not m:
            return None
        v = {}
        for k, x in m.groupdict().items():
            if re.fullmatch(r"\d+", x):
                v[k] = int(x)
            elif re.fullmatch(r"\d+,\d+", x):
                v[k] = x
            else:
                v[k] = [int(i) for i in re.findall(r"\d+", x)]
        return v

    def program(self, v: dict) -> str:
        if callable(self.prog):
            return self.prog(v).strip()
        return self.prog.format(**{k: lit(x) for k, x in v.items()}).strip()

    def sample(self, rng: random.Random, tries: int = 50):
        for _ in range(tries):
            v = self.gen(rng)
            if v is None:
                continue
            code = self.program(v)
            r = run_code(code)
            if not r["ok"]:
                continue
            a = r["answer"]
            kind = "frac" if "/" in a else "dec" if "." in a else "int"
            if kind not in self.kinds or a.startswith("-") or a == "0":
                continue
            return self.render(v), code, a
        return None


TEMPLATES: list[Tpl] = []


def T(skill, text, prog, gen, **kw):
    TEMPLATES.append(Tpl(skill, text, prog, gen, **kw))


def templates(skill: str | None = None, include_extra: bool = True) -> list[Tpl]:
    return [t for t in TEMPLATES if (skill is None or t.skill == skill) and (include_extra or not t.extra)]


def match(statement: str, skill: str | None = None):
    """First template that parses the statement: (template, values) or (None, None)"""
    for t in templates(skill):
        v = t.parse(statement)
        if v is not None:
            return t, v
    return None, None


def check_on_train(train) -> "pd.DataFrame":  # noqa: F821
    """Runs the reference program of the matching template on every train row"""
    import pandas as pd

    rows = []
    for _, r in train.iterrows():
        t, v = match(r["statement"], r["skill"])
        code = t.program(v) if t else None
        res = run_code(code) if code else {"answer": None}
        rows.append({"id": r["id"], "skill": r["skill"], "matched": t is not None,
                     "correct": res["answer"] == r["answer"], "pred": res["answer"], "answer": r["answer"],
                     "statement": r["statement"], "code": code})
    return pd.DataFrame(rows)


def templates_used_by(df) -> set:
    """Templates that parse at least one statement of df (e.g. the train pool)"""
    return {match(s, k)[0] for s, k in zip(df["statement"], df["skill"])} - {None}


def generate_dataset(n_per_skill: int = 150, seed: int = 42, exclude=(), include_extra: bool = True,
                     skills=None, allowed=None) -> list[dict]:
    """Synthetic problems: {'id','skill','skill_title','statement','answer','code','source'}.

    exclude: statements that must not appear (validation / test statements, exact match).
    allowed: if given, only these templates (+ the extra ones) are used, e.g. templates_used_by(pool)
             so that phrasings seen only in validation stay unseen.
    """
    rng = random.Random(seed)
    exclude = set(s.strip() for s in exclude)
    out, seen = [], set()
    for skill in sorted(skills or {t.skill for t in TEMPLATES}):
        ts = [t for t in templates(skill, include_extra) if allowed is None or t in allowed or t.extra]
        if not ts:
            continue
        w = [t.weight for t in ts]
        got, tries = 0, 0
        while got < n_per_skill and tries < n_per_skill * 50:
            tries += 1
            t = rng.choices(ts, weights=w)[0]
            s = t.sample(rng)
            if s is None:
                continue
            statement, code, answer = s
            if statement in seen or statement in exclude:
                continue
            seen.add(statement)
            out.append({"id": f"syn{len(out):05d}", "skill": skill, "skill_title": SKILL_TITLES.get(skill, ""),
                        "statement": statement, "answer": answer, "code": code, "source": "synthetic"})
            got += 1
    return out


from . import templates as _templates