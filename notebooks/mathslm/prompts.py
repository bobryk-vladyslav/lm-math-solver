"""Prompts: CoT and Program-of-Thought chats, hand-written examples, retrieval memory"""
from __future__ import annotations


import numpy as np

from .data import mask_numbers


COT_PROMPT = (
    "Розв'яжи задачу з математики для 5 класу. Міркуй покроково, а в останньому рядку напиши "
    "відповідь у форматі «Відповідь: <число>».\n\nЗадача: {statement}"
)


def cot_messages(row) -> list[dict]:
    return [{"role": "user", "content": COT_PROMPT.format(statement=row["statement"])}]


SYSTEM_POT = """Ти — уважний учитель математики 5 класу. Ти розв'язуєш задачу, пишучи коротку програму на Python, а програму виконує комп'ютер.
Правила:
1. Спершу в коментарях (#) коротко запиши, що відомо, що треба знайти і як.
2. Усі обчислення роби в коді, не рахуй у голові.
3. Десяткові дроби записуй як Decimal("2.5"). Ділення цілих чисел записуй як Fraction(a, b), а не через / чи float.
4. Округлення до десятків, сотень, тисяч: (n + крок // 2) // крок * крок.
5. math, Fraction і Decimal уже імпортовані.
6. Наприкінці присвой остаточну відповідь (одне число) змінній answer.
Відповідай лише одним блоком коду ```python ... ```"""


# Hand-written demonstrations on invented problems (not from train/test).
STATIC_SHOTS = [
    {"skill_title": "Віднімання десяткових дробів", "statement": "Обчисли: 12,7 - 4,85",
     "code": '# Віднімаємо десяткові дроби, тому записуємо їх через Decimal\nanswer = Decimal("12.7") - Decimal("4.85")'},
    {"skill_title": "Округлення натуральних чисел", "statement": "Округли число 73450 до тисяч.",
     "code": "# Округлюємо до тисяч: крок 1000\nn = 73450\nstep = 1000\nanswer = (n + step // 2) // step * step"},
    {"skill_title": "Текстові задачі у дві дії",
     "statement": "У коробці було 120 цукерок. Їх порівну розклали у 8 пакетів, а потім з одного пакета з'їли 6 цукерок. Скільки цукерок лишилося в цьому пакеті?",
     "code": "# 1) У кожному пакеті: 120 : 8\nper_bag = Fraction(120, 8)\n# 2) З одного пакета з'їли 6 цукерок\nanswer = per_bag - 6"},
    {"skill_title": "Одиниці довжини: від міліметра до кілометра", "statement": "Запиши в метрах: 7 км 40 м.",
     "code": "# 1 км = 1000 м\nanswer = 7 * 1000 + 40"},
]


def format_problem(row) -> str:
    title = row.get("skill_title", "") if hasattr(row, "get") else ""
    return (f"Тема: {title}\n" if title else "") + f"Задача: {row['statement']}"


def code_block(code: str) -> str:
    return f"```python\n{code.strip()}\n```"


def pot_messages(row, shots=(), system: str = SYSTEM_POT) -> list[dict]:
    """Program-of-Thought chat: solved examples as dialogue turns, then the task.

    The rules go into the first user turn (Gemma's template does the same with a system message),
    so the prompt looks the same for every model and later for fine-tuning.
    """
    turns = [(format_problem(s), code_block(s["code"])) for s in shots] + [(format_problem(row), None)]
    msgs = []
    for i, (q, a) in enumerate(turns):
        msgs.append({"role": "user", "content": f"{system}\n\n{q}" if i == 0 and system else q})
        if a is not None:
            msgs.append({"role": "assistant", "content": a})
    return msgs


class Memory:
    """Solved problems (statement + verified program); retrieve() gives the k most similar of the same skill.

    Similarity: TF-IDF over character n-grams of the statement with masked numbers. shape=True keeps
    integers and decimals apart; shape=False masks all numbers alike and takes one example per template.
    """

    def __init__(self, records: list[dict], shape: bool = False):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.shape = shape
        self.records = list(records)
        self.by_skill: dict[str, list[int]] = {}
        for i, r in enumerate(self.records):
            self.by_skill.setdefault(r["skill"], []).append(i)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.X = self.vec.fit_transform([mask_numbers(r["statement"], self.shape) for r in self.records])

    def __len__(self):
        return len(self.records)

    def retrieve(self, row, k: int = 3) -> list[dict]:
        idx = [i for i in self.by_skill.get(row["skill"], []) if self.records[i]["id"] != row.get("id")]
        if not idx:
            idx = [i for i in range(len(self.records)) if self.records[i]["id"] != row.get("id")]
        sims = (self.X[idx] @ self.vec.transform([mask_numbers(row["statement"], self.shape)]).T).toarray().ravel()
        out, seen = [], set()
        for j in np.argsort(-sims, kind="stable"):  # prefer different templates among the shots
            r = self.records[idx[j]]
            key = mask_numbers(r["statement"], self.shape)
            if not self.shape and key in seen and len(idx) > k:  # one example per template
                continue
            seen.add(key)
            out.append(r)
            if len(out) == k:
                break
        return out[::-1]  # the most similar example last, next to the question
