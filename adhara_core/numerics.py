"""Bounded, non-executing arithmetic lexing for verification and offline updates."""


def _tokens(text: str):
    i = 0
    while i < len(text):
        c = text[i]
        start = i
        i += 1
        if c.isspace():
            continue
        if c.isdecimal():
            while i < len(text) and text[i].isdecimal():
                i += 1
            if i + 1 < len(text) and text[i] == "." and text[i+1].isdecimal():
                i += 2
                while i < len(text) and text[i].isdecimal():
                    i += 1
        yield text[start:i], start, i


def numbers(text: str) -> list[str]:
    out = []
    last, end = "", -1
    for tok, start, i in _tokens(text):
        if tok[0].isdecimal():
            sign = last if last in ("+", "-") and start == end else ""
            out.append(sign + tok)
        last, end = tok, i
    return out


def binary_examples(text: str):
    """Only simple, bounded integer expressions are eligible for practice."""
    run = []
    for tok, _, _ in _tokens(text + " " + chr(0)):
        if tok in ("+", "-", "*", "/", "%") or tok[0].isdecimal():
            run.append(tok)
            continue
        if (len(run) == 3 and run[1] in ("+", "-", "*") and
                all(n.isdecimal() and len(n) <= 4 for n in (run[0], run[2]))):
            yield tuple(run)
        run.clear()


def equations(text: str):
    """Yield complete numeric equality steps, never evaluate prose."""
    tokens = [token for token, _, _ in _tokens(text)]
    start = 0
    for i, tok in enumerate(tokens):
        if tok == "=":
            j = i + 1
            if j < len(tokens) and tokens[j] in ("+", "-"):
                j += 1
            if 3 <= i - start <= 64 and j < len(tokens) and tokens[j][0].isdecimal():
                yield " ".join(tokens[start:i]), "".join(tokens[i+1:j+1])
            start = i + 1
        elif not tok[0].isdecimal() and tok not in ("+", "-", "*", "/", "%"):
            start = i + 1
