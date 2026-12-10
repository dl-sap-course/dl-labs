"""Turn the plain-text formulas of the handouts into LaTeX, so that the guided slides can typeset them.

The handouts are Markdown that must read well as plain text, so formulas are written between
backticks the way one would type them: `y = vy T - g T^2 / 2`, `exp(-energy)`, `h_t = a * h_{t-1}`.
Backticks also hold commands, file names and code. ``is_formula`` tells the two apart, and
``to_latex`` converts a formula. Anything doubtful stays code: a formula shown as code is ugly,
code shown as a formula is wrong.
"""
import re

FUNCTIONS = {"sin", "cos", "tan", "tanh", "exp", "ln", "log", "min", "max", "arg"}
OPERATORS = {"sigmoid", "relu", "onehot", "softmax", "sign"}          # named functions, set upright: sigmoid(w · x), not the product of seven letters
GREEK = {"pi", "sigma", "alpha", "beta", "gamma", "lambda", "theta", "eta", "mu", "epsilon", "delta", "omega"}
CODE_HINTS = re.compile(r"(--|#|;|/[a-z_]|\.(py|png|json|md|pt|csv|svg|wav|html)\b|::|\b(python|pip|git|cd|import|def|torch|dllabs|runs|True|False|None)\b|[a-z]+_[a-z]{2,}|\(\)|\[|\{\}|==|[a-z]\.[a-z])")


def is_formula(text: str) -> bool:
    """A formula has an operator or a function applied to something, and nothing that marks it as code or a file."""
    text = text.strip()
    if re.fullmatch(r"\[-?[\d.]+(, ?-?[\d.]+)+\](\^\d)?", text):                 # an interval or a vector of numbers: [0, 1], [-1, 1]^2, [1, -1]
        return True
    if re.fullmatch(r"∇[a-zA-Z](\([a-zA-Z0-9]\))?", text):                        # a gradient: ∇f, ∇f(p)
        return True
    if not text or CODE_HINTS.search(text) or len(text) > 90:
        return False
    text = re.sub(r"[α-ωΑ-Ω]", "x", text)                                       # a Greek letter is a variable like any other: η, 2 / η
    if re.fullmatch(r"\(?-?[\d.]+(, ?-?[\d.]+)+\)?", text):                    # a point or a list of numbers: (3, 4)
        return True
    if text == "dt":                                                            # the time step of a simulator, a symbol like T
        return True
    if re.fullmatch(r"[A-Za-z]|[a-z][xyz]|\(?[a-z][xyz0-9]?(, ?[a-z][xyz0-9]?)+\)?|[a-zA-Z]'{0,2}\([a-zA-Z0-9]( ?[a-zA-Z0-9])?(, ?[a-zA-Z0-9])*\)", text):      # a variable, or a function of one: w, u(t), f(R x)
        return True
    words = re.findall(r"[A-Za-z]{2,}", text)
    if len(words) > 4 and not re.search(r"[=^]", text):                         # a phrase, not a formula
        return False
    return bool(re.search(r"[=^<>+*·≈≠]|[\w)]\s+-\s+[\w(]|\d\s*/\s*\d|[a-z0-9)]\s+/\s+\(?[A-Za-z0-9]|\b(log|ln|exp)\s+([a-zA-Z](_\w+)?|\d+(\.\d+)?)$|\b(" + "|".join(FUNCTIONS | OPERATORS) + r")\(|\|[^|]+\||[a-z]''?\(|\bsqrt\(|\w\s+mod\s+\d|\b[a-zA-Z]_[a-zA-Z0-9{]|'", text))


def to_latex(text: str) -> str:
    out, i, text = [], 0, text.strip()
    token = re.compile(r"\s+|<-|>=|<=|!=|\d+(?:\.\d+)?(?:e-?\d+)?|[A-Za-z]+\d*|'+|.")
    tokens = token.findall(text)
    while i < len(tokens):
        t = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if t.isspace():
            out.append(r"\," if out and re.fullmatch(r"[A-Za-z0-9}]+", out[-1][-1:] or "") and re.match(r"[A-Za-z\\(]", nxt or "") else " ")
        elif t == "∇":
            out.append(r"\nabla ")
        elif t == "<-":
            out.append(r"\leftarrow ")
        elif t in (">=", "<=", "!="):
            out.append({">=": r"\ge ", "<=": r"\le ", "!=": r"\ne "}[t])
        elif t in ("*", "·"):
            out.append(r"\cdot ")
        elif t in ("≈", "≠", "Σ"):
            out.append({"≈": r"\approx ", "≠": r"\ne ", "Σ": r"\sum"}[t])
        elif t == "^" or t == "_":
            group, depth, j = [], 0, i + 1                                       # the exponent or index: one token, or everything inside its brackets
            if j < len(tokens) and tokens[j] in "({":
                opening = tokens[j]
                closing = ")" if opening == "(" else "}"
                while j < len(tokens):
                    depth += tokens[j] == opening
                    depth -= tokens[j] == closing
                    group.append(tokens[j])
                    j += 1
                    if depth == 0:
                        break
                inner = to_latex("".join(group[1:-1]))
                out.append(f"{t}{{{inner if opening == '{' or t == '_' else '(' + inner + ')' if len(group) > 3 and t == '_' else inner}}}")
            else:
                if j < len(tokens) and tokens[j] == "-":
                    group.append("-")
                    j += 1
                if j < len(tokens):
                    group.append(tokens[j])
                    j += 1
                out.append(f"{t}{{{to_latex(''.join(group))}}}")
            i = j
            continue
        elif t == "sqrt" and nxt == "(":
            depth, j, group = 0, i + 1, []
            while j < len(tokens):
                depth += tokens[j] == "("
                depth -= tokens[j] == ")"
                group.append(tokens[j])
                j += 1
                if depth == 0:
                    break
            out.append(r"\sqrt{" + to_latex("".join(group[1:-1])) + "}")
            i = j
            continue
        elif re.fullmatch(r"[A-Za-z]+\d*", t):
            word, digits = re.fullmatch(r"([A-Za-z]+)(\d*)", t).groups()
            if word in FUNCTIONS:
                piece = "\\" + word if word != "arg" else r"\arg"
            elif word in OPERATORS:
                piece = r"\operatorname{" + word + "}"
            elif word == "mod" and not digits:
                piece = r"\bmod"                                                  # 2 x mod 1: the operator, not three letters
            elif word == "sum" and nxt == "_":
                piece = r"\sum"
            elif word in GREEK:
                piece = "\\" + word
            elif len(word) == 1:
                piece = word
            elif len(word) == 2 and word[1] in "xyz" and not digits:             # vx, vy: a component, written as an index
                piece = word[0] + "_{" + word[1] + "}"
            else:
                piece = r"\mathit{" + word + "}"                                 # a name such as "energy" or "decay", not a product of letters
            out.append(piece + (f"_{{{digits}}}" if digits and (len(word) <= 2 or word in FUNCTIONS) else digits) + (" " if piece.startswith("\\") and not piece.endswith("}") else ""))
        elif t in "%#&$":
            out.append("\\" + t)
        elif t == "{" or t == "}":
            out.append("\\" + t)
        elif t == "~":
            out.append(r"\sim ")
        else:
            out.append(t)
        i += 1
    return re.sub(r" {2,}", " ", "".join(out)).strip()
