"""Layout for mathematical notation on the annotated slide."""

from dataclasses import dataclass
import re
from PIL import ImageFont


BRACKETS = re.compile(r"\[([^\[\]]+)\]")
NESTED_ROWS = re.compile(r"\[\s*(\[[^\[\]]+\](?:\s*,\s*\[[^\[\]]+\])+)\s*\]")


@dataclass(frozen=True)
class Matrix:
    rows: tuple
    spans: tuple



def plain_math(text):
    """Display common model-generated LaTeX as readable Unicode board text."""
    if not isinstance(text, str):
        return text
    text = text.replace("\\\\", "\\")
    text = text.replace(r"\(", "").replace(r"\)", "").replace("$$", "").strip("$")
    for _ in range(8):
        previous = text
        text = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^{}]*)\}",
                      lambda match: match[1], text)
        text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}",
                      lambda match: f"({match[1]})/({match[2]})", text)
        text = re.sub(r"\\sqrt\{([^{}]*)\}", lambda match: "√(" + match[1] + ")", text)
        if text == previous:
            break
    symbols = {
        "propto": "∝", "neq": "≠", "ne": "≠", "times": "×", "cdot": "·",
        "theta": "θ", "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ",
        "Delta": "Δ", "phi": "φ", "lambda": "λ", "mu": "μ", "pi": "π",
        "parallel": "∥", "perp": "⊥", "rightarrow": "→", "Rightarrow": "⇒",
        "leftarrow": "←", "Leftarrow": "⇐", "to": "→",
        "leq": "≤", "geq": "≥", "infty": "∞", "circ": "°",
        "sin": "sin", "cos": "cos", "tan": "tan", "left": "", "right": "",
        "quad": " ", "qquad": " ", "degree": "°",
    }
    text = re.sub(r"\\([A-Za-z]+)", lambda match: symbols.get(match[1], match[0]), text)
    text = text.replace("^°", "°").replace(r"\,", " ").replace(r"\;", " ").replace("\\ "," ").replace(r"\!", "")
    superscripts = str.maketrans("0123456789+-=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾")
    subscripts = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
    text = re.sub(r"\^\{([0-9+\-=()]+)\}|\^([0-9])",
                  lambda match: (match[1] or match[2]).translate(superscripts), text)
    text = re.sub(r"_\{([0-9+\-=()]+)\}|_([0-9])",
                  lambda match: (match[1] or match[2]).translate(subscripts), text)
    return " ".join(text.split())


def normalize_matrix_rows(text):
    """Convert a nested list of matrix rows to the annotation notation."""
    return NESTED_ROWS.sub(lambda match: "[" + "; ".join(BRACKETS.findall(match[1])) + "]", text)


def display_math(text):
    """Typeset common ASCII notation without changing the lesson's expressions."""
    text = plain_math(text)
    # Models emit both programming notation and LaTeX. Normalize them before
    # measuring, deduplicating or drawing any equation, not just selected rows.
    text = re.sub(r"(?<![A-Za-z])(?:\\sqrt|sqrt)\s*(?=[\[({\dA-Za-z])", "√", text)
    subscripts = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    text = re.sub(r"\b([xyzuvrabn])([0-9]+)\b",lambda m:m[1]+m[2].translate(subscripts),text)
    text = re.sub(r"\bmu0\b","μ₀",text)
    text = re.sub(r"(?<![A-Za-z])pi(?![A-Za-z])","π",text)
    text = re.sub(r"\bapprox\b","≈",text)
    text = re.sub(r"(?<=\d)\s+x\s*(?=\d)"," × ",text)
    superscripts = str.maketrans("0123456789+-","⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")
    text = re.sub(r"\^([+-]?\d+)",lambda match:match[1].translate(superscripts),text)
    if "=" in text or "√" in text:
        text = re.sub(r"(?<=[\w)\]°])\s*([+−-])\s*(?=[\w(√])",r" \1 ",text)
    return text


def equation_key(text):
    """Compare display-equivalent math without erasing distinct steps/values."""
    text = display_math(text).replace("−", "-").replace("·", "×")
    return re.sub(r"\s+", "", text)


def radical_spans(text):
    """Locate radical bodies for a vinculum, including nested groups."""
    pairs = {"[": "]", "(": ")", "{": "}"}
    for index, char in enumerate(text):
        if char != "√":
            continue
        begin = index + 1
        while begin < len(text) and text[begin].isspace():
            begin += 1
        if begin == len(text):
            continue
        end = begin
        if text[begin] in pairs:
            stack = []
            for end in range(begin, len(text)):
                if text[end] in pairs:
                    stack.append(pairs[text[end]])
                elif stack and text[end] == stack[-1]:
                    stack.pop()
                    if not stack:
                        end += 1
                        break
            if stack:
                continue
        else:
            match = re.match(r"(?:\d+(?:\.\d+)?|[A-Za-zα-ωΑ-Ω])(?:[₀-₉⁰-⁹⁺⁻]*)", text[begin:])
            if not match:
                continue
            end = begin + len(match[0])
        yield index, begin, end


def matrix_parts(text, shapes):
    """Split a line into text and matrices, retaining original cell offsets."""
    cursor = 0
    for match in BRACKETS.finditer(text):
        body = match[1]
        rows = [list(re.finditer(r"[^,;]+", row)) for row in body.split(";")]
        if ";" in body and "," not in body:
            rows = [list(re.finditer(r"\S+(?:\s+[+\-−×*/÷]\s+\S+)*", row))
                    for row in body.split(";")]
        if len(rows) == 1:
            shape = shapes.get(len(rows[0]))
            if not shape or shape[0] < 2 or len(rows[0]) % shape[1]:
                continue
            cols = shape[1]
            rows = [rows[0][i:i+cols] for i in range(0,len(rows[0]),cols)]
            offsets = [0] * len(rows)
        else:
            offsets = []
            offset = 0
            for row in body.split(";"):
                offsets.append(offset)
                offset += len(row) + 1
        if len(rows) < 2 or len({len(row) for row in rows}) != 1 or not rows[0]:
            continue
        if cursor < match.start():
            yield text[cursor:match.start()], cursor
        yield Matrix(
            tuple(tuple(cell[0].strip() for cell in row) for row in rows),
            tuple(tuple(match.start(1) + offset + cell.start() +
                        len(cell[0]) - len(cell[0].lstrip()) for cell in row)
                  for offset,row in zip(offsets, rows)),
        ), match.start()
        cursor = match.end()
    if cursor < len(text):
        yield text[cursor:], cursor


def known_shapes(actions):
    possibilities = {}
    for _, _, action in actions:
        text = action.get("text")
        if not isinstance(text, str):
            continue
        for part,_ in matrix_parts(text, {}):
            if isinstance(part, Matrix):
                rows, cols = len(part.rows),len(part.rows[0])
                possibilities.setdefault(rows*cols,set()).add((rows,cols))
    return {count: next(iter(shapes)) for count,shapes in possibilities.items() if len(shapes)==1}


def measure(parts, font, size):
    def part_width(part):
        if isinstance(part,str):
            return font.getlength(part)
        return size + sum(max(font.getlength(cell) for cell in col) + size*.46
                          for col in zip(*part.rows))
    widths = [part_width(part) for part,_ in parts]
    rows = max((len(part.rows) for part,_ in parts if isinstance(part,Matrix)),default=1)
    return widths, rows * (size + 6) + 4


def draw_equation(board, parts, widths, x, y, size, start, until, reveals, color,
                  *, pen_time=None, result_at=None, result_offset=None):
    """Write cells separately so a reading order can differ from displayed order."""
    ready = start
    elapsed = 0
    rows = max((len(part.rows) for part,_ in parts if isinstance(part,Matrix)),default=1)
    font = ImageFont.truetype(board.font,size)
    work = sum(max(.15, len(part.strip()) * .065) if isinstance(part, str) else
               .38 + sum(max(.12, len(cell) * .06) for row in part.rows for cell in row)
               for part, _ in parts)
    scale = min(1.45, pen_time / work) if pen_time is not None and work else 1
    for (part, offset), width in zip(parts, widths):
        if result_offset is not None and result_at is not None and offset >= result_offset:
            ready = max(ready, result_at)
        if isinstance(part,str):
            fragments = [(part, None)]
            if result_offset is not None and result_at is not None and offset < result_offset < offset + len(part):
                split = result_offset - offset
                fragments = [(part[:split], None), (part[split:], result_at)]
            text_x = x + elapsed
            for fragment, at in fragments:
                if at is not None:
                    ready = max(ready, at)
                duration = max(.15, len(fragment.strip()) * .065) * scale
                board.write(fragment, text_x, y + (rows - 1) * (size + 6) / 2,
                            ready, size, color, duration, until=until)
                text_x += font.getlength(fragment)
                ready += duration
        else:
            left, right = x+elapsed+2, x+elapsed+width-4
            top,bottom = y+2,y+len(part.rows)*(size+6)+1
            cap = max(4, size*.23)
            board.stroke([(left+cap,top),(left,top),(left,bottom),(left+cap,bottom)],
                         ready,.19 * scale,color,2,until=until)
            ready += .19 * scale
            columns = [max(font.getlength(cell) for cell in col) + size*.46
                       for col in zip(*part.rows)]
            cells_to_write = []
            for row,(cells,positions) in enumerate(zip(part.rows,part.spans)):
                cell_x = left+size*.25
                for col,(cell,pos) in enumerate(zip(cells,positions)):
                    spoken = next((t for first,last,t in reveals if first<=pos<last),None)
                    cells_to_write.append((cell, cell_x + (columns[col] - font.getlength(cell)) / 2,
                                           y + row * (size + 6), spoken))
                    cell_x += columns[col]
            for cell, cell_x, cell_y, spoken in sorted(
                cells_to_write, key=lambda item: item[3] if item[3] is not None else ready
            ):
                cell_at = max(ready, spoken) if spoken is not None else ready
                duration = max(.12, len(cell) * .06) * scale
                if until is None or cell_at < until:
                    board.write(cell, cell_x, cell_y, cell_at, size, color, duration, until=until)
                ready = cell_at + duration
            board.stroke([(right-cap,top),(right,top),(right,bottom),(right-cap,bottom)],
                         ready,.19 * scale,color,2,until=until)
            ready += .19 * scale
        elapsed += width
    return elapsed, ready
