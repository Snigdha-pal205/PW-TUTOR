"""Turn atom and bond descriptions into timeable board strokes."""

import math
import re
from collections import Counter


def available_bonds(label):
    plain = label.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    group = re.fullmatch(r"([CO])(?:H([1-4])?)?", plain)
    if group is None:
        return None
    valence = 4 if group[1] == "C" else 2
    return valence - (int(group[2] or "1") if "H" in plain else 0)


def expand(action):
    atoms, bonds = action.get("atoms"), action.get("bonds")
    if not isinstance(atoms, list) or not 2 <= len(atoms) <= 16 or not isinstance(bonds, list):
        return []
    if not 1 <= len(bonds) <= 20:
        return []
    positions = {}
    for atom in atoms:
        if not isinstance(atom, dict):
            return []
        name, label, point = atom.get("id"), atom.get("label"), atom.get("point")
        if (not isinstance(name, str) or name in positions or not isinstance(label, str)
                or not re.fullmatch(r"[A-Za-z0-9₀-₉⁺⁻+−-]{1,8}", label)
                or not isinstance(point, list) or len(point) != 2
                or any(type(value) not in (int, float) or not 18 <= value <= limit
                       for value, limit in zip(point, (982, 482)))):
            return []
        positions[name] = point, label
    marks = []
    connected = set()
    seen = set()
    degree = Counter()
    for bond in bonds:
        if not isinstance(bond, list) or len(bond) != 3:
            return []
        first, second, order = bond
        if (not isinstance(first, str) or not isinstance(second, str) or first == second
                or first not in positions or second not in positions
                or type(order) is not int or not 1 <= order <= 3):
            return []
        (x1, y1), label1 = positions[first]
        (x2, y2), label2 = positions[second]
        pair = frozenset((first, second))
        if pair in seen:
            return []
        seen.add(pair)
        degree[first] += order
        degree[second] += order
        length = math.hypot(x2 - x1, y2 - y1)
        gap1, gap2 = 17 + 4 * len(label1), 17 + 4 * len(label2)
        if length <= gap1 + gap2 + 12:
            return []
        connected.update((first, second))
        dx, dy = (x2 - x1) / length, (y2 - y1) / length
        for i in range(order):
            offset = (i - (order - 1) / 2) * 9
            marks.append({"op": "stroke", "points": [[x1 + dx * gap1 - dy * offset, y1 + dy * gap1 + dx * offset],
                                                     [x2 - dx * gap2 - dy * offset, y2 - dy * gap2 + dx * offset]]})
    if connected != positions.keys():
        return []
    for name, (_, label) in positions.items():
        capacity = available_bonds(label)
        if capacity is not None and degree[name] > capacity:
            return []
    marks.extend({"op": "label", "text": label, "points": [point], "atom_label": True}
                 for point, label in positions.values())
    fields = ("beat", "chunk", "word", "until_chunk")
    timing = {field: action[field] for field in fields if field in action}
    expanded = [{**timing, **mark, "illustration": True} for mark in marks]
    if isinstance(action.get("id"), str):
        expanded[0]["id"] = action["id"]
    return expanded
