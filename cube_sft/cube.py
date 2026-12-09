import random

FACES = ["U", "R", "F", "D", "L", "B"]
NORMAL = {"U": (0, 1, 0), "D": (0, -1, 0), "R": (1, 0, 0), "L": (-1, 0, 0), "F": (0, 0, 1), "B": (0, 0, -1)}


def _rot90(v, axis, k):
    for i, a in enumerate(axis):
        if a != 0:
            unit = [0, 0, 0]
            unit[i] = 1
            unit = tuple(unit)
            if a < 0:
                k = -k
            axis = unit
            break
    x, y, z = v
    for _ in range(k % 4):
        if axis == (1, 0, 0):
            x, y, z = x, -z, y
        elif axis == (0, 1, 0):
            x, y, z = z, y, -x
        else:
            x, y, z = -y, x, z
    return (x, y, z)


def _cells(face):
    if face == "U":
        return [(x, 1, z) for z in (-1, 0, 1) for x in (-1, 0, 1)]
    if face == "R":
        return [(1, y, z) for y in (1, 0, -1) for z in (-1, 0, 1)]
    if face == "F":
        return [(x, y, 1) for y in (1, 0, -1) for x in (-1, 0, 1)]
    if face == "D":
        return [(x, -1, z) for z in (1, 0, -1) for x in (-1, 0, 1)]
    if face == "L":
        return [(-1, y, z) for y in (1, 0, -1) for z in (1, 0, -1)]
    return [(x, y, -1) for y in (1, 0, -1) for x in (-1, 0, 1)]


MOVES = [f + s for f in FACES for s in ("", "'", "2")]


class Cube:
    def __init__(self):
        self.stickers = {}
        for face in FACES:
            n = NORMAL[face]
            for pos in _cells(face):
                self.stickers[(pos, n)] = face

    def copy(self):
        c = Cube.__new__(Cube)
        c.stickers = dict(self.stickers)
        return c

    def move(self, m):
        face, suffix = m[0], m[1:]
        n = NORMAL[face]
        k = {"": 3, "'": 1, "2": 2}[suffix]
        new = {}
        for (pos, normal), color in self.stickers.items():
            if sum(p * a for p, a in zip(pos, n)) == 1:
                new[(_rot90(pos, n, k), _rot90(normal, n, k))] = color
            else:
                new[(pos, normal)] = color
        self.stickers = new

    def apply(self, moves):
        for m in moves.split():
            self.move(m)
        return self

    def scramble(self, depth, rng=None):
        rng = rng or random
        seq = []
        last_face = None
        for _ in range(depth):
            face = rng.choice(FACES)
            if face == last_face:
                face = rng.choice([f for f in FACES if f != last_face])
            last_face = face
            m = face + rng.choice(["", "'", "2"])
            seq.append(m)
            self.move(m)
        return seq

    def grid(self, face):
        n = NORMAL[face]
        cells = _cells(face)
        return [[self.stickers[(pos, n)] for pos in cells[r * 3 : (r + 1) * 3]] for r in range(3)]

    def is_solved(self):
        return all(len({ch for row in self.grid(f) for ch in row}) == 1 for f in FACES)

    def serialize(self):
        lines = []
        for face in FACES:
            lines.append(face + ":")
            for row in self.grid(face):
                lines.append(" ".join(row))
        return "\n".join(lines)


def inverse_scramble(scramble):
    out = []
    for m in reversed(scramble):
        if m.endswith("'"):
            out.append(m[0])
        elif m.endswith("2"):
            out.append(m)
        else:
            out.append(m + "'")
    return out
