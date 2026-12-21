"""Original half-cell artwork for the Guaíba views.

The backdrops are computed once. Each frame works on a private copy, so
two terminals at different phases can safely share the source artwork.
"""

import math
import random
from functools import lru_cache


def tint(a, b, t):
    t = max(0, min(t, 1))
    return "".join(
        f"{round(int(a[i : i + 2], 16) * (1 - t) + int(b[i : i + 2], 16) * t):02x}"
        for i in (0, 2, 4)
    )


def grad(arr, t):
    v = min(len(arr) - 1.00001, max(0, t * (len(arr) - 1)))
    return tint(arr[int(v)], arr[int(v) + 1], v - int(v))


class Pixel:
    def __init__(self, w, h, *, fixed_left=0):
        self.w, self.h = w, h
        self.fixed_left = fixed_left
        self.arr = [[None] * w for _ in range(h)]

    def put(self, x, y, c):
        x = round(x)
        y = round(y)
        if 0 <= x < self.w and 0 <= y < self.h:
            self.arr[y][x] = c

    def rect(self, x, y, w, h, c):
        for j in range(h):
            for i in range(w):
                self.put(x + i, y + j, c)

    def stamp(self, x, y, glyph, c):
        for i, ln in enumerate(glyph.split("/")):
            for j, k in enumerate(ln):
                if k not in ". ":
                    self.put(x + j, y + i, c if isinstance(c, str) else c[k])

    def plus(self, x, y, c):
        self.rect(x - 1, y, 3, 1, c)
        self.rect(x, y - 1, 1, 3, c)

    def disc(self, x, y, r, pal, gaps=()):
        for i in range(-r, r + 1):
            if i in gaps:
                continue
            dx = int(math.sqrt((r + 0.25) ** 2 - i * i))
            self.rect(x - dx, y + i, dx * 2 + 1, 1, grad(pal, (r + i) / (r * 2)))

    def word(self, x, y, text, pal):
        for letter in text:
            lines = LETTERS[letter].split("/")
            for j, line in enumerate(lines):
                for i, ch in enumerate(line):
                    if ch == "1":
                        self.put(x + i, y + j, grad(pal, j / (len(lines) - 1)))
            x += len(lines[0]) + 1


LETTERS = {
    "W": "110000011/110000011/110010011/110111011/111101111/011101110/011000110",
    "A": "0011100/0110110/1100011/1100011/1111111/1100011/1100011",
    "I": "1111/0110/0110/0110/0110/0110/1111",
    "R": "1111110/1100011/1100011/1111110/1101100/1100110/1100011",
    "U": "1100011/1100011/1100011/1100011/1100011/1100011/0111110",
}


def _copy(picture):
    result = Pixel(picture.w, picture.h, fixed_left=picture.fixed_left)
    result.arr = [row[:] for row in picture.arr]
    return result


@lru_cache(maxsize=1)
def _ridges():
    w = 120
    # The first ridge starts at x=44. Reserve the wordmark at native resolution.
    p = Pixel(w, 18, fixed_left=44)
    # A series of receding ridges under a late winter sun.
    pal = ["812241", "93273E", "C3353E", "C0444E", "FF8148"]
    for j in range(18):
        for i in range(47, w):
            t = (i - 47) / 45
            f = (j / 17) ** 1.7
            amount = (1 + math.cos((i - 92) * 0.042)) * 0.49
            amount = round(min(1, min(t * 1.4, amount)) * 8) / 8
            p.put(i, j, tint("300822", grad(pal, f), amount))
    p.disc(93, 10, 8, ["FFF8BB", "FFBB62", "FF6A3D"], [3, 6])
    for start, y, width, c in [
        (57, 9, 12, "69213B"),
        (64, 7, 18, "FF784B"),
        (73, 6, 9, "FFAE67"),
        (61, 6, 5, "963346"),
        (98, 5, 12, "FC7052"),
        (104, 4, 12, "9E2F45"),
        (102, 8, 4, "F7703E"),
        (109, 10, 10, "B83C4D"),
        (45, 13, 19, "5D193B"),
        (50, 12, 19, "70213E"),
    ]:
        p.rect(start, y, width, 1, c)
    for z, (a, c) in enumerate([(14, "A42F48"), (15, "7B2043"), (16, "52143B"), (18, "1C0A21")]):
        for i in range(44, w):
            y = round(a + 1.65 * math.sin(i * 0.20 - z * 1.9) + 0.85 * math.sin(i * 0.34 + z))
            y += abs(i - 89) // 14
            if i > 106:
                y -= (i - 106) // 3
            if i < 66 and z == 3:
                y = round(17 + (i - 55) * 0.8)
            if i > 50 or z == 3:
                p.rect(i, y, 1, 19 - y, c)
    for x, y in [(108, 2), (56, 4)]:
        p.plus(x, y, "FFD190")
    for x, y in [(51, 7), (62, 2), (113, 6), (115, 1), (100, 1), (76, 1), (59, 11)]:
        p.put(x, y, "FFB366")
    p.word(4, 5, "WAIRU", ["FFE6A9", "FFAA68", "FB753E"])
    return p


def minuano(phase):
    p = _copy(_ridges())
    angle = phase * math.tau
    dx = round(4 * math.sin(angle))
    dy = round(1 - math.cos(angle * 2))
    for x, y, length in [(53, 5, 6), (58, 7, 12), (93, 2, 7), (102, 3, 4)]:
        p.rect(x + round(5 * math.sin(angle * 2)), y, length, 1, "FF8759")
    p.stamp(
        68 + dx,
        1 + dy,
        "11................................../.1111.............................../..11111...........................11/...111111.....................11111./.....111111...............1111111.../.......11111.....2211..1111111....../.........111111112211111111........./...........111111111111............./...........11111111................./..........11111...................../.........111........................",
        {"1": "1C0A21", "2": "FFF1B5"},
    )
    return p


@lru_cache(maxsize=1)
def _waterfront():
    m = 1
    p = Pixel(120, 22)
    rng = random.Random(124)
    sky = ["20104F", "482290", "AB3FAA", "FF558C", "FF9248", "FFCA55"]
    night = "0D092B"
    sil = "241044"
    vio = "653186"
    light = "FFE180"
    sun = 71
    for j in range(16):
        for i in range(120):
            u = j / 16 + 0.08 * (1 - abs(i - sun) / 40)
            p.put(i, j, tint(grad(sky, u), "140E54", round((abs(i - sun) / 91) ** 1.5 * 10) / 10))
    for x, y in [
        (2, 1),
        (11, 4),
        (19, 2),
        (28, 1),
        (38, 5),
        (49, 2),
        (55, 1),
        (61, 4),
        (84, 1),
        (96, 4),
        (108, 2),
        (117, 1),
        (33, 3),
        (87, 6),
    ]:
        p.put(x, y, "FFF9B7")
    for x, y in [(41, 2), (92, 3), (7, 6)]:
        p.plus(x, y, "FFEDAF")
    for x, y, w in [
        (0, 8, 11),
        (3, 7, 4),
        (24, 6, 7),
        (26, 5, 9),
        (41, 7, 13),
        (46, 6, 12),
        (84, 8, 13),
        (82, 7, 5),
        (94, 9, 6),
        (110, 5, 9),
        (114, 4, 6),
    ]:
        p.rect(x, y, w, 1, grad(["A34BAF", "DF4B95", "FF8B81"], (y - 4) / 5))
    p.disc(sun, 10 + m, 8, ["FFF9AC", "FFD757", "FF8C45"], (1, 3, 5))
    # Distant hills and towers
    for x in range(120):
        a = min(15, round(13.6 + math.sin(0.26 * x) + math.sin(1.8 + 0.11 * x)))
        p.rect(x, a, 1, 16 - a, "94337F")
        if 75 < x < 108 and rng.random() < 0.58:
            h = rng.randint(1, 4)
            p.rect(x, 16 - h, rng.randint(1, 3), h, vio)
        if x % 3 == 0 and not 35 < x < 79:
            p.put(x, 15, light)
    for x in range(120):
        if 0 <= x < 39 or 96 < x < 120:
            r = rng.randint(1, 4)
            p.rect(x, 16 - r, 2, r, sil)
            if x % 2:
                p.put(x, 15, "F3647A")
    # The Gasômetro stack, plant roof and lit windows.
    p.stamp(
        2,
        1,
        "..............rr................../.............nnnn................./..............ns................../..............ns................../..............ns................../..............ns................../..............ns................../..............ns................../.............nns................../......nnnnn..nns................../...nnnnnnnnnnnns.....nnnnnnn....../.nnnnnnnnnnnnnnnnnnnnnnnnnnnnnn.../nnlnlnlnlnlnnnnnnnsnsnsnlnlnlnnnnn/nnlnlnlnlnlnnnnnnnsnsnsnlnlnlnnnnn/nnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnn",
        {"n": night, "s": "402054", "l": "FF9E5F", "r": "FF6567"},
    )
    # The old port crane.
    for offset in (102,):
        p.stamp(
            offset - 8,
            3,
            "r................./.n..........nn..../..n........nnnn.../...nn.....nnnnn.../.....nn..nnn.n..../.......nnnn..n..../........nn...n..../........nn...n..../.......nnnn..n..../......nn..nn.r..../.....nn....nn...../....nn......nn..../...nn........nn...",
            {"n": night, "r": light},
        )
        p.rect(92, 14, 28, 2, night)
    for j in range(16, 22):
        p.rect(0, j, 120, 1, grad(["6C2688", "2E1D73", "100F3A"], (j - 16) / 5))
        for _ in range(28):
            x = rng.randint(0, 119)
            c = rng.choice(["9844B2", "3D54BB", "E74E9F", "342175", "BE5DBD", "221349"])
            if j >= 19:
                c = tint(c, "1D1650", 0.39)
            p.rect(x, j, rng.randint(1, 6), 1, c)
        p.rect(
            sun - 9 + (j - 16) + rng.randint(-2, 2),
            j,
            18 - (j - 16) * 2,
            1,
            grad(["FFE37A", "FF7651", "EA337A"], (j - 16) / 5),
        )
        p.rect(sun + rng.randint(-7, 6), j, 3, 1, "AF3478")
    return p


def cais(phase):
    p = _copy(_waterfront())
    x = round(49 - 10 * math.cos(math.tau * phase))
    p.stamp(
        x,
        11,
        "....r.............../....xx............../...xxxxxxxxx......../..xlxlxllxlxlxx...../xxxxxxnnnnnnnnnnnnnn/.xxxxxxxxxxxxxxxxxx.",
        {"x": "0A0521", "n": "0A0521", "l": "FFEE9A", "r": "FFDFBB"},
    )
    p.rect(x - 2, 17, 19, 1, "301456")
    p.rect(x - 7, 17, 7, 1, "FF929B")
    p.rect(x - 12, 18, 12, 1, "B070C7")
    # Foreground boardwalk
    for x1, x2 in [(0, 23), (96, 120)]:
        p.rect(x1, 19, x2 - x1, 1, "0D092B")
        for x in range(x1, x2, 5):
            p.rect(x, 18, 1, 4, "0D092B")
    return p


@lru_cache(maxsize=1)
def lamp_image():
    red, ink, cream, blue = "FC502E", "191D34", "F4E5C6", "203AC0"
    p = Pixel(32, 27)
    p.disc(19, 11, 9, [red, red])
    p.plus(5, 4, ink)
    p.plus(28, 1, red)
    p.rect(21, 6, 10, 1, cream)
    p.rect(26, 7, 6, 1, red)
    p.rect(0, 12, 10, 1, blue)
    p.rect(1, 11, 6, 1, blue)
    p.rect(21, 13, 7, 1, cream)
    p.rect(28, 14, 4, 1, red)
    p.stamp(
        6,
        1,
        ".......n......./......nnn....../.....nnnnn...../....nnnnnnn..../.....nwww n...../.....nwww n...../...nnnnnnnnn.../....nnnnnnn..../.....nwwwn...../.....nwwwn...../....nrwrrrn..../....nrrrwwn..../....nwwwwwn..../....nwwnwwn..../...nrrrnnrrn.../...nrrrrrrrn.../...nwwwwwwwn.../...nwwnnnwwn.../.nnnwwnnnwwnnn./nnnnnnnnnnnnnnn".replace(
            "www n", "wwwn"
        ),
        {"n": ink, "w": "FFF7DB", "r": red},
    )
    for x in range(32):
        p.rect(x, 21 if x < 3 or x > 26 else 20 if x < 7 or x > 23 else 19, 1, 3, ink)
        for y in [23, 25]:
            k = (x + y * 2) % 8
            p.put(x, y + int(2 <= k < 6), blue)
    return p


birds = [
    "Arara",
    "Tucano",
    "Quero-quero",
    "Papagaio",
    "Caturrita",
    "Bem-te-vi",
    "Cardeal",
    "Coruja",
]
inks = ["FF8B91", "FDC75E", "86EDFA", "A1EF83", "85F4D3", "FFE97E", "FFA6BC", "D9B6FF"]


@lru_cache(maxsize=8)
def bird(i):
    p = Pixel(16, 12)
    colors = {
        "n": "090C22",
        "s": "303654",
        "g": "A1B0C6",
        "w": "FFFCE2",
        "y": "FFDF56",
        "o": "FF892D",
        "b": "42B4FF",
        "d": "2753BC",
        "r": "FF4550",
        "h": "B52E53",
        "l": "AFF054",
        "a": "27C787",
        "k": "168875",
        "v": "A270E9",
        "m": "7249A9",
        "c": "ADEEEE",
    }
    glyph = [
        ".......rrrr...../......rrwwwwy.../.....rrrwwnnyy../....rrrrrwwwyyn./...rrrrrrr..nn../..rrryyyrr....../..yyybbbrh....../.bbbdbbrh......./.bdddbhr......../.dd.r.y........./..rh..oo......../.rh.............",
        ".....ssss......./....sswwnyyyooo./...sswwwwyyyooor/...sswwwwyyooorr/..ssswwww....rr./..ssssswy......./.ssnsssy......../.snnsso........./ssssoor........./ss...b........../s....bb........./................",
        "..s............./...ss..ggg....../.....gggggg...../....ggsnrggrooo./...gggsnnn......../...gggwssw....../..ggakwwwg....../.ggaaksww......./sgssggww......../ss..r..r......../....r..r......../....rr.rr.......",
        "......bblll...../.....lllyyyl..../....lllywnwyo.../...laaallyyyon../..alllaaallo.n../..akkalllal...../.aarrkalla....../.bbddkkaa......./bddkklll......../dd.a..g........./..ka..gg......../.kk.............",
        "......laaa....../.....algggg...../....alggngwooo../...allgggggoo.../...aallgwwgg...../..aaallgggg...../.aakkaaggg....../.abkkkagg......./bbkkaagg......../ddk...o........./.k....oo......../k...............",
        ".......ss......./.....ssyyss...../....swwwwww...../....ssswnsssss../...sswwwww....../..sssgyyyy....../..sggsyyyy....../.gggsyyyy......./gggssyyy......../ss..o..o......../....oo.oo......./................",
        ".......r......../......rrr......./.....rrrrrr...../....rrrwnrrsso../....rrrrrrr...../...sgwrrrr....../..sggwwrrw....../.ssgggwww......./ssgggwww......../ss..o..o......../s...oo.oo......./................",
        "...m.....m....../...mm...mm....../...mvvmvvm....../..mwwwvwwwm...../..vwnwvwnwv...../..mmwwowwmm...../..mmvvo vvmm...../..vmvvmvvmv...../..vmvvwvvmm...../...mmvmvmm....../...oo...oo....../................".replace(
            "o vv", "ovv"
        ),
    ][i]
    p.stamp(0, 0, glyph, colors)
    return p


def farol(phase):
    picture = lamp_image()
    ang = math.pi + math.tau * phase
    dx, dz = math.cos(ang), math.sin(ang)
    p = _copy(picture)
    # Image plane. Near side goes down towards the viewer. Distant beam passes behind the dome.
    pivot = (13, 5.4)
    far = dz < 0
    col = "FFD071" if far else "FFBF38"
    rim = "EFC988" if far else "FFDC79"
    for y in range(17):
        for x in range(32):
            u = x - pivot[0]
            v = (y - pivot[1]) / (0.35 if far else 0.91)
            t = u * dx + v * dz
            distance = abs(-u * dz + v * dx)
            if t < 0.9 or t > 20.4 or distance > 0.35 + 0.174 * t:
                continue
            if far and 8 <= x <= 18:
                continue
            if picture.arr[y][x] in ("191D34", "FFF7DB") or (11 <= x <= 15 and y <= 7):
                continue
            if 8 <= x <= 18 and 8 < y <= 16:
                if far or dz < 0.85:
                    continue
                if picture.arr[y][x] == "FC502E":
                    p.put(x, y, "FF934A")
                continue
            p.put(x, y, col if distance < 0.5 + 0.086 * t else rim)
    # Light on the water is visible near the front of the sweep only.
    if dz > 0.78:
        center = round(13 + dx / dz * 20)
        for j, off, w in [(23, 0, 6), (24, -2, 3), (25, 2, 6), (26, 0, 4)]:
            p.rect(center - w // 2 + off, j, w, 1, "FFAE2D" if dz < 0.97 else "FFD34E")
    if not far:
        for d in (2, 3, 4, 5):
            xx, yy = round(13 + dx * d), round(5.4 + dz * d * 0.92)
            if yy > 8 and dz > 0.9:
                continue
            p.put(xx, yy, "FFB736")
    p.rect(12, 5, 3, 2, "FFEAB0" if far else "FFCE44")
    if dz > 0.93:
        p.rect(12, 5, 3, 2, "FFFEE1")
        p.rect(10, 5, 7, 1, "FFDF5C")
        p.rect(13, 3, 1, 5, "FFFEEE")
    return p
