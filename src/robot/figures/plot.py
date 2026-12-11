"""Generate PNG figures from results/*.csv using only NumPy + Python stdlib."""
from __future__ import annotations

import csv
import struct
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

RES_DIR = Path(__file__).resolve().parents[1] / "results"
OUT_DIR = Path(__file__).resolve().parent

# Compact 5x7 pixel bitmap font
FONT = {
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ",": ["00000", "00000", "00000", "00000", "00100", "00100", "01000"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    "*": ["00000", "10101", "01110", "11111", "01110", "10101", "00000"],
    "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "a": ["00000", "00000", "01110", "00001", "01111", "10001", "01111"],
    "b": ["10000", "10000", "11110", "10001", "10001", "10001", "11110"],
    "c": ["00000", "00000", "01110", "10000", "10000", "10001", "01110"],
    "d": ["00001", "00001", "01111", "10001", "10001", "10001", "01111"],
    "e": ["00000", "00000", "01110", "10001", "11111", "10000", "01110"],
    "f": ["00110", "01001", "01000", "11100", "01000", "01000", "01000"],
    "g": ["00000", "01111", "10001", "10001", "01111", "00001", "01110"],
    "h": ["10000", "10000", "11110", "10001", "10001", "10001", "10001"],
    "i": ["00100", "00000", "01100", "00100", "00100", "00100", "01110"],
    "j": ["00010", "00000", "00110", "00010", "00010", "10010", "01100"],
    "k": ["10000", "10000", "10010", "10100", "11000", "10100", "10010"],
    "l": ["01100", "00100", "00100", "00100", "00100", "00100", "01110"],
    "m": ["00000", "00000", "11010", "10101", "10101", "10001", "10001"],
    "n": ["00000", "00000", "11110", "10001", "10001", "10001", "10001"],
    "o": ["00000", "00000", "01110", "10001", "10001", "10001", "01110"],
    "p": ["00000", "11110", "10001", "10001", "11110", "10000", "10000"],
    "q": ["00000", "01111", "10001", "10001", "01111", "00001", "00001"],
    "r": ["00000", "00000", "10110", "11001", "10000", "10000", "10000"],
    "s": ["00000", "00000", "01111", "10000", "01110", "00001", "11110"],
    "t": ["01000", "01000", "11100", "01000", "01000", "01001", "00110"],
    "u": ["00000", "00000", "10001", "10001", "10001", "10011", "01101"],
    "v": ["00000", "00000", "10001", "10001", "10001", "01010", "00100"],
    "w": ["00000", "00000", "10001", "10001", "10101", "10101", "01010"],
    "x": ["00000", "00000", "10001", "01010", "00100", "01010", "10001"],
    "y": ["00000", "10001", "10001", "01111", "00001", "00001", "01110"],
    "z": ["00000", "00000", "11111", "00010", "00100", "01000", "11111"],
}


def write_png(path: Path, img: np.ndarray) -> None:
    h, w, _ = img.shape
    raw = np.zeros((h, w * 3 + 1), dtype=np.uint8)
    raw[:, 1:] = img.reshape(h, w * 3)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw.tobytes(), 9)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def draw_text(img: np.ndarray, x: int, y: int, text: str, color=(25, 30, 40), scale: int = 2, align: str = "left") -> None:
    char_w = 6 * scale
    total_w = len(text) * char_w - scale
    if align == "center":
        x -= total_w // 2
    elif align == "right":
        x -= total_w
    h, w, _ = img.shape
    for idx, ch in enumerate(text):
        glyph = FONT.get(ch, FONT[" "])
        gx = x + idx * char_w
        for r, row in enumerate(glyph):
            for c, bit in enumerate(row):
                if bit == "1":
                    y0, y1 = max(0, y + r * scale), min(h, y + (r + 1) * scale)
                    x0, x1 = max(0, gx + c * scale), min(w, gx + (c + 1) * scale)
                    if y0 < y1 and x0 < x1:
                        img[y0:y1, x0:x1] = color


def draw_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, fill, border=None) -> None:
    h, w, _ = img.shape
    xa, xb = max(0, x0), min(w, x1)
    ya, yb = max(0, y0), min(h, y1)
    if xa < xb and ya < yb:
        img[ya:yb, xa:xb] = fill
        if border is not None:
            img[ya:ya + 1, xa:xb] = border
            img[yb - 1:yb, xa:xb] = border
            img[ya:yb, xa:xa + 1] = border
            img[ya:yb, xb - 1:xb] = border


def lerp_color(val: float):
    # val in [0, 1]: crimson (0) -> amber (0.5) -> emerald green (1)
    v = max(0.0, min(1.0, val))
    if v < 0.5:
        t = v * 2.0
        return (int(215 + 30 * t), int(70 + 125 * t), int(70 + 10 * t))
    t = (v - 0.5) * 2.0
    return (int(245 - 195 * t), int(195 - 35 * t), int(80 + 10 * t))


def load_csv(name: str):
    with open(RES_DIR / f"{name}.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_phase_heatmaps() -> None:
    rows = [r for r in load_csv("phase") if r["split"] == "tuning"]
    widths = sorted({float(r["width"]) for r in rows})
    lds = sorted({float(r["lookahead"]) for r in rows})

    img = np.full((520, 1120, 3), 255, dtype=np.uint8)
    draw_text(img, 560, 18, "Exp B: Success Rate (/5) across Corridor Width W vs Look-ahead l_d (v_ref = 0.6 m/s)",
              scale=2, align="center")

    panels = [
        ("centerline", "Reference = Corridor Centerline (5 tuning seeds)", 95),
        ("astar", "Bonus: Reference = A* Inflated Path (5 tuning seeds)", 625),
    ]
    cw, ch = 56, 46
    for src, title, ox in panels:
        oy = 90
        draw_text(img, ox + len(lds) * cw // 2, 56, title, scale=2, align="center")
        counts = defaultdict(int)
        for r in rows:
            if r["path_source"] == src and r["success"] == "1":
                counts[(float(r["width"]), float(r["lookahead"]))] += 1

        for ri, w_val in enumerate(widths):
            y0 = oy + ri * ch
            draw_text(img, ox - 10, y0 + 16, f"{w_val:.1f}", scale=2, align="right")
            for ci, ld_val in enumerate(lds):
                x0 = ox + ci * cw
                ok = counts[(w_val, ld_val)]
                col = lerp_color(ok / 5.0)
                draw_rect(img, x0 + 2, y0 + 2, x0 + cw - 2, y0 + ch - 2, col, border=(220, 224, 230))
                txt_col = (255, 255, 255) if ok in (0, 5) else (25, 30, 40)
                draw_text(img, x0 + cw // 2, y0 + 16, f"{ok}/5", color=txt_col, scale=2, align="center")

        for ci, ld_val in enumerate(lds):
            draw_text(img, ox + ci * cw + cw // 2, oy + len(widths) * ch + 12, f"{ld_val:.1f}", scale=2, align="center")

        draw_text(img, ox + len(lds) * cw // 2, oy + len(widths) * ch + 40, "Look-ahead l_d (m)", scale=2, align="center")
        draw_text(img, ox - 52, oy - 24, "W (m)", scale=2, align="center")

    # Colorbar legend at bottom
    lx = 340
    ly = 455
    for k in range(6):
        draw_rect(img, lx + k * 70, ly, lx + k * 70 + 66, ly + 22, lerp_color(k / 5.0), border=(180, 185, 195))
        draw_text(img, lx + k * 70 + 33, ly + 28, f"{k}/5", scale=2, align="center")
    draw_text(img, lx - 15, ly + 4, "Legend:", scale=2, align="right")

    write_png(OUT_DIR / "phase_boundary.png", img)


def plot_matrix_and_noise() -> None:
    m_rows = [r for r in load_csv("matrix") if r["split"] == "tuning"]
    n_rows = load_csv("noise")

    planners = ["astar", "astar_smooth", "rrtstar", "rrtstar_smooth"]
    p_labels = ["A*", "A*+sm", "RRT*", "RRT*+sm"]
    lds = [0.3, 0.6, 1.0]
    ld_cols = [(47, 143, 91), (45, 125, 210), (215, 85, 75)]

    img = np.full((520, 1140, 3), 255, dtype=np.uint8)
    draw_text(img, 570, 18, "Exp A (Matrix, v_ref = 0.6 m/s) & Bonus LiDAR Noise Sweep (l_d = 0.6 m)",
              scale=2, align="center")

    # Panel 1: Exp A Success Rate (/5)
    ox, oy, pw, ph = 85, 95, 560, 290
    draw_text(img, ox + pw // 2, 58, "Exp A: Goal Completion (/5) by Planner & l_d", scale=2, align="center")
    draw_rect(img, ox, oy, ox + pw, oy + ph, (250, 251, 253), border=(180, 185, 195))
    for k in range(6):
        gy = oy + ph - int(k * ph / 5)
        img[gy:gy + 1, ox:ox + pw] = (225, 228, 235)
        draw_text(img, ox - 10, gy - 7, f"{k}/5", scale=2, align="right")

    grp_w = pw // len(planners)
    bw = 32
    for pi, p in enumerate(planners):
        gx = ox + pi * grp_w + 18
        draw_text(img, ox + pi * grp_w + grp_w // 2, oy + ph + 14, p_labels[pi], scale=2, align="center")
        for li, ld in enumerate(lds):
            ok = sum(1 for r in m_rows if r["planner"] == p and float(r["lookahead"]) == ld and r["success"] == "1")
            bh = int(ok * (ph - 10) / 5)
            bx0 = gx + li * (bw + 6)
            draw_rect(img, bx0, oy + ph - bh, bx0 + bw, oy + ph, ld_cols[li], border=(40, 45, 55))
            draw_text(img, bx0 + bw // 2, oy + ph - bh - 18, f"{ok}", scale=2, align="center")

    draw_text(img, ox + pw // 2, oy + ph + 44, "Planner", scale=2, align="center")
    # Legend for l_d
    for li, ld in enumerate(lds):
        lx = ox + 75 + li * 145
        draw_rect(img, lx, 465, lx + 22, 483, ld_cols[li], border=(40, 45, 55))
        draw_text(img, lx + 30, 467, f"l_d={ld:.1f}m", scale=2)

    # Panel 2: Bonus Noise Sweep (/5)
    nx0, ny0, npw, nph = 720, 95, 360, 290
    draw_text(img, nx0 + npw // 2, 58, "Bonus: Replan w/ LiDAR Noise (/5)", scale=2, align="center")
    draw_rect(img, nx0, ny0, nx0 + npw, ny0 + nph, (250, 251, 253), border=(180, 185, 195))
    for k in range(6):
        gy = ny0 + nph - int(k * nph / 5)
        img[gy:gy + 1, nx0:nx0 + npw] = (225, 228, 235)
        draw_text(img, nx0 - 10, gy - 7, f"{k}/5", scale=2, align="right")

    noises = sorted({float(r["noise_std"]) for r in n_rows})
    col_w = npw // len(noises)
    for ni, ns in enumerate(noises):
        ok = sum(1 for r in n_rows if float(r["noise_std"]) == ns and r["success"] == "1")
        bh = int(ok * (nph - 10) / 5)
        bx0 = nx0 + ni * col_w + 22
        draw_rect(img, bx0, ny0 + nph - bh, bx0 + 46, ny0 + nph, (75, 130, 185), border=(40, 45, 55))
        draw_text(img, bx0 + 23, ny0 + nph - bh - 18, f"{ok}/5", scale=2, align="center")
        draw_text(img, bx0 + 23, ny0 + nph + 14, f"{ns:.2f}", scale=2, align="center")

    draw_text(img, nx0 + npw // 2, ny0 + nph + 44, "LiDAR Noise std (m)", scale=2, align="center")
    draw_text(img, nx0 + npw // 2, 467, "l_d = 0.6 m, v_ref = 0.6 m/s", scale=2, align="center")

    write_png(OUT_DIR / "matrix_and_noise.png", img)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_phase_heatmaps()
    plot_matrix_and_noise()
    print("Generated figures in", OUT_DIR)


if __name__ == "__main__":
    main()
    