"""Generate a portable dot plot from grouped.csv, without plotting dependencies."""
import argparse
import csv
from html import escape
from pathlib import Path

from .data import ROOT

METHODS = [("svm", "HOG + SVM", "#526679"), ("rgb", "RGB CNN", "#116d68"),
           ("ir", "IR CNN", "#ae5610"), ("fusion", "Gated CNN", "#6348a0")]


def draw(source, output):
    with source.open() as f:
        rows = {(r["scope"], r["scale"]): r for r in csv.DictReader(f)}
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 780" role="img">',
             '<title>按视频分组的五折验证，圆点表示单折，菱形表示合并折外宏 F1</title>',
             '<rect width="1000" height="780" fill="#fafbfc"/>',
             '<g font-family="system-ui, sans-serif" fill="#142c3c">']

    def label(x, y, string, size=16, weight=400, align="start"):
        lines.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                     f'font-weight="{weight}">{escape(string)}</text>')

    def pos(value):
        return 234 + 6.55 * value

    label(32, 44, "四种方法在不同视频组合上的表现", 26, 700)
    label(32, 78, "宏平均 F1（%）     圆点为每折成绩，菱形为合并折外成绩。五折使用不同的评估视频。")
    label(966, 115, "合并", 15, 600, "end")
    for tick in range(0, 101, 20):
        x = pos(tick)
        label(x, 115, str(tick), 14, 400, "middle")
        lines.append(f'<path d="M{x} 126 V715" stroke="#d6e1e7"/>')
    for j, (name, group) in enumerate([("全部", "all"), ("近景", "large"),
                                       ("中景", "medium"), ("远景", "small")]):
        top = 130 + j*149
        label(31, top+71, name, 18, 600)
        lines.append(f'<path d="M30 {top} H970" stroke="#d6e1e7"/>')
        for k, (method, title, color) in enumerate(METHODS):
            field = method + "_macro_f1"
            val = float(rows["pooled", group][field])
            pts = [float(rows[f"fold{i}", group][field]) for i in range(1, 6)]
            y = top+23+k*32
            label(96, y+5, title, 15)
            lo, hi = pos(min(pts)), pos(max(pts))
            lines.append(f'<path d="M{lo} {y} H{hi}" stroke="{color}" opacity=".38" stroke-width="2"/>')
            for i, score in enumerate(pts):
                lines.append(f'<circle cx="{pos(score)}" cy="{y+(i-2)*3}" r="4" fill="{color}" '
                             f'opacity=".54"><title>折 {i+1} · {score:.2f}</title></circle>')
            lines.append(f'<path d="M{pos(val)} {y-8} l8 8 -8 8 -8 -8 z" fill="{color}" '
                         'stroke="white" stroke-width="1.5"/>')
            label(966, y+5, f"{val:.3f}", 16, 600, "end")
    label(32, 755, "AVID train · 102 段视频 · 每个目标仅在外层计分一次。景别依据原图框尺寸，未测物理距离。", 15)
    lines.append("</g></svg>")
    output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "runs/video_cv")
    folder = parser.parse_args().folder
    draw(folder / "grouped.csv", folder / "grouped.svg")
