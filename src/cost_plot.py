"""Render fitted parameters and batch-one CPU timings on separate linear scales."""
import argparse
import csv
from pathlib import Path

from .data import ROOT
from .grouped_plot import METHODS


def draw(source, output):
    with source.open() as stream:
        data = {r["method"]: r for r in csv.DictReader(stream) if r["repeat"] == "pooled"}
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 475" role="img">',
             '<title>四方法参数量与单目标完整延迟，SVM 参数最少，红外单路中位延迟最低</title>',
             '<rect width="1000" height="475" fill="#fafbfc"/>',
             '<g font-family="system-ui, sans-serif" fill="#142c3c">']

    def label(x, y, text, size=16, weight=400, anchor="start"):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'text-anchor="{anchor}">{text}</text>')

    label(32, 45, "参数最少的 SVM，单目标处理用时最长", 27, 700)
    label(32, 79, "左图按拟合标量计数。右图从已解码图像开始计时，色条为中位数，竖线标记 P95。")
    for left, title, ticks in [(185, "拟合参数（个）", [0, 30000, 60000, 90000]),
                               (600, "单目标完整耗时（微秒）", [0, 250, 500, 750])]:
        label(left, 127, title, 17, 650)
        for tick in ticks:
            x = left + 330*tick/ticks[-1]
            lines.append(f'<path d="M{x} 162V377" stroke="#d6e1e7"/>')
            label(x, 155, f"{tick:,}", 14, 400, "middle")
    for i, (method, title, color) in enumerate(METHODS):
        y = 190 + i*54
        label(32, y+5, title, 16, 550)
        r = data[method]
        n = int(r["params"])
        median, p95 = float(r["full_p50_us"]), float(r["full_p95_us"])
        for left, width, value in [(185, 330*n/90000, f"{n:,}"), (600, 330*median/750, f"{median:.1f}")]:
            lines.append(f'<rect x="{left}" y="{y-9}" width="{width}" height="18" fill="{color}"/>')
            if width > 250 or (left == 600 and width >= 62):
                lines.append('<g fill="white">')
                label(left+width-7, y+5, value, 14, 600, "end")
                lines.append('</g>')
            else:
                label(left+width+7, y+5, value, 15, 600)
        x = 600 + 330*p95/750
        lines.append(f'<path d="M{x} {y-13}v26" stroke="{color}" stroke-width="3"/>')
        label(x+7, y+5, f"{p95:.1f}", 14)
    lines.append('<path d="M32 390H968" stroke="#d6e1e7"/>')
    label(32, 418, "Apple M4 CPU · 单线程 · 批量 1 · 每种方法计时 500 个目标，重复 3 次。", 15)
    label(32, 446, "包含裁剪、缩放、双路 HOG 或张量转换及分类。不含读盘、解码或目标检测。", 15)
    lines.append("</g></svg>")
    output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "runs/cost_v1")
    folder = parser.parse_args().folder
    draw(folder / "cost.csv", folder / "cost.svg")
