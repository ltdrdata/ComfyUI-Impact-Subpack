#!/usr/bin/env python3
"""Draw numbered highlight boxes on a screenshot and a legend under it.

usage: annotate.py <raw.png> <marks.json> <out.png>

marks.json:
  {"title": "A title above the picture",
   "marks": [{"n": 1, "kind": "new", "box": [x, y, w, h], "text": "The new widget device_mode"}, ...],
   "notes": ["optional lines under the captions, for something in the picture that is not a mark"]}

box is in pixels of raw.png (for a page.screenshot at device scale 1: the client rectangle).
kind: new = what the change adds, do = what the user sets or connects, see = where the result shows.
The picture is always made again from raw.png and marks.json, so a caption is changed in the JSON, never in the PNG.
"""
import json
import sys

from PIL import Image, ImageDraw, ImageFont

COLORS = {"new": (255, 86, 48), "do": (40, 150, 255), "see": (52, 211, 102)}
KEY = [("new", "new"), ("do", "what you set"), ("see", "what to look at")]
PANEL, TEXT, MUTED = (24, 26, 32), (236, 238, 242), (150, 156, 168)
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
MEDIUM = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
PAD, STROKE, RADIUS = 6, 4, 15


def font(path, size):
    return ImageFont.truetype(path, size, index=1)


def wrap(draw, text, face, width):
    lines, line = [], ""
    for word in text.split(" "):
        trial = word if not line else line + " " + word
        if draw.textlength(trial, font=face) <= width:
            line = trial
            continue
        if line:
            lines.append(line)
        line = word
        while draw.textlength(line, font=face) > width:
            cut = len(line) - 1
            while cut > 1 and draw.textlength(line[:cut], font=face) > width:
                cut -= 1
            lines.append(line[:cut])
            line = line[cut:]
    return lines + [line]


def badge(draw, cx, cy, n, color, face):
    draw.ellipse([cx - RADIUS - 2, cy - RADIUS - 2, cx + RADIUS + 2, cy + RADIUS + 2], fill=(0, 0, 0))
    draw.ellipse([cx - RADIUS, cy - RADIUS, cx + RADIUS, cy + RADIUS], fill=color)
    draw.text((cx, cy - 1), str(n), font=face, fill=(255, 255, 255), anchor="mm")


def main(raw, marks_file, out):
    spec = json.load(open(marks_file, encoding="utf-8"))
    shot = Image.open(raw).convert("RGB")
    width, height = shot.size
    scratch = ImageDraw.Draw(shot)
    title_face, text_face, key_face, num_face = font(BOLD, 24), font(MEDIUM, 19), font(MEDIUM, 15), font(BOLD, 18)

    rows = [(m, wrap(scratch, m["text"], text_face, width - 90)) for m in spec["marks"]]
    notes = [wrap(scratch, "Note: " + note, text_face, width - 60) for note in spec.get("notes", [])]
    title_h = 52 if spec.get("title") else 0
    legend_h = 20 + sum(len(lines) * 27 + 9 for _, lines in rows) + sum(len(lines) * 27 + 9 for lines in notes) + 38
    canvas = Image.new("RGB", (width, title_h + height + legend_h), PANEL)
    canvas.paste(shot, (0, title_h))
    draw = ImageDraw.Draw(canvas)
    if title_h:
        draw.text((20, title_h // 2), spec["title"], font=title_face, fill=TEXT, anchor="lm")

    for m in spec["marks"]:
        assert m["kind"] in COLORS, m
        x, y, w, h = m["box"]
        assert 0 <= x and 0 <= y and x + w <= width and y + h <= height, ("box outside the picture", m)
        box = [x - PAD, y - PAD + title_h, x + w + PAD, y + h + PAD + title_h]
        draw.rounded_rectangle([box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2], radius=10, outline=(0, 0, 0), width=STROKE + 4)
        draw.rounded_rectangle(box, radius=8, outline=COLORS[m["kind"]], width=STROKE)
    for m in spec["marks"]:
        x, y, w, h = m["box"]
        cx = min(max(x - PAD, RADIUS + 3), width - RADIUS - 3)
        cy = min(max(y - PAD + title_h, title_h + RADIUS + 3), title_h + height - RADIUS - 3)
        badge(draw, cx, cy, m["n"], COLORS[m["kind"]], num_face)

    y = title_h + height + 20
    for m, lines in rows:
        badge(draw, 36, y + 13, m["n"], COLORS[m["kind"]], num_face)
        for line in lines:
            draw.text((66, y), line, font=text_face, fill=TEXT)
            y += 27
        y += 9
    for lines in notes:
        for line in lines:
            draw.text((24, y), line, font=text_face, fill=MUTED)
            y += 27
        y += 9
    x = 20
    for kind, label in KEY:
        draw.rounded_rectangle([x, y + 6, x + 22, y + 22], radius=4, outline=COLORS[kind], width=3)
        draw.text((x + 30, y + 14), label, font=key_face, fill=MUTED, anchor="lm")
        x += 30 + int(draw.textlength(label, font=key_face)) + 28
    canvas.save(out)
    print(out, canvas.size, len(spec["marks"]), "marks")


if __name__ == "__main__":
    main(*sys.argv[1:4])
