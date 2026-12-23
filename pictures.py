"""pictures.py <out folder> <folder for the pictures>: boxes and captions on copies of the screenshots. The screenshots stay as taken."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

OUT, TO = Path(sys.argv[1]), Path(sys.argv[2])
HERE = Path(__file__).resolve().parent
TO.mkdir(parents=True, exist_ok=True)
page = {side: {r["step"]: r for r in json.loads((OUT / f"{side}-page.json").read_text())["records"]} for side in ("base", "head")}
base_run, auto_run = page["base"]["run of the workflow saved on the base"], page["head"]["run of the workflow saved on the base"]
compared = {r["what"]: r for r in json.loads((OUT / "comparison.json").read_text())}
measured = lambda what, start="The picture after FaceDetailer. Measured: ": start + "{differ:,} of {pixels:,} pixels differ from ".format(**compared[what])
cpu_run, again_run = page["head"]["run on CPU"], page["head"]["run after AUTO is chosen again"]


def row(box, below=0):
    """A widget row, drawn close to its text so that the rows around it stay readable."""
    return [box[0], box[1] + 2, box[2], box[3] - 3 + below]


def whole(box):
    """A node, below the badge of its pack and with the cross of SEGM_DETECTOR."""
    return [box[0], box[1] + 6, box[2] + 14, box[3] - 9]


def draw(name, picture, title, marks):
    raw, spec = TO / f"{name}.raw.png", TO / f"{name}.marks.json"
    picture.save(raw)
    spec.write_text(json.dumps({"title": title, "marks": [{"n": n, "kind": kind, "box": box, "text": text} for n, (kind, box, text) in enumerate(marks, 1)]}))
    subprocess.run([sys.executable, str(HERE / "annotate.py"), str(raw), str(spec), str(TO / f"{name}.png")], check=True)
    raw.unlink(), spec.unlink()


def crop(shot, box):
    """The part of a screenshot, and a function that gives the box of a node or widget in it."""
    rects = json.loads((OUT / f"{shot}.rects.json").read_text())
    picture = Image.open(OUT / f"{shot}.png").convert("RGB").crop(box)

    def at(node, widget=None, dx=0, dy=0):
        x, y, w, h = rects[node]["widgets"][widget] if widget else rects[node]["node"]
        return [x - box[0] + dx, y - box[1] + dy, w, h]
    return picture, at


VIEW = (395, 85, 1760, 1045)


def faces(run):
    """The separate white parts of the mask that FaceDetailer gave: one for each face that was found."""
    mask = np.asarray(Image.open(OUT / run["mask"]).convert("L"))
    return cv2.connectedComponents((mask > 127).astype("uint8"))[0] - 1


def run_picture(name, shot, title, node_mark, device_text, run, mask_text, picture_text):
    picture, at = crop(shot, VIEW)
    kind, widget, text = node_mark
    draw(name, picture, title, [(kind, row(at("9", widget)) if widget else whole(at("9")), text), ("see", at("15"), device_text),
                                ("see", at("16"), f"What was detected: the mask of FaceDetailer, one white box for each of the {faces(run)} faces. {mask_text}".strip()), ("see", at("12"), picture_text)])


where = lambda run: run["device"][0].split("model weights on ")[1].replace("cpu", "CPU")
run_picture("red-no-choice", "base-screen-old", "Before: the node has no choice of the device", ("see", None, "UltralyticsDetectorProvider has one widget, model_name."),
            f"The detection ran on {where(base_run)}. This node reads the device; it is a measuring node, not part of the change.", base_run, "", "The picture after FaceDetailer.")
run_picture("step-1-auto", "head-screen-old", "1. The same saved workflow, opened with this change", ("new", "device_mode", "The new widget. It is AUTO in a workflow that was saved without it."),
            f"The detection ran on {where(auto_run)}, as before (read by a measuring node that is not part of the change).", auto_run,
            measured("page, mask of the faces: AUTO on head against base", "") + "the mask before the change.", measured("page: old workflow, base and head") + "the picture before the change.")
picture, at = crop("head-screen-menu", (395, 460, 1005, 665))
draw("step-2-choose-cpu", picture, "2. Click device_mode and choose CPU", [("do", row(at("9", "device_mode"), below=36), "The menu offers AUTO and CPU.")])
run_picture("step-3-cpu", "head-screen-cpu", "3. Run with CPU", ("do", "device_mode", "device_mode is CPU. The model and the links are the same."),
            f"The detection ran on the {where(cpu_run)}. The GPU stays visible to PyTorch, for the sampling.", cpu_run,
            "The same boxes as with AUTO: " + measured("page, mask of the faces: CPU against AUTO", "").replace(" from ", "."), measured("page: CPU against AUTO, bbox model") + "the run with AUTO (face_yolov8m.pt).")
run_picture("step-4-auto-again", "head-screen-auto-again", "4. Choose AUTO again and run", ("do", "device_mode", "device_mode is AUTO again."),
            f"The detection ran on {where(again_run)} again.", again_run,
            measured("page, mask of the faces: AUTO again against base", "") + "the mask before the change.", measured("page: AUTO again, base and head") + "the picture before the change.")
left, at_left = crop("base-screen-close-nodes", (60, 100, 600, 500))
right, at_right = crop("head-screen-close-nodes", (60, 100, 600, 500))
pair = Image.new("RGB", (left.width + 20 + right.width, left.height), (24, 26, 32))
pair.paste(left, (0, 0)), pair.paste(right, (left.width + 20, 0))
widgets = at_right("1", "model_name", dx=left.width + 20)
widgets[3] += 18  # with what is left of device_mode under it
draw("close-nodes", pair, "A node right under the detector node. Left: before. Right: after",
     [("see", whole(at_left("1")), "Before: the detector node ends where the next node begins."),
      ("new", widgets, "With this change it is one widget row longer, and the next node covers a part of device_mode. Move that node down.")])

# The masks of the segm model: the person whose masks differ the most
masks = {mode: [np.asarray(Image.open(f).convert("L")) > 127 for f in sorted(OUT.glob(f"head-mask-{mode}-*.png"))] for mode in ("auto", "cpu")}
person = max(range(len(masks["auto"])), key=lambda n: (masks["auto"][n] != masks["cpu"][n]).sum())
on_auto, on_cpu = masks["auto"][person], masks["cpu"][person]
YELLOW, PURPLE, ZOOM, PART = (255, 205, 0), (190, 80, 255), 6, 60


def plain(mask):
    return np.repeat((mask * 235).astype("uint8")[:, :, None], 3, axis=2)


def densest(marked, size):
    """The square of the picture with the most marked pixels."""
    total = np.pad(marked.astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    windows = total[size:, size:] - total[:-size, size:] - total[size:, :-size] + total[:-size, :-size]
    return [int(v) for v in np.unravel_index(windows.argmax(), windows.shape)]


both = plain(on_auto & on_cpu)
both[on_cpu & ~on_auto], both[on_auto & ~on_cpu] = YELLOW, PURPLE
ys, xs = np.where(on_auto | on_cpu)
frame = (max(int(xs.min()) - 30, 0), max(int(ys.min()) - 30, 0), min(int(xs.max()) + 30, on_auto.shape[1]), min(int(ys.max()) + 30, on_auto.shape[0]))
wide, high = frame[2] - frame[0], frame[3] - frame[1]
top, left_edge = densest(on_auto != on_cpu, PART)
rows, columns = np.where((on_auto != on_cpu)[top:top + PART, left_edge:left_edge + PART])
top, left_edge = (int(np.clip(start + marked.mean() - PART / 2, low, high_end - PART)) for start, marked, low, high_end in ((top, rows, frame[1], frame[3]), (left_edge, columns, frame[0], frame[2])))
only_there = [plain(on_auto), plain(on_cpu)]
only_there[0][on_auto & ~on_cpu], only_there[1][on_cpu & ~on_auto] = PURPLE, YELLOW
sheet = Image.new("RGB", (3 * wide + 60 + PART * ZOOM, max(high, 2 * PART * ZOOM + 20)), (70, 74, 84))
for i, view in enumerate((plain(on_auto), plain(on_cpu), both)):
    sheet.paste(Image.fromarray(view).crop(frame), (i * (wide + 20), 0))
for i, view in enumerate(only_there):
    part = Image.fromarray(view).crop((left_edge, top, left_edge + PART, top + PART)).resize((PART * ZOOM, PART * ZOOM), Image.NEAREST)
    sheet.paste(part, (3 * (wide + 20), i * (PART * ZOOM + 20)))
only_cpu, only_auto = int((on_cpu & ~on_auto).sum()), int((on_auto & ~on_cpu).sum())
part_of = lambda marked: int(marked[top:top + PART, left_edge:left_edge + PART].sum())
zoomed = [3 * (wide + 20) + 6, PART * ZOOM - 12]
draw("segm-masks", sheet, "The mask of one person from the segm model, on AUTO and on CPU",
     [("see", [6, 6, wide - 12, high - 12], "AUTO, the mask at full size. White is inside the mask."), ("see", [wide + 26, 6, wide - 12, high - 12], "CPU, the same person."),
      ("see", [2 * (wide + 20) + left_edge - frame[0], top - frame[1], PART, PART],
       f"Both masks on each other. Yellow: only in the mask on CPU, {only_cpu:,} pixels. Purple: only in the mask on AUTO, {only_auto:,} pixels. White: in both, {int((on_auto & on_cpu).sum()):,} pixels. The box is the part of 4 and 5."),
      ("see", [zoomed[0], 6, zoomed[1], zoomed[1]], f"That part on AUTO, {ZOOM} times as large. Purple, as in 3: the {part_of(on_auto & ~on_cpu)} pixels that the mask on CPU does not have."), ("see", [zoomed[0], PART * ZOOM + 26, zoomed[1], zoomed[1]], f"The same part on CPU. Yellow, as in 3: {part_of(on_cpu & ~on_auto)} pixels that the mask on AUTO does not have." if part_of(on_cpu & ~on_auto) else "The same part on CPU.")])
print("segm masks: person", person, "of", len(masks["auto"]), "only CPU", only_cpu, "only AUTO", only_auto, "part", left_edge, top)

auto, cpu = (Image.open(OUT / f"head-api-segm-{mode}.png").convert("RGB") for mode in ("auto", "cpu"))
difference = np.abs(np.asarray(auto).astype(int) - np.asarray(cpu)).max(axis=2)
SIZE = 400
y, x = densest(difference, SIZE)
THRESHOLD = 8
strong = difference > THRESHOLD
dimmed = (np.asarray(auto) * 0.35).astype("uint8")
dimmed[strong] = (255, 86, 48)
count = int(strong[y:y + SIZE, x:x + SIZE].sum())
sheet = Image.new("RGB", (3 * SIZE + 40, SIZE), (24, 26, 32))
for i, picture in enumerate((auto, cpu, Image.fromarray(dimmed))):
    sheet.paste(picture.crop((x, y, x + SIZE, y + SIZE)), (i * (SIZE + 20), 0))
draw("segm-auto-and-cpu", sheet, "The final picture after FaceDetailer sampled inside those masks: AUTO and CPU",
     [("see", [6, 6, SIZE - 12, SIZE - 12], "AUTO. The part of the picture that differs the most, at full size."), ("see", [SIZE + 26, 6, SIZE - 12, SIZE - 12], "CPU. The same part."),
      ("see", [2 * SIZE + 46, 6, SIZE - 12, SIZE - 12], f"A difference map, made from the two pictures. Orange: the {count:,} of {SIZE * SIZE:,} pixels of this part that differ by more than {THRESHOLD} of 255, over a dimmed copy of AUTO.")])
print("segm window", x, y, "marked", count)

picture, at = crop("head-screen-nodes-2", VIEW)
x, y, w, h = at("9")
draw("nodes-2", picture, "The old workflow opened with Nodes 2.0 on", [("new", [x, y + 6, w, h], "UltralyticsDetectorProvider with its two rows, model_name and device_mode (AUTO). The workflow was only opened here. Nothing was run.")])
