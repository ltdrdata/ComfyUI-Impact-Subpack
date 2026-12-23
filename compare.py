"""compare.py <out folder>: the final pictures and the detections of the runs against each other. Writes comparison.json."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(sys.argv[1])
CONTROLS = ("first", "after-the-prompts", "after-the-page")
PAIRS = [(f"control, {when}: base and head", f"base-control-{when}", f"head-control-{when}") for when in CONTROLS]
PAIRS += [(f"control on {side}: first and {when}", f"{side}-control-first", f"{side}-control-{when}") for side in ("base", "head") for when in CONTROLS[1:]]
PAIRS += [("what the control draws: the input picture against the control", "friends", "base-control-first")]
PAIRS += [("page: old workflow, base and head", "base-page-old", "head-page-old"), ("page: AUTO again, base and head", "base-page-old", "head-page-auto-again"),
         ("page: CPU against AUTO, bbox model", "head-page-cpu", "head-page-old")]
PAIRS += [("page, mask of the faces: AUTO on head against base", "base-page-old-mask", "head-page-old-mask"), ("page, mask of the faces: CPU against AUTO", "head-page-cpu-mask", "head-page-old-mask"),
          ("page, mask of the faces: AUTO again against base", "base-page-old-mask", "head-page-auto-again-mask")]
for kind in ("bbox", "segm"):
    PAIRS += [(f"API, {kind} model: prompt without device_mode, base and head", f"base-api-{kind}-without", f"head-api-{kind}-without"),
              (f"API, {kind} model: AUTO on head against base", f"base-api-{kind}-without", f"head-api-{kind}-auto"),
              (f"API, {kind} model: CPU against AUTO", f"head-api-{kind}-cpu", f"head-api-{kind}-auto")]
rows = []
for what, a, b in PAIRS:
    x, y = (np.asarray(Image.open(OUT / f"{n}.png").convert("RGB")).astype(int) for n in (a, b))
    d = np.abs(x - y).max(axis=2)
    rows.append({"what": what, "a": a + ".png", "b": b + ".png", "pixels": d.size, "differ": int((d > 0).sum()), "differ_percent": round(100 * float((d > 0).mean()), 2),
                 "differ_by_more_than_8": int((d > 8).sum()), "more_than_8_percent": round(100 * float((d > 8).mean()), 2), "largest": int(d.max())})
runs = {side: [r for r in json.loads((OUT / f"{side}-api.json").read_text()) if r["run"] == "detection"] for side in ("base", "head")}
pick = lambda side, model, output, mode: next(r["segs"] for r in runs[side] if (r["model"], r["output"], r["device_mode"]) == (model, output, mode))
for model, output in dict.fromkeys((r["model"], r["output"]) for r in runs["head"]):
    for what, a, b in (("without device_mode, base and head", pick("base", model, output, None), pick("head", model, output, None)),
                       ("AUTO on head against base", pick("base", model, output, None), pick("head", model, output, "AUTO")),
                       ("CPU against AUTO", pick("head", model, output, "CPU"), pick("head", model, output, "AUTO"))):
        rows.append({"what": f"detection, {model}, {output}: {what}", "found": [len(a), len(b)], "equal_masks": sum(s["mask_sha256"] == t["mask_sha256"] for s, t in zip(a, b)),
                     "equal_crop_regions": sum(s["crop_region"] == t["crop_region"] for s, t in zip(a, b)),
                     "largest_box_difference_px": round(max(abs(p - q) for s, t in zip(a, b) for p, q in zip(s["bbox"], t["bbox"])), 5),
                     "largest_mask_area_difference_percent": round(max(100 * abs(s["mask_area"] - t["mask_area"]) / t["mask_area"] for s, t in zip(a, b)), 2)})
mask = lambda side, mode, n: np.asarray(Image.open(OUT / f"{side}-mask-{mode}-{n}.png").convert("L")) > 127
count = len(list(OUT.glob("head-mask-auto-*.png")))
for what, a, b in (("AUTO on head against base", ("base", "without"), ("head", "auto")), ("CPU against AUTO", ("head", "cpu"), ("head", "auto"))):
    differ = [int((mask(*a, n) != mask(*b, n)).sum()) for n in range(count)]
    rows.append({"what": f"masks of the segm model, SEGM_DETECTOR, person by person: {what}", "pixels_that_differ": differ, "of": [int(mask(*b, n).sum()) for n in range(count)]})
(OUT / "comparison.json").write_text(json.dumps(rows, indent=1) + "\n")
for row in rows:
    print(json.dumps(row))
changed = [row["what"] for row in rows if row["what"].startswith("control") and row["differ"]]
if changed:
    sys.exit(f"the control differs, so this run compares nothing: {changed}")
