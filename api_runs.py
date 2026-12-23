"""api_runs.py <base url> <side> <out folder> <input folder of the server>

Posts prompts to POST /prompt: detection alone (device, boxes, masks) and FaceDetailer (the final picture), for a bbox and a segm model.
On the head also AUTO, CPU, AUTO, CPU in a row without /free in between, as in normal use.
Writes <side>-api.json and the pictures. The first side that runs also makes friends.png, the picture of all runs, in the out folder."""
import json
import sys
import time
from pathlib import Path

import graphs

server, side, out = graphs.Server(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
SOURCE = out / graphs.PICTURE
INPUT = Path(sys.argv[4])  # the input folder of the server
if not SOURCE.exists():
    SOURCE.write_bytes(server.pictures(server.run(graphs.source())["outputs"], "7")[0])
(INPUT / graphs.PICTURE).write_bytes(SOURCE.read_bytes())

records = []


def note(**record):
    records.append(record)
    print(json.dumps({k: v for k, v in record.items() if k != "segs"}), flush=True)
    (out / f"{side}-api.json").write_text(json.dumps(records, indent=1) + "\n")


def control(when):
    reply = server.run(graphs.control())
    name = f"{side}-control-{when}.png"
    (out / name).write_bytes(server.pictures(reply["outputs"], "12")[0])
    note(run="control", when=when, http=reply["http"], prompt_id=reply["prompt_id"], status=reply["status"], picture=name)


control("first")


def detect(run, model, mode, free=True, **extra):
    prompt = graphs.detection(model, mode)
    reply = server.run(prompt, free)
    for node, name in (("20", "BBOX_DETECTOR"), ("30", "SEGM_DETECTOR")):
        if node in prompt:
            numbers = json.loads(reply["outputs"][node + "2"]["text"][0])
            note(run=run, **extra, model=model, device_mode=mode, output=name, http=reply["http"], prompt_id=reply["prompt_id"], status=reply["status"], **numbers["state"],
                 found=len(numbers["found"]), segs=numbers["found"])
    return server.pictures(reply["outputs"], "303") if "30" in prompt else []


# CPU first: until AUTO has run once, no detection has put anything on the GPU
for mode in ("CPU", None, "AUTO", "CPU"):
    for model in (graphs.BBOX, graphs.SEGM):
        for n, mask in enumerate(detect("detection", model, mode)):
            (out / f"{side}-mask-{(mode or 'without').lower()}-{n}.png").write_bytes(mask)

if side == "head":
    for model in (graphs.BBOX, graphs.SEGM):
        for n, mode in enumerate(("AUTO", "CPU", "AUTO", "CPU"), 1):
            detect("in a row, no /free in between", model, mode, free=n == 1, number=n)
        time.sleep(15)  # the garbage collection of ComfyUI runs at most every 10 s
        note(run="15 s after the last prompt of the row", model=model, torch_gpu_memory_MiB=server.gpu_memory())

wrong = server.run(graphs.detection(graphs.BBOX, "GPU"))
note(run="a value outside the list", device_mode="GPU", http=wrong["http"], status=wrong.get("status"),
     node_errors=[e["message"] + ": " + e["details"] for n in (wrong["node_errors"] or {}).values() for e in n["errors"]])

for model in (graphs.BBOX, graphs.SEGM):
    for mode in (None, "AUTO", "CPU"):
        reply = server.run(graphs.face_detailer(model, mode))
        name = f"{side}-api-{model.split('/')[0]}-{(mode or 'without').lower()}.png"
        (out / name).write_bytes(server.pictures(reply["outputs"], "12")[0])
        note(run="FaceDetailer", model=model, device_mode=mode, http=reply["http"], prompt_id=reply["prompt_id"], status=reply["status"], faces=len(reply["outputs"]["13"]["images"]),
             device=reply["outputs"]["15"]["text"][0].split("\n"), picture=name)
control("after-the-prompts")
