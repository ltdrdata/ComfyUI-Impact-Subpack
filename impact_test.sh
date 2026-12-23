#!/bin/bash
# impact_test.sh <base url> <name of the side> <Impact Pack checkout> <ComfyUI-extension-tutorials checkout> <picture> <scratch folder>
# tests/test_e2e_sam_tutorials.py of the Impact Pack, the cases that use UltralyticsDetectorProvider, in Chrome. The server runs with --cache-none, which the test asks for.
# Chrome gets a proxy that does not exist, so no page request leaves this machine. The traces of the test are deleted.
set -eu
url=$1 side=$2 impact=$3 tutorials=$4 picture=$5 scratch=$6
rm -rf "${scratch:?}"; mkdir -p "$scratch/pack" "$scratch/input"
git -C "$impact" archive HEAD | tar -x -C "$scratch/pack"
cp "$picture" "$scratch/input/ComfyUI_temp_xltgv_00001_.png"  # the name that the tutorial workflow holds
# A toast of the page can cover the settings dialog that the test clicks
cat > "$scratch/no_toasts.py" <<'P'
import e2e_ui
start = e2e_ui.ComfyUI.__init__


def without_toasts(self, page, args):
    start(self, page, args)
    page.add_style_tag(content="ol.z-toast, .p-toast { display: none !important; }")


e2e_ui.ComfyUI.__init__ = without_toasts
P
export http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
export IMPACT_E2E_BASE_URL=$url IMPACT_TUTORIALS_DIR=$tutorials IMPACT_E2E_TUTORIAL_IMAGE=$scratch/input/ComfyUI_temp_xltgv_00001_.png IMPACT_E2E_ARTIFACTS=$scratch/artifacts
echo "== Impact Pack $(git -C "$impact" rev-parse --short HEAD), tests/test_e2e_sam_tutorials.py -k detector-png, with the Subpack: $side"
(cd "$scratch/pack" && COLUMNS=260 PYTHONPATH=$scratch:$scratch/pack/tests python -m pytest -p no_toasts -v -rf -p no:cacheprovider -W ignore tests/test_e2e_sam_tutorials.py -k detector-png 2>&1) > "$scratch/output.txt" || true
grep -E "^>  |^E  |PASSED|FAILED|ERROR|(passed|failed).* in " "$scratch/output.txt" | sed "s#$scratch#.#g" | sed -E "s/=+ (.*) =+/\1/" | cut -c1-240
python - "$scratch" <<'P'
import json, sys, zipfile
from pathlib import Path
from urllib.parse import urlsplit
hosts = set()
for trace in Path(sys.argv[1]).rglob("trace.zip"):
    with zipfile.ZipFile(trace) as archive:
        for name in archive.namelist():
            if name.endswith(".network"):
                for line in archive.read(name).decode().splitlines():
                    entry = json.loads(line).get("snapshot", {})
                    if entry.get("response", {}).get("status", -1) > 0:
                        hosts.add(urlsplit(entry["request"]["url"].removeprefix("blob:")).hostname)
    trace.unlink()
print("hosts that answered the page:", sorted(host for host in hosts if host))
P
