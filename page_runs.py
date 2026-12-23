"""page_runs.py <base url> base|head <out folder> <input folder of the server>

The use of the node in the ComfyUI page (Chrome). base: builds the workflow, saves it as old-workflow.json and runs it.
head: opens that file, runs it, chooses CPU in the menu, runs, saves, opens the saved file in a new page, goes back to AUTO, runs.
Writes <side>-page.json, the pictures, the screenshots and, for each screenshot, the rectangles of the nodes and widgets."""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

import graphs

BASE, SIDE, OUT, INPUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
server = graphs.Server(BASE)
(INPUT / graphs.PICTURE).write_bytes((OUT / graphs.PICTURE).read_bytes())
SCALE, LEFT, TOP = 0.85, 80, 135
PLACES = {"1": [0, 0, 330, 98], "4": [0, 180, 330, 330], "2": [400, 0, 330, 130], "3": [400, 210, 330, 130], "9": [400, 430, 330, 0],
          "11": [870, 0, 380, 0], "16": [1320, 0, 620, 482], "12": [1320, 556, 620, 482], "14": [400, 650, 400, 46], "15": [400, 760, 400, 190]}
READY = "() => window.app?.graph && window.LiteGraph && Object.keys(LiteGraph.registered_node_types).length > 100"
SETTINGS = """async vue => { for (const [k, v] of [['Comfy.Locale', 'en'], ['Comfy.TutorialCompleted', true], ['Comfy.VueNodes.Enabled', vue], ['LiteGraph.Canvas.MinFontSizeForLOD', 1],
    ['Comfy.Minimap.Visible', false], ['Comfy.Graph.CanvasInfo', false]]) await app.extensionManager.setting.set(k, v) }"""
WIDGETS = "id => app.graph.getNodeById(id).widgets.map(w => [w.name, w.value])"
RECTS = """() => { const ds = app.canvas.ds, frame = app.canvas.canvas.getBoundingClientRect(), title = LiteGraph.NODE_TITLE_HEIGHT;
    const box = (x, y, w, h) => [(x + ds.offset[0]) * ds.scale + frame.left, (y + ds.offset[1]) * ds.scale + frame.top, w * ds.scale, h * ds.scale].map(Math.round);
    return Object.fromEntries(app.graph._nodes.map(n => [n.id, {type: n.type, node: box(n.pos[0], n.pos[1] - title, n.size[0], n.size[1] + title),
        widgets: Object.fromEntries((n.widgets ?? []).filter(w => (w.last_y ?? w.y) != null).map(w => [w.name, box(n.pos[0] + 10, n.pos[1] + (w.last_y ?? w.y), n.size[0] - 20, 20)]))}])); }"""
records, hosts, answered = [], {}, set()


def note(step, **record):
    records.append({"step": step, **record})
    print(json.dumps(records[-1]), flush=True)
    (OUT / f"{SIDE}-page.json").write_text(json.dumps({"records": records, "requests_by_host": hosts}, indent=1) + "\n")


def count(request):
    if request.url.startswith("http"):
        host = request.url.split("/")[2]
        hosts[host] = hosts.get(host, 0) + 1


def answer(response):
    if response.url.startswith("http"):
        answered.add(response.url.split("/")[2])


def open_page(browser, vue=False):
    page = browser.new_context(viewport={"width": 1800, "height": 1100}, locale="en-US").new_page()
    page.on("request", count)
    page.on("response", answer)
    for _ in range(2):
        page.goto(BASE)
        page.wait_for_function(READY, timeout=120000)
        page.evaluate(SETTINGS, vue)
    page.wait_for_timeout(2500)
    page.keyboard.press("Escape")
    return page


def open_file(page, file):
    nodes = json.loads(Path(file).read_text())
    page.evaluate("() => { window.before = [...app.graph._nodes] }")
    page.locator("#comfy-file-input").set_input_files(str(file))
    page.wait_for_function("n => !app.configuringGraph && app.graph._nodes.length === n && app.graph._nodes.every(x => !window.before.includes(x))",
                           arg=len(nodes.get("nodes", nodes)), timeout=60000)
    page.wait_for_timeout(1500)
    tabs = page.get_by_test_id("workflow-tab")
    while tabs.count() > 1:
        tabs.first.hover()
        tabs.first.get_by_test_id("close-workflow-button").click()
        page.wait_for_timeout(700)
        for answer in ("Close anyway", "No"):
            button = page.get_by_role("button", name=answer, exact=True)
            if button.count():
                button.first.click()
                page.wait_for_timeout(700)


def save(page, file):
    file.write_text(json.dumps(page.evaluate("async () => (await app.graphToPrompt()).workflow"), indent=1) + "\n")


def shoot(page, name, menu=False):
    page.add_style_tag(content="ol.z-toast, .p-toast { display: none !important; }")
    if not menu:
        page.mouse.move(1795, 1095)
    page.wait_for_timeout(1500)
    page.screenshot(path=str(OUT / f"{SIDE}-{name}.png"))
    (OUT / f"{SIDE}-{name}.rects.json").write_text(json.dumps(page.evaluate(RECTS), indent=1) + "\n")


def view(page, x=0, y=0, scale=SCALE):
    page.evaluate("""([x, y, scale, left, top]) => { app.canvas.deselectAll?.(); const f = app.canvas.canvas.getBoundingClientRect(); app.canvas.ds.scale = scale;
        app.canvas.ds.offset = [(left - f.left) / scale - x, (top - f.top) / scale - y]; app.canvas.setDirty(true, true); }""", [x, y, scale, LEFT, TOP])
    page.wait_for_timeout(500)


def choose(page, value, shot=None):
    x, y, w, h = page.evaluate(RECTS)["9"]["widgets"]["device_mode"]
    page.mouse.click(x + w / 2, y + h / 2)
    page.wait_for_timeout(700)
    items = page.get_by_role("menuitem").all_inner_texts()
    if shot:
        shoot(page, shot, menu=True)
    page.get_by_role("menuitem", name=value, exact=True).click()
    page.wait_for_timeout(500)
    note(f"{value} chosen in the menu", menu=items, widgets=page.evaluate(WIDGETS, 9))


def run(page, step, shot):
    server.call("/free", {"free_memory": True, "unload_models": True})
    page.wait_for_timeout(2000)
    with page.expect_response(lambda r: r.url.endswith("/prompt") and r.request.method == "POST") as sent:
        page.get_by_test_id("queue-button").click()
    entry = server.wait(sent.value.json()["prompt_id"])
    device = entry["outputs"]["15"]["text"][0]
    page.wait_for_function("""([files, text]) => Object.entries(files).every(([id, file]) => app.graph.getNodeById(Number(id)).imgs?.every(i => i.complete && i.naturalWidth && i.src.includes(file)))
        && app.graph.getNodeById(15).widgets.some(w => w.value === text)""", arg=[{node: entry["outputs"][node]["images"][0]["filename"] for node in ("12", "16")}, device], timeout=60000)
    # Notices such as "Job completed" cover the upper right corner for some seconds: wait until there was none for 3 s
    page.evaluate("() => { window.lastNotice = performance.now() }")
    page.wait_for_function("""() => { if ([...document.querySelectorAll('body *')].some(e => !e.children.length && /^(\\d+ )?jobs? (completed|failed|queued|added)/i.test(e.textContent.trim()) && e.checkVisibility()))
        window.lastNotice = performance.now(); return performance.now() - window.lastNotice > 3000 }""", timeout=60000)
    picture, mask = f"{SIDE}-page-{shot}.png", f"{SIDE}-page-{shot}-mask.png"
    (OUT / picture).write_bytes(server.pictures(entry["outputs"], "12")[0])
    (OUT / mask).write_bytes(server.pictures(entry["outputs"], "16")[0])
    shoot(page, f"screen-{shot}")
    note(step, prompt_id=entry["prompt_id"], status=entry["status"], errors=entry["errors"], widgets=page.evaluate(WIDGETS, 9),
         device=device.split("\n"), picture=picture, mask=mask)


def build(page):
    prompt = graphs.face_detailer(graphs.BBOX, None)
    del prompt["13"]
    (OUT / "prompt.api.json").write_text(json.dumps(prompt, indent=1))
    open_file(page, OUT / "prompt.api.json")
    page.evaluate("""places => { for (const [id, [x, y, w, h]] of Object.entries(places)) { const n = app.graph.getNodeById(Number(id)), min = n.computeSize();
        n.pos = [x, y]; n.setSize([Math.max(w, min[0]), h || min[1]]); }
        for (const n of app.graph._nodes) for (const w of n.widgets ?? []) if (w.name === 'control_after_generate') w.value = 'fixed'; }""", PLACES)
    save(page, OUT / "old-workflow.json")
    page.evaluate("""() => { app.graph.clear(); const a = LiteGraph.createNode('UltralyticsDetectorProvider'), b = LiteGraph.createNode('EmptyLatentImage');
        app.graph.add(a); app.graph.add(b); a.pos = [0, 0]; a.setSize([330, a.computeSize()[1]]); b.setSize([330, b.computeSize()[1]]); b.pos = [0, a.size[1] + LiteGraph.NODE_TITLE_HEIGHT];
        a.widgets[0].value = 'bbox/face_yolov8m.pt'; }""")
    save(page, OUT / "old-workflow-close-nodes.json")


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", args=["--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1"])
    page = open_page(browser)
    if SIDE == "base":
        build(page)
        page = open_page(browser)
    open_file(page, OUT / "old-workflow.json")
    view(page)
    note("the workflow saved on the base is opened", widgets=page.evaluate(WIDGETS, 9), node_size=page.evaluate("() => [...app.graph.getNodeById(9).size]"))
    run(page, "run of the workflow saved on the base", "old")
    if SIDE == "head":
        choose(page, "CPU", shot="screen-menu")
        run(page, "run on CPU", "cpu")
        save(page, OUT / "cpu-workflow.json")
        page = open_page(browser)
        open_file(page, OUT / "cpu-workflow.json")
        view(page)
        note("the workflow saved with CPU is opened in a new page", widgets=page.evaluate(WIDGETS, 9))
        choose(page, "AUTO")
        run(page, "run after AUTO is chosen again", "auto-again")
        plain = json.loads((OUT / "old-workflow.json").read_text())
        for node in plain["nodes"]:
            node.pop("widgets_values_named", None)
        (OUT / "old-workflow-positional.json").write_text(json.dumps(plain))
        for by_name in (True, False):
            page.evaluate("v => app.extensionManager.setting.set('Comfy.Workflow.NamedValuesRestore', v)", by_name)
            for file in ("old-workflow.json", "old-workflow-positional.json", "cpu-workflow.json"):
                open_file(page, OUT / file)
                note("values after opening", file=file, restore_by_name=by_name, widgets=page.evaluate(WIDGETS, 9))
    open_file(page, OUT / "old-workflow-close-nodes.json")
    view(page, y=-30, scale=1.5)
    note("a node right under the detector node", node_sizes=page.evaluate("() => app.graph._nodes.map(n => [n.type, [...n.size]])"))
    shoot(page, "screen-close-nodes")
    if SIDE == "head":
        page = open_page(browser, vue=True)
        open_file(page, OUT / "old-workflow.json")
        view(page)
        shoot(page, "screen-nodes-2")
        note("the old workflow with Nodes 2.0", widgets=page.evaluate(WIDGETS, 9), text=page.locator("[data-node-id='9']").first.inner_text().split("\n"))
    entry = server.run(graphs.control())
    (OUT / f"{SIDE}-control-after-the-page.png").write_bytes(server.pictures(entry["outputs"], "12")[0])
    note("control", prompt_id=entry["prompt_id"], status=entry["status"], picture=f"{SIDE}-control-after-the-page.png")
    note("requests of the page to other hosts, which the browser was started to block", asked=sorted(h for h in hosts if not h.startswith("127.0.0.1")),
         answered=sorted(h for h in answered if not h.startswith("127.0.0.1")))
    browser.close()
