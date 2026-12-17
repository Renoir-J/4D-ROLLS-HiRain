"""Offline report generated entirely from the local G0–G6 evidence."""
import json
from pathlib import Path

from rolls.common import read_json, write


def dashboard(root):
    path = Path(root)/"reports"
    g0 = read_json(path/"G0.json")["results"]
    g4 = read_json(path/"G4.json")["results"]
    g5 = read_json(path/"G5.json")["results"]
    data = dict(version=g0["version"], frames=g0["frames"], grid=g0["config"]["grid"],
                hash=g0["hash"]["val"], hardware=g0["environment"]["gpu"],
                export=g5["verification"], models={}, scenes=[])
    for name in ("stage1", "stage2", "joint_dev", "direct_dev", "conditional_dev", "binary"):
        result = (g4 if name.startswith("stage") else g5)["results"][name]
        record = dict(threshold=result["selection"]["threshold"], windows=result["metrics"],
                      geometry=result["geometry"])
        if "profile" in result:
            record["timing"] = {k:{a:b for a,b in result["profile"][k].items() if a != "raw_ms"}
                                for k in ("network", "end_to_end")}
        data["models"][name] = record
    main = g5["results"]["joint_dev"]
    for key, row in sorted(main["worst"].items()):
        data["scenes"].append(dict(**row, iou=main["scene_sc"][key]["iou"][1]))
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    html = Path(__file__).with_name("acceptance.html").read_text(encoding="utf8")
    write(path/"index.html", html.replace("{{DATA}}", payload.replace("<", "\\u003c")))
