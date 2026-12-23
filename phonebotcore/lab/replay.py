"""Evaluate labeled screenshot cases. This module never opens a device."""
import json
from pathlib import Path

from PIL import Image
import numpy as np


def inspect_frame(frame, detector, cmd=None):
    if detector == "popup":
        from wordscaper.vision.popups import detect_popup
        hit = detect_popup(frame,cmd)
        return {"label":hit.label,"point":list(hit.center)} if hit else {"label":None}
    if detector == "home":
        from wordscaper.vision.level_button import detect_level_button
        hit = detect_level_button(np.asarray(frame)[:,:,::-1].copy(),tesseract_cmd=cmd)
        return {"label":f"LEVEL {hit.level}","point":list(hit.center)} if hit else {"label":None}
    if detector == "drop":
        from wordscaper.vision.special import word_drop_entry
        point = word_drop_entry(frame,cmd)
        return {"label":"WORD DROP","point":list(point)} if point else {"label":None}
    if detector == "grid":
        from wordscaper.vision.red_crossword import red_layout,red_numbered_level
        layout = red_layout(frame,tesseract_cmd=cmd)
        if layout is None:
            return {"label":None}
        return {"label":"GRID","tiles":len(layout.tiles),"slots":len(layout.slots),
                "filled":sum(bool(t.filled) for t in layout.tiles.values()),
                "slot_lengths":sorted(s.length for s in layout.slots),
                "level":red_numbered_level(frame,cmd)}
    if detector == "wheel":
        from wordscaper.vision.wheel import detect_wheel_letters, valid_wheel_ring
        image=np.asarray(frame)[:,:,::-1].copy()
        glyphs=detect_wheel_letters(image,tesseract_cmd=cmd,require_ring=True)
        if not valid_wheel_ring([g.center for g in glyphs],image.shape):
            return {"label":None}
        return {"label":"WHEEL","letters":"".join(sorted(g.letter for g in glyphs)),
                "count":len(glyphs)}
    if detector == "startup":
        from wordscaper.vision.startup import game_screen_ready
        return {"label":game_screen_ready(frame,cmd)}
    raise ValueError(f"Unknown detector {detector}")


def evaluate(root, case, cmd=None):
    detector = case["detector"]
    expected = case["expected"]
    if not isinstance(expected,dict) or "label" not in expected:
        raise ValueError("Specify expected.label, including null for a negative case")
    paths = case["frames"]
    if not isinstance(paths,list) or not paths:
        raise ValueError("Provide a nonempty frames list")
    actual = []
    passed = True
    for path in paths:
        with Image.open(root/path) as image:
            frame = image.convert("RGB")
        observed = inspect_frame(frame,detector,cmd)
        actual.append(observed)
        passed &= all(key in observed and observed[key]==value for key,value in expected.items())
        if "region" in case:
            x0,y0,x1,y1 = case["region"]
            if not (0<=x0<x1<=1 and 0<=y0<y1<=1):
                raise ValueError("Use normalized [left,top,right,bottom] coordinates")
            x,y = observed.get("point",(-1,-1))
            passed &= x0<=x/frame.width<=x1 and y0<=y/frame.height<=y1
    return {"name":case.get("name",paths[0]),"passed":bool(passed),
            "expected":expected,"observations":actual}


def replay(manifest, output, cmd=None):
    cases = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(cases,list) or not cases:
        raise ValueError("Manifest must contain a nonempty list of cases")
    results = []
    for number,case in enumerate(cases,1):
        try:
            row = evaluate(manifest.parent,case,cmd)
        except Exception as exc:
            row = {"name":f"case {number}","passed":False,"error":str(exc)}
        print("PASS" if row["passed"] else "FAIL",row["name"],row.get("error",""))
        results.append(row)
    report = {"total":len(results),"passed":sum(r["passed"] for r in results),"cases":results}
    output.mkdir(parents=True,exist_ok=False)
    (output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(output/"report.json")
    return 0 if report["passed"]==report["total"] else 1
