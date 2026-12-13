"""Render synthetic popup test fixtures with pixel boxes and YOLO labels."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def examples():
    controls = json.loads((Path(__file__).resolve().parents[1] / "data/popup_controls.json").read_text())
    for label in controls["dismiss"]:
        yield "SPECIAL OFFER", label, "dismiss"
    for title, labels in controls["contextual"].items():
        for label in labels:
            yield title, label, "context"
    for title in controls["close_icon_contexts"]:
        yield title, "X", "close"
    for label in controls["never_target"]:
        yield "SPECIAL OFFER", label, "ignore"
    for title in controls["block_screen"]:
        yield title, "NO THANKS", "ignore"
    for label in ["X", "+", ">", "×2", "SKIP", "CONTINUE"]:
        yield "LEVEL 18", label, "ignore"


def render(title, label, kind, variant):
    # Use only generic geometry and lettering. No game screenshots are bundled.
    image = Image.new("RGB", (720, 1560), (24, 58, 64))
    draw = ImageDraw.Draw(image)
    dark = variant % 2 == 0
    bg, fg = ("#253555", "white") if dark else ("#f0f4fc", "#202836")
    top = 345 + 41*variant
    draw.rounded_rectangle((56, top, 664, 1150), 36, fill=bg)
    font = ImageFont.load_default(size=min(36, 890//len(title)))
    draw.text((360, top+145), title, font=font, anchor="mm", fill=fg)
    if label == "X":
        x, y = (620 if variant < 2 else 100), top+34
        radius = (14, 18, 22, 12)[variant]
        for sign in (-1, 1):
            draw.line((x-radius, y-sign*radius, x+radius, y+sign*radius), fill=fg, width=7)
        box = (x-radius-4, y-radius-4, x+radius+4, y+radius+4)
    else:
        y = 890+variant*43
        box = (95, y-54, 625, y+54)
        draw.rounded_rectangle(box, 48, fill="#176744")
        font = ImageFont.load_default(size=min(38, 760//len(label)))
        draw.text((360, y), label, font=font, anchor="mm", fill="white")
    w = [720, 540, 900, 360][variant]
    return image.resize((w, round(1560*w/720))), [round(i*w/720) for i in box]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    root = parser.parse_args().folder
    root.mkdir(parents=True, exist_ok=True)
    labels = ["dismiss", "context", "close"]
    records = []
    for i, (title, label, kind) in enumerate(examples()):
        for variant in range(4):
            image, box = render(title, label, kind, variant)
            name = f"popup_{i:03}_{variant}"
            image.save(root / (name+".png"))
            x, y, r, b = box
            w, h = image.size
            annotation = "" if kind == "ignore" else (
                f"{labels.index(kind)} {(x+r)/(2*w)} {(y+b)/(2*h)} {(r-x)/w} {(b-y)/h}\n")
            (root / (name+".txt")).write_text(annotation, encoding="utf-8")
            records.append(dict(file=name+".png", title=title, label=label, kind=kind,
                                box_xyxy=box, synthetic=True))
    (root / "annotations.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (root / "classes.txt").write_text("\n".join(labels)+"\n", encoding="utf-8")
    print(f"Created {len(records)} synthetic examples in {root}")


if __name__ == "__main__":
    main()
