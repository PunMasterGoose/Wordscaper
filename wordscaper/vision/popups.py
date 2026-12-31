"""English popup recognition. No fixed-coordinate fallback or network requests."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import math
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from wordscaper.vision.tesseract import resolve_tesseract_cmd
from wordscaper.vision.results import _capsule_candidates, _ocr
from wordscaper.vision.navigation_ocr import read_navigation_ocr
from wordscaper.vision.navigation_diagnostics import capture_navigation, trace_navigation, note_ocr

_popup_reader = ThreadPoolExecutor(max_workers=1,thread_name_prefix="Popup text")


@lru_cache(maxsize=1)
def rules():
    path = Path(__file__).resolve().parents[2] / "data" / "popup_controls.json"
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Target:
    label: str
    center: tuple[int, int]


def _lines(frame, cmd, count=None):
    data = io.BytesIO()
    frame.convert("RGB").save(data, format="PPM")
    result = read_navigation_ocr(cmd, data.getvalue(), psm=11, tsv=True, timeout=4, count=count)
    if result is None:
        return None
    raw = result.decode("utf-8", "replace")
    groups = {}
    for row in csv.DictReader(io.StringIO(raw), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] != "5" or not row.get("text"):
            continue
        key = (row["block_num"], row["par_num"], row["line_num"])
        groups.setdefault(key, []).append(row)
    lines = []
    for group in groups.values():
        label = " ".join(w["text"] for w in group).upper().replace("’", "").replace("'", "")
        label = " ".join(re.findall("[A-Z0-9]+", label))
        x = min(int(w["left"]) for w in group)
        y = min(int(w["top"]) for w in group)
        right = max(int(w["left"])+int(w["width"]) for w in group)
        bottom = max(int(w["top"])+int(w["height"]) for w in group)
        confidence = min(float(w["conf"]) for w in group)
        lines.append((label, (x+right)//2, (y+bottom)//2, confidence))
    return lines


def _crosses(frame):
    """Find isolated light or dark diagonal crosses in upper panel corners."""
    w, h = frame.size
    gray = np.asarray(frame.convert("L").resize((360, round(360*h/w))), dtype=np.int16)
    height = len(gray)
    if height < 300:
        return []
    ys, xs = np.mgrid[int(.10*height):int(.54*height), 16:344]
    keep = (xs < 90) | (xs > 270)
    y, x = ys[keep], xs[keep]
    hits = []
    for radius in (5, 7, 9, 11, 14):
        arms = [gray[y+i*d, x+j*d] for d in (radius, radius//2)
                for i in (-1, 1) for j in (-1, 1)]
        gaps = [gray[y+i*d, x+j*d] for d in (radius, max(4, radius*3//4))
                for i, j in ((0, 1), (0, -1), (1, 0), (-1, 0))]
        arms.append(gray[y, x])
        score = np.maximum(np.min(arms, axis=0)-np.max(gaps, axis=0),
                           np.min(gaps, axis=0)-np.max(arms, axis=0))
        for index in np.flatnonzero(score >= 95):
            pt = (round(int(x[index])*w/360), round(int(y[index])*w/360))
            if all(abs(pt[0]-a)+abs(pt[1]-b) > .05*w for a, b in hits):
                hits.append(pt)
                if len(hits) > 1:
                    return hits
    return hits


def _isolated_x(light, x, y, radius):
    """A genuine close mark has only four symmetric, straight diagonal arms.

    The sparse radial probes alone also match the game's bullseye/arrow
    and shuffle icons. Inspect the entire inner disk before accepting it.
    """
    dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1]
    disk = dx*dx + dy*dy <= (.80*radius)**2
    ink = light[y-radius:y+radius+1, x-radius:x+radius+1] & disk
    diagonal = ((np.abs(np.abs(dx)-np.abs(dy)) <= max(2,.21*radius))
                & (np.maximum(np.abs(dx),np.abs(dy)) <= .60*radius))
    count = np.count_nonzero(ink)
    if not .12 <= count/np.count_nonzero(disk) <= .52:
        return False
    if np.count_nonzero(ink & ~diagonal) > .085*count:
        return False
    arms = [np.count_nonzero(ink & (dx*i > .12*radius) & (dy*j > .12*radius))
            for i in (-1,1) for j in (-1,1)]
    return min(arms) >= .55*max(arms) > 0


@trace_navigation("circled close")
def detect_circled_close(frame):
    """Find the white X in a thin white circle anywhere on a portrait frame.

    Match shape rather than the surrounding art or popup heading. The inner
    cross and ring must both be present, with dark gaps between them.
    Ambiguous (multiple distinct) matches are intentionally not actionable.
    """
    w, h = frame.size
    if w >= h or w < 160:
        return None
    width = 480
    height = round(width * h / w)
    import cv2
    rgb = np.asarray(frame.convert("RGB").resize((width, height)))
    # Preserve the exact white-pixel and 3x3 neighborhood tests without
    # repeatedly reducing all three color channels in Python's hot path.
    r,g,b = cv2.split(rgb)
    low = cv2.min(cv2.min(r,g),b)
    high = cv2.max(cv2.max(r,g),b)
    light = (low >= 165) & (high-low <= 65)
    near = cv2.dilate(light.astype(np.uint8),None) > 0
    # Pack horizontal pixels eight at a time. Precompute each possible
    # bit offset once, then every translated mask is just a byte slice.
    def offsets(mask):
        return [np.packbits(mask[:,i:],axis=1) for i in range(8)]

    white, nearby = offsets(light), offsets(near)
    best = []
    for radius in range(10,47):
        pad = radius+1
        if 2*pad >= min(height,width):
            break
        span = width-2*pad
        columns = (span+7)//8
        def shifted(bank,dx,dy):
            start,offset = divmod(pad+dx,8)
            return bank[offset][pad+dy:height-pad+dy,start:start+columns]

        keep = shifted(white,0,0).copy()
        for fraction in (.46,.70):
            d = max(3,round(radius*fraction))
            keep &= ~(shifted(white,d,0) | shifted(white,-d,0)
                      | shifted(white,0,d) | shifted(white,0,-d))
        for fraction in (.29,.44):
            d = max(2,round(radius*fraction))
            for dx,dy in ((-d,-d),(d,-d),(-d,d),(d,d)):
                keep &= shifted(nearby,dx,dy)
        cells = cv2.findNonZero(keep)
        if cells is None:
            continue
        byte,row = cells.reshape(-1,2).T
        active = np.unpackbits(keep[row,byte,None],axis=1)
        index,bit = np.nonzero(active)
        col = byte[index]*8+bit
        valid = col<span
        y,x = row[index[valid]]+pad,col[valid]+pad

        # Any accepted 24-point rim has at most ONE missing near sample.
        # Test eight of those same points first; failing two is a provably
        # safe rejection. Busy photo backgrounds often leave thousands of
        # false X candidates, and most need not reach the full rim scan.
        quick = np.zeros(len(x),dtype=np.int16)
        for i in range(0,24,3):
            angle=i*math.tau/24
            dx,dy=round(radius*math.cos(angle)),round(radius*math.sin(angle))
            quick+=near[y+dy,x+dx]
        keep=quick>=7
        x,y=x[keep],y[keep]
        if not len(x):
            continue
        # A bare X, crossed-out text, and circular coin/hint icons fail
        # either the rim requirement or the empty cardinal sectors above.
        rim = np.zeros(len(x), dtype=np.int16)
        exact = np.zeros(len(x), dtype=np.int16)
        for i in range(24):
            angle = i * math.tau / 24
            dx, dy = round(radius * math.cos(angle)), round(radius * math.sin(angle))
            rim += near[y+dy, x+dx]
            exact += light[y+dy, x+dx]
        for index in np.flatnonzero((rim >= 23) & (exact >= (10 if radius < 16 else 14))):
            if _isolated_x(light, int(x[index]), int(y[index]), radius):
                best.append((int(rim[index] + exact[index]), int(x[index]), int(y[index]), radius))
    if not best:
        return None
    best.sort(reverse=True)
    _, x, y, radius = best[0]
    if any(math.hypot(a-x, b-y) > max(radius, r) * .75
           for _, a, b, r in best[1:]):
        return None
    return Target("CIRCLED X", (round(x*w/width), round(y*h/height)))


def prize_dash_panel(frame):
    """Cheap geometry gate for a bright centered blue card over dimmed home."""
    w,h=frame.size
    if w>=h or w<160:
        return None
    sw=180; sh=round(sw*h/w)
    rgb=np.asarray(frame.convert("RGB").resize((sw,sh))).astype(np.int16)
    r,g,b=rgb.transpose(2,0,1)
    if np.median(rgb[round(.65*sh):round(.95*sh)].max(axis=2))>65:
        return None
    blue=(b>=95)&(b-r>=40)&(b-g>=15)
    band=blue[round(.25*sh):round(.51*sh)]
    cols=np.flatnonzero(band.mean(axis=0)>=.58)
    if not len(cols):
        return None
    left,right=int(cols[0]),int(cols[-1])+1
    if not (.45*sw<=right-left<=.76*sw and abs((left+right)/2-sw/2)<.05*sw
            and len(cols)>=.63*(right-left)):
        return None
    sides=rgb[round(.25*sh):round(.51*sh)].max(axis=2)
    if max(np.median(sides[:,:round(.13*sw)]),np.median(sides[:,round(.87*sw):]))>75:
        return None
    rows=np.flatnonzero((blue[:,left:right].mean(axis=1)>=.35)
                        & (np.arange(sh)>round(.45*sh)) & (np.arange(sh)<round(.70*sh)))
    if not len(rows) or not .49*sh<=rows[-1]<=.65*sh:
        return None
    return round(left*w/sw),round(right*w/sw),round((rows[-1]+1)*h/sh)


@trace_navigation("Prize Dash")
def detect_prize_dash(frame,tesseract_cmd=None,*,panel=None):
    """Collect a verified Prize Dash reward or dismiss its PLAY follow-up.

    Do not tap the generic warning, ad/bonus button, PLAY button, or dimmed
    level button. The outside target is a measured dark area below the card.
    """
    panel=panel or prize_dash_panel(frame)
    if panel is None:
        return None
    cmd=resolve_tesseract_cmd(tesseract_cmd,required=False)
    if not cmd:
        return None
    w,h=frame.size
    left,right,bottom=panel
    heading=np.asarray(frame.crop((round(.20*w),round(.125*h),
                                 round(.80*w),round(.18*h))).convert("RGB"))
    if _ocr(heading.min(axis=2)>=190,cmd,psm=7)!="PRIZEDASH":
        return None
    options=[]
    for x,y,r,b in _capsule_candidates(frame):
        height=b-y
        if not (left-.04*w<=x<r<=right+.04*w and .44*h<=y<b<=bottom+.025*h
                and abs((x+r)/2-w/2)<.07*w):
            continue
        px,py=round(height*.46),round(height*.18)
        if r-x<=2*px or b-y<=2*py:
            continue
        ink=np.asarray(frame.crop((x+px,y+py,r-px,b-py)).convert("RGB")).min(axis=2)>=205
        label=_ocr(ink,cmd,psm=7)
        if label in {"COLLECT","PLAY"}:
            options.append((label,((x+r)//2,(y+b)//2)))
    if len(options)!=1:
        return None
    label,center=options[0]
    if label=="COLLECT":
        text=np.asarray(frame.crop((round(.23*w),round(.37*h),round(.77*w),
                                   round(.42*h))).convert("RGB"))
        if _ocr(text.min(axis=2)>=190,cmd,psm=7).rstrip("!")=="COMPLETE":
            return Target("PRIZE DASH COLLECT",center)
        return None
    # PLAY indicates a new reward tier, not a claim/purchase prompt.
    # Verify an empty, dark patch below the panel and away from navigation.
    for y in (bottom+round(.035*h),bottom+round(.055*h)):
        if y>=.67*h:
            continue
        for x in (round(.12*w),round(.88*w)):
            radius=round(.025*w)
            dark=np.asarray(frame.crop((x-radius,y-radius,x+radius,y+radius)).convert("RGB"))
            if np.percentile(dark.max(axis=2),95)<48 and dark.std()<18:
                return Target("PRIZE DASH OUTSIDE",(x,y))
    return None


def star_rush_buttons(frame):
    """Find the paired red/green capsules on a dimmed portrait screen.

    Colors and layout only schedule OCR; neither color nor left position
    alone authorizes losing a bonus or tapping a spending control.
    """
    w,h=frame.size
    if w>=h or w<160:
        return None
    sw=240; sh=round(sw*h/w)
    rgb=np.asarray(frame.convert("RGB").resize((sw,sh)),dtype=np.int16)
    if np.median(rgb[round(.76*sh):round(.96*sh)].max(axis=2))>75:
        return None
    r,g,b=rgb.transpose(2,0,1)
    red=(r>=145)&(r-g>=65)&(r-b>=40)
    green=(g>=135)&(g-r>=65)&(g-b>=30)
    red[:,round(.50*sw):]=False
    green[:,:round(.50*sw)]=False
    rows=np.flatnonzero((red.sum(axis=1)>=.18*sw)&(green.sum(axis=1)>=.18*sw)
                        &(np.arange(sh)>=.42*sh)&(np.arange(sh)<=.78*sh))
    if not len(rows):
        return None
    starts=np.r_[0,np.flatnonzero(np.diff(rows)>max(2,round(.009*sh)))+1]
    ends=np.r_[starts[1:],len(rows)]
    pairs=[]
    for i,j in zip(starts,ends):
        top,bottom=int(rows[i]),int(rows[j-1])+1
        bh=bottom-top
        if not .025*sh<=bh<=.066*sh:
            continue
        boxes=[]
        for mask in (red,green):
            strip=mask[top:bottom]
            cols=np.flatnonzero(strip.sum(axis=0)>=.30*bh)
            if not len(cols):
                break
            l,r=int(cols[0]),int(cols[-1])+1
            if not .28*sw<=r-l<=.43*sw or strip[:,l:r].mean()<.48:
                break
            boxes.append((l,top,r,bottom))
        if len(boxes)!=2:
            continue
        a,c=boxes
        if not (.008*sw<=c[0]-a[2]<=.065*sw
                and abs(a[0]+c[2]-sw)<=.07*sw
                and abs((a[2]-a[0])-(c[2]-c[0]))<=.055*sw):
            continue
        pairs.append(tuple((round(x*w/sw),round(y*h/sh),round(rr*w/sw),round(bb*h/sh))
                           for x,y,rr,bb in boxes))
    return pairs[0] if len(pairs)==1 else None


@trace_navigation("Star Rush timeout")
def detect_star_rush_timeout(frame,tesseract_cmd=None,*,buttons=None):
    """Select only the explicitly labeled, non-spending Star Rush option."""
    buttons=buttons or star_rush_buttons(frame)
    if buttons is None:
        return None
    cmd=resolve_tesseract_cmd(tesseract_cmd,required=False)
    if not cmd:
        return None
    w,h=frame.size
    left,right=buttons
    cy=(left[1]+left[3])/2
    # Measure the gold title above the button pair. Isolate yellow glyphs
    # from the red banner, excluding the decorative rim and corner X.
    top=max(0,round(cy-.395*h))
    bottom=round(cy-.326*h)
    if bottom<=top:
        return None
    heading=np.asarray(frame.crop((round(.18*w),top,round(.82*w),bottom))
                       .convert("RGB"),dtype=np.int16)
    r,g,b=heading.transpose(2,0,1)
    yellow=(r>=185)&(g>=133)&(r-b>=35)&(g-b>=25)
    def read(mask):
        # Ignore only incidental boundary punctuation from the animated rim.
        return re.sub(r"^[^A-Z0-9]+|[^A-Z0-9]+$","",_ocr(mask,cmd,psm=7))
    title=read(yellow)
    if title not in {"TIMERANOUT","AREYOUSURE"}:
        return None

    def label(box,a,b):
        x,y,rr,bb=box
        bw,bh=rr-x,bb-y
        crop=np.asarray(frame.crop((round(x+a*bw),round(y+.13*bh),
                                    round(x+b*bw),round(bb-.13*bh))).convert("RGB"))
        return read(crop.min(axis=2)>=205)
    # Check the exact decline label, and the other button's save label
    # without its trailing coin icon/price. Never target the green button.
    if label(left,.045,.955)!="LOSEBONUS":
        return None
    if label(right,.025,.72)!="SAVEBONUS":
        return None
    # The second decline has the same button and position, but a different
    # dialog title. Require the Star Rush streak/bonus stars explanation, so
    # arbitrary "Are you sure?" dialogs cannot use this route. Give it a
    # distinct target label to avoid the persistent-button retry latch.
    target="STAR RUSH LOSE BONUS"
    if title=="AREYOUSURE":
        body=np.asarray(frame.crop((round(.11*w),max(0,round(cy-.124*h)),
                                    round(.89*w),round(cy-.040*h))).convert("RGB"))
        text=re.sub(r"[^A-Z0-9]","",_ocr(body.min(axis=2)>=205,cmd,psm=6))
        if "STREAK" not in text or "BONUSSTARS" not in text:
            return None
        target="STAR RUSH CONFIRM LOSE BONUS"
    x,y,rr,bb=left
    return Target(target,((x+rr)//2,(y+bb)//2))


@trace_navigation("popup recognition")
def detect_popup(frame, tesseract_cmd=None):
    star = detect_star_rush_timeout(frame,tesseract_cmd)
    if star is not None:
        return star
    prize=detect_prize_dash(frame,tesseract_cmd)
    if prize is not None:
        return prize
    cmd = resolve_tesseract_cmd(tesseract_cmd, required=False)
    if not cmd or frame.width >= frame.height:
        return None
    # The full screen and the contrast-enhanced crop are independent.
    # Never share the navigation monitor's mutable stack across threads.
    counts = []
    full = _popup_reader.submit(_lines,frame,cmd,lambda **event: counts.append(event))
    # White letters on colored capsules often merge with their outline.
    gray = frame.convert("L")
    values = np.asarray(gray, dtype=np.int16)
    local = np.asarray(gray.filter(ImageFilter.BoxBlur(max(6, frame.width//55))))
    binary = Image.fromarray(np.where((values > 195) & (values-local > 30), 0, 255).astype("uint8"))
    # Crop away rounded panel borders that Tesseract groups with button text.
    left, top = round(frame.width*.16), round(frame.height*.33)
    body = binary.crop((left, top, frame.width-left, round(frame.height*.92)))
    body_lines = _lines(body,cmd)
    lines = full.result()
    for event in counts:
        note_ocr(**event)
    # A missing pass could contain a payment or other blocked-screen label.
    if lines is None or body_lines is None:
        return None
    for name, cx, cy, score in body_lines:
        item = (name, cx+left, cy+top, score)
        if not any(item[0] == old[0] and abs(item[2]-old[2]) < .02*frame.height
                   and old[3] >= item[3] for old in lines):
            lines = [old for old in lines if old[0] != item[0] or abs(item[2]-old[2]) >= .02*frame.height]
            lines.append(item)
    policy = rules()
    text = " " + " ".join(label for label, *_ in lines) + " "
    text = re.sub(r"LEVEL [0-9]+ COMPLETE", "LEVEL COMPLETE", text)
    if any(" "+phrase+" " in text for phrase in policy["block_screen"]):
        return None
    # A unique, complete circled X does not need an OCR heading or a
    # particular location. The blocked-screen policy above still applies.
    circled = detect_circled_close(frame)
    if circled is not None:
        return circled
    if " LEVEL COMPLETE " in text and " TAP TO SKIP " in text:
        return None  # handled by the existing numbered results navigation
    allowed = set(policy["dismiss"]) - set(policy["never_target"])
    contexts = [key for key in policy["contextual"] if " "+key+" " in text]
    for key in contexts:
        allowed.update(policy["contextual"][key])
    choices = [Target(label, (x, y)) for label, x, y, conf in lines
               if label in allowed and conf >= 78 and .22*frame.width < x < .78*frame.width
               and .35*frame.height < y < .91*frame.height]
    if choices:
        return choices[0] if len(choices) == 1 else None
    headings = [(x, y) for label, x, y, conf in lines if conf >= 65
                and label in policy["close_icon_contexts"] and .14*frame.height < y < .74*frame.height]
    if headings:
        hits = _crosses(frame)
        if len(hits) == 1 and any(-.04*frame.height < y-hits[0][1] < .32*frame.height
                                  for x, y in headings):
            return Target("X", hits[0])
    return None


class PopupRetryState:
    """Suppress a persistent nonresponsive target on the same visual screen.

    A new screen or manual resume clears this latch. Never repeatedly tap a
    false-positive X just because the outer recovery loop restarted.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.blocked = []
        self.last_frame = None

    @staticmethod
    def _signature(frame,target):
        x,y = target.center
        r = max(10,round(frame.width*.064))
        return np.asarray(frame.crop((x-r,y-r,x+r,y+r)).convert("L")
                          .resize((48,48)),dtype=np.int16)

    @staticmethod
    def _screen(frame):
        return np.asarray(frame.convert("L").resize((72,156)),dtype=np.int16)

    def unchanged(self,frame):
        # A considerably changed screen may contain a new target even if
        # an old icon is still visible. Only skip OCR on nearly identical frames.
        return (self.last_frame is not None
                and np.mean(np.abs(self.last_frame-self._screen(frame))) <= .8)

    def remember(self,frame,target):
        self.last_frame = self._screen(frame)
        patch = self._signature(frame,target)
        self.blocked = [(old, sig) for old, sig in self.blocked
                        if not self._near(old,target,frame.width)]
        self.blocked.append((target,patch))
        self.blocked = self.blocked[-12:]

    @staticmethod
    def _near(a,b,width):
        return (a.label == b.label and
                max(abs(x-y) for x,y in zip(a.center,b.center)) <= .035*width)

    def ignore(self,frame,target=None):
        # A slightly moving background, hint count, or animation must not
        # re-arm a persistent icon. A materially changed local patch does.
        for old,patch in self.blocked:
            if target is not None and not self._near(old,target,frame.width):
                continue
            latest = self._signature(frame,old)
            if np.mean(np.abs(patch-latest)) <= 13:
                return True
            # Normalize illumination; a dimming animation is not a new X.
            a,b=patch-patch.mean(),latest-latest.mean()
            if a.std()>15 and b.std()>15 and np.mean(a*b) >= .91*a.std()*b.std():
                return True
        return False


def clear_popups(native, frame, *, guard, tesseract_cmd=None, limit=3, retry_state=None):
    """Recheck on fresh frames. Never tap a persistent target twice."""
    seen = []
    for _ in range(limit+1):
        guard()
        # Match the actual candidate, never let an ignored icon elsewhere
        # prevent dismissal of a new, unrelated popup.
        if retry_state is not None and retry_state.unchanged(frame):
            return frame
        target = detect_popup(frame, tesseract_cmd)
        if target is None:
            return frame
        if retry_state is not None and retry_state.ignore(frame,target):
            return frame
        if (len(seen) >= limit or any(
                old.label == target.label
                and max(abs(a-b) for a,b in zip(old.center, target.center)) <= .035*frame.width
                for old in seen)):
            if retry_state is not None:
                retry_state.remember(frame,target)
                print("Popup control unchanged after tap; suppressing this target until the screen changes.",flush=True)
                return frame
            raise ValueError("Popup still visible. Paused without repeating the tap.")
        fresh = native.capture_fresh(frame, timeout=.8)
        guard()
        if fresh is None:
            raise ValueError("No fresh video to confirm the popup.")
        capture_navigation(fresh, "confirming popup")
        second = detect_popup(fresh, tesseract_cmd)
        if second is None:
            return fresh
        if (fresh.size != frame.size or second.label != target.label
                or max(abs(a-b) for a,b in zip(second.center, target.center)) > .015*frame.width):
            if retry_state is not None:
                # An entrance animation can move the control. Re-enter the
                # normal state machine with the newer frame, without tapping.
                return fresh
            raise ValueError("Popup changed before tap. Paused.")
        guard()
        if retry_state is not None:
            retry_state.remember(fresh,second)
        native.tap(fresh, second.center)
        print(f"Tapped popup control {second.label} at {second.center}.", flush=True)
        seen.append(second)
        time.sleep(.55)
        guard()
        frame = native.capture_fresh(fresh, timeout=1)
        if frame is None:
            raise ValueError("No fresh video after popup tap.")
        capture_navigation(frame, "after popup tap")
    return frame

