"""Recognize numbered reward results without fixed screen coordinates."""
from __future__ import annotations

import io
import re

import numpy as np
from PIL import Image

from wordscaper.vision.tesseract import resolve_tesseract_cmd
from wordscaper.vision.navigation_ocr import read_navigation_ocr
from wordscaper.vision.navigation_diagnostics import trace_navigation


def _white(frame):
    return np.asarray(frame.convert("RGB")).min(axis=2) >= 205


def _capsule_candidates(frame):
    """Return outlined capsule bounds from paired horizontal rim segments.

    Work at a bounded resolution so this can run on every navigation frame.
    Require both curved sides as well as parallel top/bottom edges. Text and
    completion-heading OCR are still required before the candidate is actionable.
    """
    w,h = frame.size
    if w >= h or w < 160:
        return []
    sw = 360
    sh = round(h * sw/w)
    light = np.asarray(frame.convert("RGB").resize((sw,sh))).min(axis=2) >= 195
    # Close one-pixel horizontal gaps left by scaling/compression.
    solid = light.copy()
    solid[:,1:-1] |= light[:,:-2] & light[:,2:]
    edges = np.diff(np.pad(solid.astype(np.int8),((0,0),(1,1))),axis=1)
    lines = []
    for y in range(round(.12*sh),round(.96*sh)):
        for x0,x1 in zip(np.flatnonzero(edges[y]==1),np.flatnonzero(edges[y]==-1)):
            if .115*sw <= x1-x0 <= .65*sw:
                lines.append((int(y),int(x0),int(x1)))
    candidates = []
    for i,(top,l0,r0) in enumerate(lines):
        for j in range(i+1,len(lines)):
            bottom,l1,r1 = lines[j]
            gap = bottom-top
            if gap > .10*sh:
                break
            if not .025*sh <= gap:
                continue
            if abs(l0+r0-l1-r1) > .035*sw or abs((r0-l0)-(r1-l1)) > .05*sw:
                continue
            left,right = min(l0,l1),max(r0,r1)
            width = right-left+gap
            if not (2.1 <= width/gap <= 6.5 and .20*sw <= width <= .75*sw):
                continue
            # Both sides of the capsule must extend outward from its straight
            # top/bottom rim in the middle rows. This rejects arbitrary text
            # underlines, scenery, and pairs of horizontal rules.
            mid = light[top+round(.30*gap):top+round(.70*gap)]
            a,b = max(0,left-round(.65*gap)),max(0,left-round(.11*gap))
            c,d = min(sw,right+round(.11*gap)),min(sw,right+round(.65*gap))
            if a>=b or c>=d or not mid.size:
                continue
            side1 = float(mid[:,a:b].any(axis=1).mean())
            side2 = float(mid[:,c:d].any(axis=1).mean())
            if (min(side1,side2) < .66
                    or max(mid[:,a:b].mean(),mid[:,c:d].mean()) > .60):
                continue  # narrow white rims, not solid bright scenery
            # Measure the middle rim at the actual outward edges instead of
            # guessing the button's horizontal placement from the screen.
            lx = np.flatnonzero(mid[:,a:b].any(axis=0))+a
            rx = np.flatnonzero(mid[:,c:d].any(axis=0))+c
            if not len(lx) or not len(rx):
                continue
            box = (round(lx.min()*w/sw),round(top*h/sh),
                   round((rx.max()+1)*w/sw),round((bottom+1)*h/sh))
            score = min(side1,side2) - abs((r0-l0)-(r1-l1))/sw
            candidates.append((score,box))
    selected = []
    for _,box in sorted(candidates,reverse=True):
        x0,y0,x1,y1 = box
        if any(abs(x0+x1-a-c) <= .045*w and abs(y0+y1-b-d) <= .034*h
               for a,b,c,d in selected):
            continue
        selected.append(box)
        if len(selected) >= 6:
            break
    return selected


def _ocr(mask, cmd, *, psm):
    """OCR only isolated white text, with a bounded subprocess wait."""
    if not mask.size or not mask.any():
        return ""
    ys,xs = np.nonzero(mask)
    mask = mask[ys.min():ys.max()+1,xs.min():xs.max()+1]
    image = Image.fromarray(np.pad(np.where(mask,0,255).astype(np.uint8),12,constant_values=255))
    if image.height < 55:
        image = image.resize((image.width*2,image.height*2))
    data = io.BytesIO()
    image.save(data,format="PNG")
    result = read_navigation_ocr(cmd, data.getvalue(), psm=psm)
    return "".join(result.decode("utf-8","replace").upper().split()) if result is not None else ""



def _heading_candidates(frame, button_top):
    """Group bright text rows above the button, rather than clipping a title
    to a predetermined height. Return a few likely one/two-line heading crops."""
    w,h = frame.size
    top = round(.075*h)
    bottom = min(button_top,round(.72*h))
    if bottom <= top:
        return []
    x0,x1=round(.06*w),round(.94*w)
    mask = _white(frame.crop((x0,top,x1,bottom)))
    rows = np.flatnonzero(mask.sum(axis=1) >= .035*w)
    if not len(rows):
        return []
    starts = np.r_[0,np.flatnonzero(np.diff(rows)>3)+1]
    ends = np.r_[starts[1:],len(rows)]
    groups=[]
    for i,j in zip(starts,ends):
        a,b=int(rows[i]),int(rows[j-1])+1
        if not .007*h <= b-a <= .10*h:
            continue
        strip=mask[a:b]
        # Trim sparse background highlights, but retain every large letter.
        cols=np.flatnonzero(strip.sum(axis=0) >= max(1,round(.06*(b-a))))
        if not len(cols) or cols[-1]-cols[0] < .13*w:
            continue
        center=(cols[0]+cols[-1])/2+x0
        if abs(center-.5*w) > .23*w:
            continue
        groups.append((a,b,int(cols[0]),int(cols[-1])+1))
    candidates=[]
    for i,(a,b,l,r) in enumerate(groups):
        if r-l >= .28*w:
            candidates.append((0,a,b,l,r))
        if i+1 < len(groups):
            c,d,ll,rr=groups[i+1]
            if (c-b <= .050*h and abs((l+r)-(ll+rr)) <= .30*w
                    and max(r-l,rr-ll) >= .30*w):
                candidates.append((1,a,d,min(l,ll),max(r,rr)))
    # Prefer two neighboring lines, prominent text, and broad centered titles.
    candidates.sort(key=lambda q:(q[0],(q[2]-q[1])*(q[4]-q[3])),reverse=True)
    result=[]
    for _,a,b,l,r in candidates[:5]:
        pad_y=round(.008*h)
        pad_x=round(.025*w)
        result.append(mask[max(0,a-pad_y):min(mask.shape[0],b+pad_y),
                           max(0,l-pad_x):min(mask.shape[1],r+pad_x)])
    return result


@trace_navigation("completion reward")
def collect_completion(frame,tesseract_cmd=None):
    """Return (level, center) only for a unique COLLECT on numbered results.

    Never act on a generic COLLECT, store reward, or a guessed coordinate.
    """
    boxes=_capsule_candidates(frame)
    if not boxes:
        return None
    cmd=resolve_tesseract_cmd(tesseract_cmd,required=False)
    if not cmd:
        return None
    targets=[]
    for x,y,r,b in boxes:
        height=b-y
        pad_x=round(height*.46)
        pad_y=round(height*.18)
        if r-x <= 2*pad_x or height <= 2*pad_y:
            continue
        interior=frame.crop((x+pad_x,y+pad_y,r-pad_x,b-pad_y))
        pixels=np.asarray(interior.convert("RGB")).min(axis=2)
        mask=pixels>=205
        # The white text is outlined against a darker control. Bright forest
        # highlights can form long horizontal runs but aren't a control.
        if (.02 < mask.mean() < .6 and np.mean(pixels < 170) >= .30
                and _ocr(mask,cmd,psm=7) == "COLLECT"):
            targets.append((x,y,r,b))
    if len(targets) != 1:
        return None
    x,y,r,b=targets[0]
    for heading in _heading_candidates(frame,y):
        match=re.fullmatch(r"LEVEL([1-9]\d{0,5})COMPLETE",_ocr(heading,cmd,psm=6))
        if match:
            return int(match.group(1)),((x+r)//2,(y+b)//2)
    return None
