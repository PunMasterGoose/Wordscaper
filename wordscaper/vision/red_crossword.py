"""Independent crossword mode for the timed, crimson-tile event.

Completed tiles are red with white letters, hints are black on pale tiles.
Disconnected completed words are legitimate in this mode.
"""
from collections import Counter
from dataclasses import dataclass
import re
import numpy as np
from wordscaper.models import Cell, Tile, GridLayout, build_slots
from wordscaper.vision.results import _ocr
from wordscaper.vision.tesseract import resolve_tesseract_cmd


def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1)))


def _red(a):
    r,g,b = a.astype(np.int16).transpose(2,0,1)
    # Crimson/magenta, rather than the orange-red scenery.
    return (r>=130)&(g<=85)&(r-g>=100)&(b-g>=24)&(r-b>=65)


def _square_boxes(mask,w,top):
    boxes=[]
    for y0,y1 in _runs(mask.sum(axis=1)>=.035*w):
        bh=y1-y0
        if not .045*w<=bh<=.20*w:
            continue
        strip=mask[y0:y1]
        for x0,x1 in _runs(strip.sum(axis=0)>=.36*bh):
            bw=x1-x0
            if .80<=bw/bh<=1.22 and strip[:,x0:x1].mean()>=.55:
                boxes.append((int(x0),int(y0+top),int(bw),int(bh)))
    if not boxes:
        return []
    size=np.median([min(bw,bh) for _,_,bw,bh in boxes])
    return [b for b in boxes if all(.84*size<=v<=1.18*size for v in b[2:])]


def red_boxes(frame):
    w,h=frame.size
    a=np.asarray(frame.convert("RGB"))
    top,bottom=round(.13*h),round(.60*h)
    mask=_red(a[top:bottom])
    if mask.mean() < .003:
        return []
    return _square_boxes(mask,w,top)


def _timer(frame,cmd=None):
    """An actual minute:second display in a small gold-rimmed timer.

    Never infer timed mode from the warm scenery or a color alone.
    """
    w,h=frame.size
    crop=np.asarray(frame.crop((round(.38*w),round(.052*h),round(.57*w),
                                round(.093*h))).convert("RGB")).astype(np.int16)
    r,g,b=crop.transpose(2,0,1)
    gold=(r>=145)&(g>=100)&(r-g>=8)&(g-b>=28)
    ink=crop.min(axis=2)>=175
    if gold.mean()<.008 or not .015<ink.mean()<.30:
        return False
    cmd=resolve_tesseract_cmd(cmd,required=False)
    if not cmd:
        return False
    text=_ocr(ink,cmd,psm=7)
    return bool(re.fullmatch(r"\d{1,2}:[0-5]\d",text))


def _pale_boxes(frame):
    w,h=frame.size
    a=np.asarray(frame.convert("RGB"))[round(.13*h):round(.60*h)].astype(np.int16)
    mask=(a.mean(axis=2)>=130)&(a.max(axis=2)-a.min(axis=2)<=65)
    return _square_boxes(mask,w,round(.13*h))


def _pitch(values, size):
    groups=[]
    for v in sorted(values):
        if not groups or v-np.mean(groups[-1])>size*.25:
            groups.append([v])
        else:
            groups[-1].append(v)
    centers=np.array([np.mean(g) for g in groups])
    gaps=np.diff(centers)
    good=gaps[(gaps>=.95*size)&(gaps<=1.30*size)]
    if not len(good):
        return None
    pitch=float(np.median(good))
    # Every seed must lie on the same measured lattice.
    if np.max(np.abs((centers-centers[0])/pitch-np.round((centers-centers[0])/pitch))) > .16:
        return None
    return float(centers[0]),pitch


def _pale(a,x,y,size):
    radius=round(size*.36)
    patch=a[y-radius:y+radius+1,x-radius:x+radius+1].astype(np.int16)
    if patch.shape[:2]!=(2*radius+1,2*radius+1):
        return False
    v=patch.mean(axis=2)
    span=patch.max(axis=2)-patch.min(axis=2)
    # Hint ink may occupy part of a tile: the rest is neutral and pale.
    neutral=(v>=130)&(span<=65)
    if neutral.mean()<.66:
        return False
    center=np.median(patch[neutral],axis=0)
    # The square must have contrasting edges on at least two sides.
    inner=round(size*.50); outer=round(size*.57)
    if not (outer<x<a.shape[1]-outer and outer<y<a.shape[0]-outer):
        return False
    outside=[a[y-outer:y-inner,x-inner:x+inner],
             a[y+inner:y+outer,x-inner:x+inner],
             a[y-inner:y+inner,x-outer:x-inner],
             a[y-inner:y+inner,x+inner:x+outer]]
    return sum(np.mean(np.linalg.norm(q.astype(float)-center,axis=2)>45)>.48
               for q in outside)>=2


def red_layout(frame, boxes=None, *, tesseract_cmd=None, timed=False):
    boxes=red_boxes(frame) if boxes is None else boxes
    if len(boxes)<3:
        # At the beginning of an event nothing is crimson yet. Require the
        # actual timer and independent pale square geometry in that case.
        if not timed and not _timer(frame,tesseract_cmd):
            return None
        timed=True
        seeds=boxes+_pale_boxes(frame)
    else:
        seeds=boxes
    if len(seeds)<3:
        return None
    a=np.asarray(frame.convert("RGB"))
    h,w=a.shape[:2]
    size=float(np.median([min(bw,bh) for _,_,bw,bh in seeds]))
    gx=_pitch([x+bw/2 for x,y,bw,bh in seeds],size)
    gy=_pitch([y+bh/2 for x,y,bw,bh in seeds],size)
    if gx is None or gy is None:
        return None
    x0,px=gx; y0,py=gy
    # Extend measured lattice to the bounded board area, not to the wheel.
    cols=range(int(np.ceil((size*.49-x0)/px)),int(np.floor((w-size*.49-x0)/px))+1)
    rows=range(int(np.ceil((.13*h-y0)/py)),int(np.floor((.60*h-y0)/py))+1)
    tiles={}
    for ri in rows:
        y=round(y0+ri*py)
        for ci in cols:
            x=round(x0+ci*px)
            filled=any(abs(x-(bx+bw/2))<px*.18 and abs(y-(by+bh/2))<py*.18
                       for bx,by,bw,bh in boxes)
            if not filled and not _pale(a,x,y,size):
                continue
            cell=Cell(ri-rows.start,ci-cols.start)
            side=round(size)
            tiles[cell]=Tile(cell,x-side//2,y-side//2,side,side,filled=filled)
    slots=build_slots(tiles)
    # Eliminate stray highlights that aren't part of any word.
    used={cell for slot in slots if slot.length>=3 for cell in slot.cells}
    tiles={c:t for c,t in tiles.items() if c in used}
    slots=[s for s in build_slots(tiles) if s.length>=3]
    if len(tiles)<5 or (not timed and sum(t.filled for t in tiles.values())<3) or not slots:
        return None
    return GridLayout(len(rows),len(cols),tiles,slots)


def read_letter(frame,tile,cmd):
    x,y=tile.center;r=round(tile.width*.36)
    patch=np.asarray(frame.crop((x-r,y-r,x+r,y+r)).convert("RGB"))
    ink=(patch.min(axis=2)>=180) if tile.filled else (patch.max(axis=2)<=85)
    if not .04<=ink.mean()<=.65:
        return None
    value=_ocr(ink,cmd,psm=10)
    if len(value)==1 and value.isascii() and value.isalpha():
        return value
    # The game uses a narrow straight I.
    yy,xx=np.nonzero(ink)
    if xx.max()-xx.min() < .24*(yy.max()-yy.min()):
        return "I"
    return None


@dataclass(frozen=True)
class RedCandidate:
    word: str
    blanks: tuple
    pattern: str


def red_candidates(frame,layout,wheel,lexicon,entries,cmd=None):
    cmd=resolve_tesseract_cmd(cmd,required=False)
    if not cmd:
        return []
    letters="".join(sorted(g.letter for g in wheel))
    inventory=Counter(letters)
    observed={}
    known={w.upper() for e in entries for w in e.get("answers",[])
           if not (Counter(w.upper())-inventory)}
    output=[]
    for slot in layout.slots:
        tiles=[layout.tiles[c] for c in slot.cells]
        if all(t.filled for t in tiles) or slot.length>len(letters):
            continue
        for t in tiles:
            if t.cell not in observed:
                observed[t.cell]=read_letter(frame,t,cmd)
        # Never guess a filled crossing if its ink could not be read.
        if any(t.filled and observed[t.cell] is None for t in tiles):
            continue
        pattern="".join(observed[t.cell] or "_" for t in tiles)
        words=set(lexicon.candidates(letters,slot.length)) | {w for w in known if len(w)==slot.length}
        matches=[w for w in words if all(a=="_" or a==b for a,b in zip(pattern,w))]
        if not matches:
            continue
        # Prefer uniquely determined words, then catalog words among
        # ambiguous but visually constrained candidates.
        if len(matches)>1 and pattern.count("_")==len(pattern) and slot.length!=len(letters):
            # Prefer the full-wheel word to seed a blank timed crossword.
            continue
        blanks=tuple(t for t in tiles if not t.filled)
        for word in sorted(matches,key=lambda w:(w not in known,w)):
            output.append((len(matches),-sum(c!="_" for c in pattern),
                           RedCandidate(word,blanks,pattern)))
    return [c for _,__,c in sorted(output,key=lambda x:(x[0],x[1],x[2].word))]


def red_filled(frame,tile):
    x,y=tile.center;r=round(tile.width*.36)
    patch=np.asarray(frame.crop((x-r,y-r,x+r,y+r)).convert("RGB"))
    return _red(patch).mean()>=.48
