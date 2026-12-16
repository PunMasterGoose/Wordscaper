"""Independent crossword mode for the timed, crimson-tile event.

Completed tiles are red with white letters, hints are black on pale tiles.
Disconnected completed words are legitimate in this mode.
"""
from collections import Counter
from dataclasses import dataclass
import re
import numpy as np
from PIL import Image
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
    if neutral.mean()>=.66:
        center=np.median(patch[neutral],axis=0)
    else:
        # A coin, chrysalis or butterfly may occupy almost the whole face.
        # The square corners remain visible even when the central pixels
        # are mostly saturated reward art. Require at least three matching
        # pale corners plus the same independently measured edge contrast.
        offset=round(size*.35)
        cr=max(2,round(size*.095))
        corners=[]
        for dx in (-1,1):
            for dy in (-1,1):
                cx=x+dx*offset;cy=y+dy*offset
                q=a[cy-cr:cy+cr+1,cx-cr:cx+cr+1].astype(np.int16)
                if q.shape[:2]!=(2*cr+1,2*cr+1):
                    continue
                valid=(q.mean(axis=2)>=130)&(q.max(axis=2)-q.min(axis=2)<=65)
                if valid.mean()>=.70:
                    corners.append(np.median(q[valid],axis=0))
        if len(corners)<3:
            return False
        center=np.median(corners,axis=0)
        if sum(np.linalg.norm(c-center)<=42 for c in corners)<3:
            return False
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


def _glyph_image(ink):
    yy,xx=np.nonzero(ink)
    if not len(yy):
        return None
    mask=ink[yy.min():yy.max()+1,xx.min():xx.max()+1]
    h,w=mask.shape
    scale=30/max(h,w)
    size=(max(1,round(w*scale)),max(1,round(h*scale)))
    glyph=np.asarray(Image.fromarray(mask.astype(np.uint8)*255)
                     .resize(size,Image.Resampling.NEAREST))>0
    out=np.zeros((34,34),dtype=bool)
    y,x=(34-size[1])//2,(34-size[0])//2
    out[y:y+size[1],x:x+size[0]]=glyph
    return out


def _wheel_templates(frame,wheel):
    templates=[]
    for g in wheel:
        if not all(hasattr(g,k) for k in ("x","y","width","height")):
            continue
        pad=max(3,round(min(g.width,g.height)*.12))
        crop=np.asarray(frame.crop((g.x-pad,g.y-pad,g.x+g.width+pad,
                                    g.y+g.height+pad)).convert("RGB"))
        gray=crop.mean(axis=2)
        border=np.concatenate((gray[0],gray[-1],gray[:,0],gray[:,-1]))
        ink=crop.max(axis=2)<=95 if np.median(border)>130 else crop.min(axis=2)>=175
        if .06<ink.mean()<.80:
            glyph=_glyph_image(ink)
            if glyph is not None:
                templates.append((g.letter.upper(),glyph))
    return templates


def _decorated(patch,tile):
    # Crimson faces are inherently saturated; only check pale/blank faces.
    # The black hinted glyph is neutral, while reward art is chromatic.
    return not tile.filled and np.mean(patch.max(axis=2).astype(np.int16)
                                      -patch.min(axis=2)>90)>.09


def _template_letter(frame,tile,templates):
    x,y=tile.center;r=round(tile.width*.36)
    patch=np.asarray(frame.crop((x-r,y-r,x+r,y+r)).convert("RGB"))
    if _decorated(patch,tile):
        return None
    ink=patch.min(axis=2)>=180 if tile.filled else patch.max(axis=2)<=85
    if not .04<=ink.mean()<=.65:
        return None
    glyph=_glyph_image(ink)
    if glyph is None:
        return None
    scores={}
    for letter,template in templates:
        union=np.count_nonzero(glyph|template)
        score=np.count_nonzero(glyph&template)/max(1,union)
        scores[letter]=max(scores.get(letter,0),score)
    ranked=sorted(scores.items(),key=lambda p:p[1],reverse=True)
    if ranked and ranked[0][1]>=.82 and (len(ranked)==1 or ranked[0][1]-ranked[1][1]>=.13):
        return ranked[0][0]
    return None


def read_letter(frame,tile,cmd):
    x,y=tile.center;r=round(tile.width*.36)
    patch=np.asarray(frame.crop((x-r,y-r,x+r,y+r)).convert("RGB"))
    if _decorated(patch,tile):
        return None
    ink=(patch.min(axis=2)>=180) if tile.filled else (patch.max(axis=2)<=85)
    if not .04<=ink.mean()<=.65:
        return None
    # A straight I can be OCR'd as L or 1; its silhouette is definitive.
    yy,xx=np.nonzero(ink)
    if xx.max()-xx.min() < .24*(yy.max()-yy.min()):
        return "I"
    value=_ocr(ink,cmd,psm=10)
    if len(value)==1 and value.isascii() and value.isalpha():
        return value
    return None


@dataclass(frozen=True)
class RedCandidate:
    word: str
    blanks: tuple
    pattern: str
    recovery: bool = False


@dataclass
class RedScan:
    letters: str
    patterns: tuple
    primary: list
    recovery: list


def scan_red_candidates(frame,layout,wheel,lexicon,entries,cmd=None):
    """Rank actually constrained words first, then bounded wheel recovery.

    A timer board may have no word containing every wheel letter. Missing or
    incorrect single-character OCR and variant catalog rows must not create
    a permanent deadlock. Catalog answers are hints, never proof of progress.
    """
    cmd=resolve_tesseract_cmd(cmd,required=False)
    letters="".join(sorted(g.letter.upper() for g in wheel))
    inventory=Counter(letters)
    exact=set()
    frequency=Counter()
    for e in entries:
        words=[w.upper() for w in e.get("answers",[])
               if not (Counter(w.upper())-inventory)]
        frequency.update(words)
        if "".join(sorted(str(e.get("wheel","")).upper()))==letters:
            exact.update(words)
    observed={}
    templates=_wheel_templates(frame,wheel)
    completed=set()
    pending=[]
    for slot in layout.slots:
        tiles=[layout.tiles[c] for c in slot.cells]
        if slot.length>len(letters):
            continue
        for t in tiles:
            if t.cell not in observed:
                value=_template_letter(frame,t,templates) or (read_letter(frame,t,cmd) if cmd else None)
                # Blank/unread/foreign glyphs are unconstrained, not evidence
                # that all otherwise valid dictionary words are impossible.
                observed[t.cell]=value if value in inventory else None
        pattern="".join(observed[t.cell] or "_" for t in tiles)
        if all(t.filled for t in tiles):
            if "_" not in pattern and not Counter(pattern)-inventory:
                completed.add(pattern)
            continue
        pending.append((slot.length,pattern,tuple(t for t in tiles if not t.filled)))
    # Also keep actual word lengths for unconstrained or partially read slots.
    lengths={length for length,_,_ in pending}
    words_by_length={n:set(lexicon.candidates(letters,n)) |
                     {word for word in frequency if len(word)==n}
                     for n in lengths}
    primary={}
    recovery={}
    for n,pattern,blanks in pending:
        known=n-pattern.count("_")
        matches=[]
        near=[]
        for word in words_by_length[n]-completed:
            mismatch=sum(a!="_" and a!=b for a,b in zip(pattern,word))
            if not mismatch:
                matches.append(word)
            elif mismatch==1:
                near.append(word)
        # For unhinted slots, prefer exact wheel catalog words, but do not
        # require a full-wheel anagram. Shorter slots are legitimate too.
        for word in matches:
            priority=(not (known and len(matches)==1), word not in exact, -known, len(matches),
                      -n, -frequency[word], word)
            candidate=RedCandidate(word,blanks,pattern)
            if word not in primary or priority<primary[word][0]:
                primary[word]=(priority,candidate)
        for word in near:
            priority=(word not in exact,-known,-frequency[word],-n,word)
            candidate=RedCandidate(word,blanks,pattern,True)
            if word not in recovery or priority<recovery[word][0]:
                recovery[word]=(priority,candidate)
    # A split or missing tile can make observed slot lengths incorrect.
    # Exact-wheel bank entries may still be tried once, verified by new red
    # tile geometry rather than the incorrect slot. Never use unrelated
    # catalog words solely because a matching length exists.
    all_blanks=tuple(t for t in layout.tiles.values() if not t.filled)
    if all_blanks:
        for word in exact-completed-set(primary):
            priority=(False,0,-frequency[word],-len(word),word)
            if word not in recovery:
                recovery[word]=(priority,RedCandidate(word,all_blanks,"?",True))
    # Limit speculative near-pattern trials; a persistent failed list
    # should not turn into an unbounded dictionary sweep.
    ranked_primary=[c for _,c in sorted(primary.values(),key=lambda p:p[0])]
    ranked_recovery=[c for _,c in sorted(recovery.values(),key=lambda p:p[0])
                     if c.word not in primary]
    return RedScan(letters,tuple(p for _,p,_ in pending),
                   ranked_primary[:60],ranked_recovery[:24])


def red_candidates(frame,layout,wheel,lexicon,entries,cmd=None):
    """Compatibility helper: the best directly constrained candidates."""
    return scan_red_candidates(frame,layout,wheel,lexicon,entries,cmd).primary


def red_filled(frame,tile):
    x,y=tile.center;r=round(tile.width*.36)
    patch=np.asarray(frame.crop((x-r,y-r,x+r,y+r)).convert("RGB"))
    return _red(patch).mean()>=.48
