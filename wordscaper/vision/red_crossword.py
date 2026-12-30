"""Independent crossword mode for the timed, crimson-tile event.

Completed tiles are red with white letters, hints are black on pale tiles.
Disconnected completed words are legitimate in this mode.
"""
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
import re
import numpy as np
from PIL import Image
from wordscaper.solver.answer_bank import catalog_frequencies, entries_for_wheel, entries_for_level
from wordscaper.models import Cell, Tile, GridLayout, build_slots
from wordscaper.vision.results import _ocr
from wordscaper.vision.tesseract import resolve_tesseract_cmd


def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1)))


def _red(a, *, overlay=False):
    r,g,b = a.astype(np.int16).transpose(2,0,1)
    # Crimson tiles have a blue component. Some timed boards use
    # near-pure red (RGB 195, 1, 3). Keep the latter tightly saturated
    # so that warm scenery does not qualify as a filled tile.
    hue=(b-g>=24) | ((g<=25) & (r>=155) & ((b-g>=10) | (b<=30)))
    crimson=(r>=130)&(g<=85)&(r-g>=100)&hue&(r-b>=65)
    # Wind event tiles have a saturated vermilion face (240, 77, 27).
    # Restrict both channel differences to exclude sunsets and gold coins.
    vermilion=(r>=210)&(g>=53)&(g<=100)&(b<=50)&(g-b>=30)&(r-g>=130)
    # Amber completed tiles on some numbered/seasonal boards have a
    # distinct brighter orange face (242, 121, 37). Keep this separate
    # from vermilion: yellow rewards have a much higher green channel.
    amber=(r>=215)&(g>=103)&(g<=145)&(b<=65)&(g-b>=48)&(r-g>=85)&(r-b>=155)
    # In the brighter dark-blank theme, completed squares are gold rather
    # than amber (roughly RGB 247,168,51). They still carry white glyphs.
    gold=(r>=220)&(g>=146)&(g<=190)&(b<=85)&(g-b>=75)&(r-g>=55)&(r-b>=145)
    if overlay:
        # Only sample this range inside a measured cell. Reward overlays
        # darken the orange tile under the floating +1.
        vermilion |= (r>=175)&(g>=48)&(g<=100)&(b<=57)&(g-b>=24)&(r-g>=105)
        amber |= (r>=180)&(g>=85)&(g<=145)&(b<=65)&(g-b>=40)&(r-g>=72)&(r-b>=125)
        gold |= (r>=185)&(g>=130)&(g<=190)&(b<=90)&(g-b>=65)&(r-g>=45)&(r-b>=115)
    return crimson | vermilion | amber | gold


def _yellow(a):
    """Lemon-yellow completed faces with dark glyphs (not orange coins)."""
    r,g,b=a.astype(np.int16).transpose(2,0,1)
    return (r>=220)&(g>=215)&(b<=105)&(np.abs(r-g)<=40)&(g-b>=130)


def _violet(a, *, overlay=False):
    """Saturated violet faces with white glyphs, including deep royal purple."""
    r,g,b=a.astype(np.int16).transpose(2,0,1)
    # A lower green limit would exclude genuine deep purple squares.
    # Hue separation, saturation and the independent square/corner test
    # establish the face, not a minimum amount of green light.
    violet=(r>=50)&(r<=135)&(g<=90)&(b>=175)&(b-r>=85)&(b-g>=115)&(r-g>=15)
    if overlay:
        violet |= (r>=40)&(r<=125)&(g<=80)&(b>=145)&(b-r>=75)&(b-g>=95)&(r-g>=12)
    return violet


def _cyan(a, *, overlay=False):
    """Azure completed faces with white glyphs, distinct from a teal sky.

    Keep this palette independent of violet and red when measuring square
    seeds. High blue *and* green, strong red suppression, and the measured
    face corners distinguish the solid cyan tiles from snow or scenery.
    """
    r,g,b=a.astype(np.int16).transpose(2,0,1)
    cyan=(r<=65)&(g>=125)&(b>=185)&(g-r>=90)&(b-r>=130)&(b-g>=25)&(b-g<=105)
    # Flake's deeper blue (around 40,123,224) has less green. Retain
    # the independent square and gutter checks in _cyan_face.
    cyan |= ((r<=58)&(g>=110)&(b>=200)&(g-r>=70)&(b-r>=145)
             &(b-g>=80)&(b-g<=120))
    # White theme and high contrast. Scenery still has to pass the
    # physical square, corner and gutter tests at the fitted pitch.
    cyan |= (r>=35)&(r<75)&(g>80)&(b>190)&(b-r>130)&(b-g>95)
    if overlay:
        cyan |= (r<=60)&(g>=105)&(b>=150)&(g-r>=75)&(b-r>=105)&(b-g>=20)&(b-g<=100)
    return cyan


def _classic_filled_color(a, *, overlay=False):
    return _red(a, overlay=overlay) | _yellow(a) | _violet(a, overlay=overlay)


def _filled_color(a, *, overlay=False):
    return _classic_filled_color(a, overlay=overlay) | _cyan(a, overlay=overlay)


def numbered_header_mask(frame):
    w,h=frame.size
    crop=np.asarray(frame.crop((round(.30*w),round(.065*h),
                                round(.70*w),round(.105*h))).convert("RGB"))
    brightness = crop.min(axis=2)
    mask = brightness >= 190
    # On pastel scenery the usual mask is mostly background. Isolate
    # near-white text for both level OCR and heading comparisons.
    return brightness >= 245 if mask.mean() > .60 else mask


def red_numbered_level(frame,cmd=None):
    """Read just the numbered heading, not the pack name or event timer."""
    cmd=resolve_tesseract_cmd(cmd,required=False)
    if not cmd:
        return None
    mask=numbered_header_mask(frame)
    if not .015<=mask.mean()<=.60:
        return None
    match=re.fullmatch(r"LEVEL([1-9]\d{0,5})",_ocr(mask,cmd,psm=7))
    return int(match.group(1)) if match else None


def _heading_outline(frame):
    # On pastel boards compression changes how much white text survives
    # thresholding. The dark shadow of each glyph remains well defined.
    w,h = frame.size
    region = frame.crop((round(.30*w), round(.065*h), round(.70*w), round(.105*h)))
    gray = np.asarray(region.convert("L"), dtype=np.float32)
    if gray.size and np.mean(gray >= 190) > .60:
        ink = np.maximum(195-gray, 0)
        if np.count_nonzero(ink > 25) >= 60:
            return ink
    return None


def numbered_header_matches(reference,frame):
    if reference.size != frame.size:
        return False
    left, right = _heading_outline(reference), _heading_outline(frame)
    if left is not None and right is not None:
        # Compare the digits separately so the constant LEVEL prefix
        # cannot hide a changed number.
        start, end = round(.58*left.shape[1]), round(.84*left.shape[1])
        for a,b in ((left,right),(left[:,start:end],right[:,start:end])):
            a, b = a-a.mean(), b-b.mean()
            scale = float(np.sqrt(np.sum(a*a)*np.sum(b*b)))
            if scale == 0 or np.sum(a*b) < .95*scale:
                return False
        return True
    a,b=numbered_header_mask(reference),numbered_header_mask(frame)
    if a.shape!=b.shape:
        return False
    union=np.count_nonzero(a|b)
    return bool(union>=60 and np.count_nonzero(a&b)/union>=.78)


def amber_board(frame,layout):
    """Amber numbered boards must not silently become dictionary events."""
    for tile in layout.tiles.values():
        if not tile.filled:
            continue
        x,y=tile.center
        q=max(2,round(tile.width*.27))
        patch=np.asarray(frame.crop((x-q,y-q,x+q,y+q)).convert("RGB")).astype(np.int16)
        r,g,b=patch.transpose(2,0,1)
        amber=(r>=215)&(g>=103)&(g<=145)&(b<=65)&(g-b>=48)&(r-g>=85)
        gold=(r>=220)&(g>=146)&(g<=190)&(b<=85)&(g-b>=75)&(r-g>=55)
        if (amber|gold).mean()>.35:
            return True
    return False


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
    top,bottom=round(.13*h),round(.60*h)
    a=np.asarray(frame.crop((0,top,w,bottom)).convert("RGB"))
    # Keep the lemon palette separate. Combining the masks before fitting
    # lets the smaller orange/yellow coin decorations dominate tile size.
    mask=_red(a)
    colored=_square_boxes(mask,w,top) if mask.mean()>=.003 else []
    # Gold coins can supply a whole row of false red/gold seeds. Reject
    # a smaller decoration surrounded on all sides by an opaque black face.
    def on_black_face(box):
        x,y,bw,bh = box
        cx,cy = round(x+bw/2), round(y+bh/2)-top
        d = round(max(bw,bh)*.55)
        if not (d <= cx < w-d and d <= cy < len(a)-d):
            return False
        # A real square on black scenery still covers its inset corners.
        for offset in (d, round(min(bw,bh)*.41)):
            corners = a[[cy-offset,cy-offset,cy+offset,cy+offset],
                        [cx-offset,cx+offset,cx-offset,cx+offset]]
            if corners.max() > 24:
                return False
        return True
    colored = [box for box in colored if not on_black_face(box)]
    # Color-specific square seeds: circular rewards and butterflies fail
    # the corner test. Keep masks separate so decorative colors cannot
    # distort the measured pitch or dominant square size.
    for palette in (_yellow,_violet,_cyan):
        seeds=[]
        for x,y,bw,bh in _square_boxes(palette(a),w,top):
            cx,cy=round(x+bw/2),round(y+bh/2)-top
            size=min(bw,bh); offset=round(size*.35); radius=max(2,round(size*.08))
            corners=[a[cy+dy*offset-radius:cy+dy*offset+radius+1,
                       cx+dx*offset-radius:cx+dx*offset+radius+1]
                     for dx in (-1,1) for dy in (-1,1)]
            if (sum(p.size>0 and palette(p).mean()>=.65 for p in corners)>=3
                    and (palette is not _cyan or _cyan_face(a,cx,cy,size))):
                seeds.append((x,y,bw,bh))
        if len(seeds)>=3:
            size=np.median([min(b[2:]) for b in seeds])
            return seeds+[b for b in colored if abs(min(b[2:])-size)<=.18*size]
    return colored


def _star_rush_badge(frame):
    """Return the candidate countdown pixels, including an expired red rim.

    This is only a visual hint; require OCR or independent catalog geometry
    before it can route a screen into crossword play.
    """
    w,h=frame.size
    a=np.asarray(frame.crop((round(.39*w),round(.081*h),round(.54*w),
                              round(.125*h))).convert("RGB")).astype(np.int16)
    r,g,b=a.transpose(2,0,1)
    blue=(b>=95)&(b-r>=40)&(b-g>=15)
    # An expired badge retains a compact red rim around the dark face;
    # its blue fill can disappear completely. Keep the red evidence local
    # to the badge, excluding broad sunset or reward art.
    red=(r>=95)&(r-g>=25)&(r-b>=20)
    red_core=red[:,round(.12*red.shape[1]):round(.78*red.shape[1])]
    if blue.mean()<.22 and not (.055<=red.mean()<=.36 and red_core.mean()>=.08):
        return None
    digits=np.asarray(frame.crop((round(.40*w),round(.100*h),round(.53*w),
                                   round(.124*h))).convert("RGB")).min(axis=2)>=175
    return digits if .02<=digits.mean()<=.32 else None


def star_rush_badge_hint(frame):
    return _star_rush_badge(frame) is not None


def _star_rush_timer(frame,cmd=None):
    """The Star Rush badge covers the numbered heading with a countdown."""
    digits=_star_rush_badge(frame)
    if digits is None:
        return False
    cmd=resolve_tesseract_cmd(cmd,required=False)
    return bool(cmd and re.fullmatch(r"\d{1,2}:[0-5]\d",_ocr(digits,cmd,psm=7)))




def numbered_palette(frame,layout,cmd=None):
    """Star Rush and blue/violet numbered boards are not free-form dictionary events."""
    a=np.asarray(frame.convert("RGB"))
    count=0
    for t in layout.tiles.values():
        if not t.filled:
            continue
        x,y=t.center
        r=max(2,round(t.width*.3))
        patch=a[y-r:y+r,x-r:x+r]
        if patch.size and (_yellow(patch).mean()>=.35 or _violet(patch).mean()>=.35 or _cyan(patch).mean()>=.35):
            count+=1
            if count>=2:
                return True
    # Before the first colored fill, the Star Rush badge can still establish
    # that a normal level is active, even if the level number is hidden.
    return _star_rush_timer(frame,cmd)


def _timer(frame,cmd=None):
    """Require actual minute:second text in a gold or blue timer badge."""
    w,h=frame.size
    crop=np.asarray(frame.crop((round(.38*w),round(.052*h),round(.57*w),
                                round(.093*h))).convert("RGB")).astype(np.int16)
    r,g,b=crop.transpose(2,0,1)
    gold=(r>=145)&(g>=100)&(r-g>=8)&(g-b>=28)
    blue=(b>=130)&(b-r>=25)&(b-g>=-5)
    ink=crop.min(axis=2)>=175
    # Reject broad tinted backgrounds; a rim occupies a small part of this crop.
    rim=(gold|blue).mean()
    if not .008<=rim<=.38 or not .015<ink.mean()<.30:
        return False
    cmd=resolve_tesseract_cmd(cmd,required=False)
    if not cmd:
        return False
    # The gem above the digits may confuse OCR; isolate the timer's lower half.
    digits=np.asarray(frame.crop((round(.41*w),round(.066*h),round(.51*w),
                                   round(.084*h))).convert("RGB")).min(axis=2)>=175
    return bool(re.fullmatch(r"\d{1,2}:[0-5]\d",_ocr(digits,cmd,psm=7))
                or re.fullmatch(r"\d{1,2}:[0-5]\d",_ocr(ink,cmd,psm=7)))


def red_timer(frame,tesseract_cmd=None):
    return _timer(frame,tesseract_cmd) or _star_rush_timer(frame,tesseract_cmd)


def _pale_boxes(frame):
    w,h=frame.size
    a=np.asarray(frame.convert("RGB"))[round(.13*h):round(.60*h)].astype(np.int16)
    mask=(a.mean(axis=2)>=130)&(a.max(axis=2)-a.min(axis=2)<=65)
    return _square_boxes(mask,w,round(.13*h))


def _light_face(a,x,y,size):
    """Measure a light translucent face against its immediate gutters.

    A white tile over a bright sky can merge with a global pale-color mask.
    Opposing edges, rather than a fixed absolute brightness, establish it.
    """
    corner=round(size*.31); cr=max(2,round(size*.08))
    inner,outer,span=round(size*.43),round(size*.55),round(size*.32)
    if not (outer<=x<a.shape[1]-outer and outer<=y<a.shape[0]-outer):
        return False
    corners=[a[y+dy*corner-cr:y+dy*corner+cr+1,x+dx*corner-cr:x+dx*corner+cr+1]
             for dx in (-1,1) for dy in (-1,1)]
    if sum((q.mean(axis=2)>=140).mean()>=.75 and (q[:,:,2]>=95).mean()>=.75
           for q in corners)<3:
        return False
    sides=((a[y-span:y+span+1,x-inner],a[y-span:y+span+1,x-outer]),
           (a[y-span:y+span+1,x+inner],a[y-span:y+span+1,x+outer]),
           (a[y-inner,x-span:x+span+1],a[y-outer,x-span:x+span+1]),
           (a[y+inner,x-span:x+span+1],a[y+outer,x-span:x+span+1]))
    strong=[((p.astype(np.int16)-q.astype(np.int16)).mean(axis=1)>=11).mean()>=.65
            for p,q in sides]
    return (strong[0] and strong[1]) or (strong[2] and strong[3])


def _light_edge_boxes(frame):
    """Find compact pale squares even when scenery joins their color masks.

    Pair opposed vertical brightness steps of similar length. Deduplicate
    edge pixels and reject candidates without locally bright corners and
    opposing contrast. The lattice fitter still verifies multiple rows
    and columns independently; a timer alone never establishes a board.
    """
    w,h=frame.size
    top,bottom=round(.13*h),round(.60*h)
    a=np.asarray(frame.convert("RGB"))
    board=a[top:bottom].astype(np.int16)
    step=max(2,round(w*.004))
    delta=(board[:,2*step:]-board[:,:-2*step]).mean(axis=2)
    up,down=[],[]
    for x in range(delta.shape[1]):
        for sign,dest in ((1,up),(-1,down)):
            v=sign*delta[:,x]
            for lo,hi in _runs(v>=13):
                if .035*w<=hi-lo<=.21*w:
                    dest.append((x+step,lo,hi,float(v[lo:hi].mean())))
    # Bound noisy scenery cost. Retain the strongest edge segments.
    up=sorted(up,key=lambda e:-e[3])[:600]
    down=sorted(down,key=lambda e:-e[3])[:600]
    matches=[]
    for x,lo,hi,score in up:
        for xx,ll,hh,other in down:
            side=xx-x
            if not .045*w<=side<=.20*w:
                continue
            length=(hi-lo+hh-ll)/2
            if (.78<=side/length<=1.25 and abs(lo-ll)<=side*.15
                    and abs(hi-hh)<=side*.15):
                matches.append((score+other,x+side/2,top+(lo+hi+ll+hh)/4,side))
    selected=[]
    for _,x,y,side in sorted(matches,reverse=True):
        if any(abs(x-a)<=side*.20 and abs(y-b)<=side*.20 for a,b,_ in selected):
            continue
        if _light_face(a,round(x),round(y),side):
            selected.append((x,y,side))
    if len(selected)<5:
        return []
    size=float(np.median([side for _,_,side in selected]))
    return [(round(x-side/2),round(y-side/2),side,side)
            for x,y,side in selected if .84*size<=side<=1.18*size]


def _dark_face(a,x,y,size):
    """Allow one pixel of width jitter when sampling the narrow gutter."""
    if _dark_face_at_size(a,x,y,size):
        return True
    return (size >= 40 and round(size*.54) != round((size-1)*.54)
            and _dark_face_at_size(a,x,y,size-1))


def _dark_face_at_size(a,x,y,size):
    """Recognize a dark translucent square by local contrast, not scenery hue.

    Dark faces and pale faces are opposite polarities. Reward art may cover
    the middle, so estimate face brightness from four inset corners, then
    compare narrow edge strips to the actual gutters on three or more sides.
    """
    corner=round(size*.29); cr=max(2,round(size*.09))
    span=max(3,round(size*.30))
    inner=round(size*.43); outer=round(size*.54)
    if not (outer<=x<a.shape[1]-outer and outer<=y<a.shape[0]-outer):
        return False
    corners=[float(np.median(a[y+dy*corner-cr:y+dy*corner+cr+1,
                               x+dx*corner-cr:x+dx*corner+cr+1].mean(axis=2)))
             for dx in (-1,1) for dy in (-1,1)]
    center=float(np.median(corners))
    # High contrast uses opaque black, including under coin rewards.
    # Require near-black corners and four distinct, brighter gutters.
    solid = center < 20 and sum(c <= 24 for c in corners) >= 3
    if not solid and (not 20<=center<=155 or sum(abs(c-center)<=28 for c in corners)<3):
        return False
    strips=((a[y-span:y+span+1,x-inner],a[y-span:y+span+1,x-outer]),
            (a[y-span:y+span+1,x+inner],a[y-span:y+span+1,x+outer]),
            (a[y-inner,x-span:x+span+1],a[y-outer,x-span:x+span+1]),
            (a[y+inner,x-span:x+span+1],a[y+outer,x-span:x+span+1]))
    contrasts=[float(out.mean()-inside.mean()) for inside,out in strips]
    if solid:
        return min(contrasts) >= 25
    # A dark horizontal landscape stripe or isolated circle is insufficient.
    return (sum(d>=20 for d in contrasts)>=3 and min(contrasts)>=5
            or sum(d>=28 for d in contrasts)>=3 and min(contrasts)>=-12)


def _dark_boxes(frame):
    """Measure compact square seeds at several dark-face thresholds."""
    w,h=frame.size
    top,bottom=round(.13*h),round(.60*h)
    a=np.asarray(frame.convert("RGB"))
    gray=a[top:bottom].mean(axis=2)
    best=[]
    for threshold in (32,110,125,140,155):
        raw=_square_boxes(gray<=threshold,w,top)
        # The actual gutters must have the opposite polarity. Reject
        # scenery blobs before fitting or extending their positions.
        candidates=[(x,y,bw,bh) for x,y,bw,bh in raw
                    if _dark_face(a,round(x+bw/2),round(y+bh/2),min(bw,bh))]
        if len(candidates)>len(best):
            best=candidates
    return best


def dark_board(frame,layout):
    """Detect the dark-blank numbered palette without reading its glyphs."""
    a=np.asarray(frame.convert("RGB"))
    return sum(_dark_face(a,*t.center,t.width)
               for t in layout.tiles.values() if not t.filled)>=3


def _pitch(values, size, peer=None):
    groups=[]
    for v in sorted(values):
        if not groups or v-np.mean(groups[-1])>size*.25:
            groups.append([v])
        else:
            groups[-1].append(v)
    centers=np.array([np.mean(g) for g in groups])
    if not len(centers):
        return None
    if len(centers)==1:
        # A single row/column has no gap; the independently measured
        # orthogonal spacing is valid for the square crossword lattice.
        return (float(centers[0]),peer) if peer is not None else None
    gaps=np.diff(centers)
    good=gaps[(gaps>=.95*size)&(gaps<=1.30*size)]
    candidates=[float(np.median(good))] if len(good) else []
    if peer is not None:
        candidates.append(float(peer))
    # Disconnected filled words may be many columns apart. Treat observed
    # gaps as integer multiples, not a requirement for consecutive tiles.
    for gap in gaps:
        for n in range(1,max(2,int(gap/(.95*size))+1)):
            p=gap/n
            if .95*size<=p<=1.30*size:
                candidates.append(float(p))
    fits=[]
    for p in candidates:
        indexes=np.round((centers-centers[0])/p)
        if len(set(indexes))!=len(centers):
            continue
        # Fit origin and spacing jointly to avoid accumulated rounding drift.
        fitted,origin=np.linalg.lstsq(
            np.column_stack((indexes,np.ones(len(indexes)))),centers,rcond=None)[0]
        residual=float(np.max(np.abs(centers-origin-indexes*fitted))/fitted)
        if .95*size<=fitted<=1.30*size and residual<=.16:
            preference=abs(fitted-(peer if peer is not None else size*1.08))/size
            fits.append((residual+preference*.20,float(origin),float(fitted)))
    if not fits:
        return None
    _,origin,pitch=min(fits)
    return origin,pitch


def _red_face(a,x,y,size,*,palette=_filled_color):
    """Recover a colored tile when animation obscures its fitted rectangle."""
    if palette is _filled_color:
        # Azure scenery may itself be saturated. The new color must
        # satisfy the independent square boundary test, not just corners.
        return (_red_face(a,x,y,size,palette=_classic_filled_color)
                or _cyan_face(a,x,y,size))
    radius=round(size*.36)
    patch=a[y-radius:y+radius+1,x-radius:x+radius+1]
    if patch.shape[:2]!=(2*radius+1,2*radius+1):
        return False
    center_fraction=float(palette(patch).mean())
    if center_fraction<.25:
        return False
    offset=round(size*.35)
    cr=max(2,round(size*.095))
    corners=[]
    for dx in (-1,1):
        for dy in (-1,1):
            q=a[y+dy*offset-cr:y+dy*offset+cr+1,x+dx*offset-cr:x+dx*offset+cr+1]
            corners.append(q.size and palette(q, overlay=True).mean()>=.55)
    return sum(corners)>=3 or (center_fraction>=.48 and sum(corners)>=2)


def _cyan_face(a,x,y,size):
    """Require a locally bounded cyan square, never a broad blue landscape.

    The known cell's face and corners must agree, and at least three sides
    must cross from cyan to a non-cyan gutter within a narrow measured
    distance of the edge. Sample two/three offsets to allow small fitting
    errors and narrow gutters between adjacent filled squares.
    """
    if not _red_face(a,x,y,size,palette=_cyan):
        return False
    inner,span=round(size*.40),max(3,round(size*.30))
    offsets=sorted({round(size*f) for f in (.51,.54,.57)})
    h,w=a.shape[:2]
    edges=0
    for dx,dy in ((-1,0),(1,0),(0,-1),(0,1)):
        def strip(distance):
            xx,yy=x+dx*distance,y+dy*distance
            if dx:
                if 0<=xx<w and span<=yy<h-span:
                    return a[yy-span:yy+span+1,xx:xx+1]
            elif 0<=yy<h and span<=xx<w-span:
                return a[yy:yy+1,xx-span:xx+span+1]
            return None
        inside=strip(inner)
        if inside is None:
            continue
        colored=_cyan(inside,overlay=True)
        for distance in offsets:
            outside=strip(distance)
            if outside is not None and (colored & ~_cyan(outside,overlay=True)).mean()>=.55:
                edges+=1
                break
    return edges>=3



def _corner_rgb(a,tile):
    """Find a nearly uniform face from independently sampled inner corners."""
    x,y=tile.center
    size=min(tile.width,tile.height)
    o,r=round(size*.32),max(2,round(size*.075))
    if not (o+r<=x<a.shape[1]-o-r and o+r<=y<a.shape[0]-o-r):
        return None
    corners=[a[y+dy*o-r:y+dy*o+r+1,x+dx*o-r:x+dx*o+r+1].astype(np.int16)
             for dx in (-1,1) for dy in (-1,1)]
    colors=np.array([np.median(q,axis=(0,1)) for q in corners])
    color=np.median(colors,axis=0).astype(np.int16)
    if sum((np.max(np.abs(q-color),axis=2)<=24).mean()>=.72 for q in corners)<3:
        return None
    return color


def _unfamiliar_ink(patch,color):
    """Neutral light or dark ink, separately from the saturated face."""
    delta=np.max(np.abs(patch.astype(np.int16)-color),axis=2)
    light=(patch.min(axis=2)>=175)&(delta>=65)
    dark=(patch.max(axis=2)<=115)&(delta>=65)
    # A single high-contrast glyph, not two overlapping ink polarities.
    valid=[m for m in (light,dark) if .025<=m.mean()<=.53]
    return valid[0] if len(valid)==1 else None


def unfamiliar_face_color(a,tile):
    """Conservative unknown-hue check at an already measured cell.

    Never a global seed: demand a flat saturated face, a centered ink
    silhouette, and at least three independently bounded square edges.
    The caller must establish the actual before/after word transition.
    """
    color=_corner_rgb(a,tile)
    if color is None or color.max()<165 or np.ptp(color)<85:
        return None
    if _filled_color(color.astype(np.uint8).reshape(1,1,3)).item():
        return None
    x,y=tile.center
    size=min(tile.width,tile.height)
    inner,span=round(size*.40),max(3,round(size*.29))
    offsets=sorted({round(size*f) for f in (.51,.54,.57)})
    h,w=a.shape[:2]
    def near(strip):
        return np.max(np.abs(strip.astype(np.int16)-color),axis=2)<=24
    edges=0
    for dx,dy in ((-1,0),(1,0),(0,-1),(0,1)):
        def strip(d):
            xx,yy=x+dx*d,y+dy*d
            if dx and 0<=xx<w and span<=yy<h-span:
                return a[yy-span:yy+span+1,xx:xx+1]
            if dy and 0<=yy<h and span<=xx<w-span:
                return a[yy:yy+1,xx-span:xx+span+1]
            return None
        inside=strip(inner)
        if inside is None:
            continue
        matched=near(inside)
        for offset in offsets:
            outside=strip(offset)
            if outside is not None and (matched & ~near(outside)).mean()>=.65:
                edges+=1
                break
    if edges<3:
        return None
    r=round(size*.36)
    patch=a[y-r:y+r+1,x-r:x+r+1]
    if patch.shape[:2]!=(2*r+1,2*r+1) or near(patch).mean()<.40:
        return None
    ink=_unfamiliar_ink(patch,color)
    if ink is None:
        return None
    yy,xx=np.nonzero(ink)
    if not (.075*size<=np.ptp(xx)+1<=.76*size and
            .26*size<=np.ptp(yy)+1<=.76*size and
            abs((xx.min()+xx.max())/2-r)<=.18*size and
            abs((yy.min()+yy.max())/2-r)<=.18*size):
        return None
    return tuple(map(int,color))


def similar_fill_rgb(a,b):
    return a is not None and b is not None and max(abs(x-y) for x,y in zip(a,b))<=24


def unfamiliar_word_fills(before,after,layout,blanks,word):
    """Find a new same-color word, never a speculative individual pixel.

    Must be an entire previously blank part of a measured matching-length
    slot. First discovery requires multiple agreeing tiles; a one-cell
    crossing needs an independently confirmed hue on this same board.
    """
    if before.size!=after.size:
        return {}
    a,b=np.asarray(before.convert("RGB")),np.asarray(after.convert("RGB"))
    changed={}
    for t in blanks:
        color=unfamiliar_face_color(b,t)
        if color is None:
            continue
        old=_corner_rgb(a,t)
        if old is None or np.max(np.abs(old-np.asarray(color)))<55:
            continue
        changed[t.center]=color
    if not changed:
        return {}
    colors=list(changed.values())
    if not all(similar_fill_rgb(colors[0],v) for v in colors):
        return {}
    if len(changed)==1 and not any(t.filled and similar_fill_rgb(t.fill_rgb,colors[0])
                                   for t in layout.tiles.values()):
        return {}
    expected=[{layout.tiles[c].center for c in slot.cells if not layout.tiles[c].filled}
              for slot in layout.slots if slot.length==len(word)]
    if set(changed) not in expected:
        return {}
    # Independent witnesses outside this slot must remain recognizable.
    # A screen-wide tint, popup or different board must not teach a hue.
    other=[t for t in layout.tiles.values() if t.center not in changed]
    unchanged=0
    for t in other:
        x,y=t.center
        r=max(2,round(min(t.width,t.height)*.27))
        qa=a[y-r:y+r:2,x-r:x+r:2].astype(np.int16)
        qb=b[y-r:y+r:2,x-r:x+r:2].astype(np.int16)
        if qa.size and qa.shape==qb.shape and np.mean(np.abs(qa-qb))<=24:
            unchanged+=1
    if unchanged<max(2,int(np.ceil(.65*len(other)))):
        return {}
    return changed


def _measured_color(a, tile, colors):
    """Require real ink and gutters, allowing one pixel of pitch rounding."""
    if not colors:
        return None
    x,y = tile.center
    d = round(tile.width*.28)
    if not (d < x < a.shape[1]-d and d < y < a.shape[0]-d):
        return None
    corners = a[[y-d,y-d,y+d,y+d],[x-d,x+d,x-d,x+d]].astype(np.int16)
    if not any((np.abs(corners-c).max(axis=1)<=32).sum()>=2 for c in colors):
        return None
    for dx,dy in ((0,0),(0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)):
        probe = tile if not (dx or dy) else replace(tile,x=tile.x+dx,y=tile.y+dy)
        rgb = unfamiliar_face_color(a,probe)
        if rgb and any(similar_fill_rgb(rgb,c) for c in colors):
            return rgb
    return None


def calibrated_fills(frame, blanks, colors):
    """Apply only this board's proven colors at known tile centers."""
    if not colors:
        return {}
    a = np.asarray(frame.convert("RGB"))
    found = {}
    for tile in blanks:
        rgb = _measured_color(a, tile, colors)
        if rgb:
            found[tile.center] = rgb
    return found


def stable_unfamiliar_fills(previous,current):
    return bool(current and previous.keys()==current.keys() and
                all(similar_fill_rgb(previous[k],v) for k,v in current.items()))

def white_board_hint(frame):
    """Cheap routing hint only. Exact catalog geometry and wheel still gate input."""
    w,h = frame.size
    sample = np.asarray(frame.crop((0,round(.13*h),w,round(.56*h))).convert("RGB"))[::6,::6]
    return sample.size > 0 and (sample.min(axis=2)>240).mean() >= .055


def _white_face(a, tile):
    x,y = tile.center
    r = round(tile.width*.46)
    patch = a[y-r:y+r,x-r:x+r]
    return patch.size > 0 and (patch.min(axis=2)>240).mean()>.30


def _coin_blank(a, x, y, size):
    """A gold reward inside a black square at a measured crossword center."""
    r = round(.55 * size)
    if not (r <= x < a.shape[1]-r and r <= y < a.shape[0]-r):
        return False
    # Coin tiles can have a green, translucent background. Require the
    # centered gold disc and all four outline strokes, even on a rescan.
    d = max(2, round(.24 * size))
    patch = a[y-d:y+d:3, x-d:x+d:3]
    red, green, blue = patch.transpose(2, 0, 1)
    if ((red > 200) & (green > 115) & (blue < 85)).mean() < .65:
        return False
    inner = round(.41 * size)
    for axis, u, v in ((a, x, y), (a.swapaxes(0, 1), y, x)):
        for start, end in ((v-r, v-inner), (v+inner, v+r+1)):
            strip = axis[start:end, u-d:u+d]
            if not ((strip.max(axis=2) < 85).mean(axis=1) >= .75).any():
                return False
    return True


def _pale(a,x,y,size, *, strict=False):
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
    # Two adjacent edges can come from a neighboring tile and the HUD.
    # Require a pair of opposite edges to establish a full tile width or height.
    inner=round(size*.50); outer=round(size*.57)
    if not (outer<x<a.shape[1]-outer and outer<y<a.shape[0]-outer):
        return False
    outside=[a[y-outer:y-inner,x-inner:x+inner],
             a[y+inner:y+outer,x-inner:x+inner],
             a[y-inner:y+inner,x-outer:x-inner],
             a[y-inner:y+inner,x+inner:x+outer]]
    top,bottom,left,right = (np.mean(np.linalg.norm(q.astype(float)-center,axis=2)>45)>.48
                             for q in outside)
    return (top and bottom and left and right) if strict else ((top and bottom) or (left and right))



def _violet_at(a,x,y,size):
    r=max(2,round(size*.27))
    patch=a[y-r:y+r,x-r:x+r]
    return patch.size and _violet(patch).mean()>=.30


def violet_surface(frame,layout):
    """Only a group of physical violet tiles makes this a violet theme."""
    a=frame if isinstance(frame,np.ndarray) else np.asarray(frame.convert("RGB"))
    return sum(_violet_at(a,*t.center,t.width) for t in layout.tiles.values())>=3


def _violet_blank_face(a,x,y,size):
    # Bright translucent blanks can be pale cream over a saturated sunset.
    # Require three pale measured corners and independent discontinuities
    # across three of four sides; a horizontal scenery stripe fails.
    size=float(size)
    offset=round(size*.35)
    cr=max(2,round(size*.08))
    inner,outer,span=round(size*.44),round(size*.56),round(size*.30)
    if not (outer<x<a.shape[1]-outer and outer<y<a.shape[0]-outer):
        return False
    corners=[a[y+dy*offset-cr:y+dy*offset+cr+1,x+dx*offset-cr:x+dx*offset+cr+1]
             for dx in (-1,1) for dy in (-1,1)]
    if sum((q[:,:,2]>=100).mean()>=.7 and q.mean()>=135 for q in corners)<3:
        return False
    sides=((a[y-span:y+span+1,x-inner],a[y-span:y+span+1,x-outer]),
           (a[y-span:y+span+1,x+inner],a[y-span:y+span+1,x+outer]),
           (a[y-inner,x-span:x+span+1],a[y-outer,x-span:x+span+1]),
           (a[y+inner,x-span:x+span+1],a[y+outer,x-span:x+span+1]))
    return sum((np.linalg.norm(p.astype(np.int16)-q.astype(np.int16),axis=1)>=24).mean()>=.65
               for p,q in sides)>=3

def red_layout(frame, boxes=None, *, tesseract_cmd=None, timed=None):
    boxes=red_boxes(frame) if boxes is None else boxes
    dark_seeded=False
    if len(boxes)<3:
        timed=red_timer(frame,tesseract_cmd) if timed is None else timed
        if timed:
            # Prefer independently bounded square edges to a connected
            # global color mask on a completely empty pale timer board.
            edge_seeds=_light_edge_boxes(frame)
            if len(edge_seeds)>=5:
                measured=_layout_from_seeds(frame,boxes,edge_seeds,timed,
                                            tesseract_cmd,light_seeded=True)
                if measured is not None:
                    return measured
        # A dark-blank numbered crossword can be completely unsolved. It
        # has no colored face to seed the lattice and no event timer.
        timed=red_timer(frame,tesseract_cmd) if timed is None else timed
        if timed:
            seeds=boxes+_pale_boxes(frame)
        else:
            seeds=[]
        if len(seeds)<3:
            seeds=_dark_boxes(frame)
            if len(seeds)<5:
                return None
            dark_seeded=True
            size=float(np.median([min(bw,bh) for _,_,bw,bh in seeds]))
            seeds=seeds+[b for b in boxes if abs(min(b[2:])-size)<=.20*size]
    else:
        seeds=boxes
    return _layout_from_seeds(frame,boxes,seeds,timed,tesseract_cmd,dark_seeded=dark_seeded)


def unfamiliar_catalog_layout(frame):
    """Propose a lattice from repeated, bounded letter squares of one hue.

    Never use these seeds as gameplay evidence without the separate numbered
    catalog, wheel and completed-word checks in the router.
    """
    w,h = frame.size
    top,bottom = round(.13*h),round(.60*h)
    a = np.asarray(frame.convert("RGB"))
    board = a[top:bottom]
    sample = board[::4,::4].astype(np.int32)
    r,g,b = ((sample+8)//16).transpose(2,0,1)
    hist = np.bincount(((r*17+g)*17+b).ravel(), minlength=17**3)
    tried = []
    for key in hist.argsort()[::-1]:
        if hist[key] < .006*r.size or len(tried) >= 6:
            break
        color = np.array([key//289,key//17%17,key%17], dtype=np.int16)*16
        if (color.max()<160 or np.ptp(color)<80
                or any(similar_fill_rgb(color,c) for c in tried)
                or _filled_color(color.clip(0,255).astype(np.uint8).reshape(1,1,3)).item()):
            continue
        tried.append(color)
        mask = np.ones(board.shape[:2],dtype=bool)
        for channel,center in enumerate(color):
            plane = board[:,:,channel]
            mask &= (plane>=max(0,int(center)-26)) & (plane<=min(255,int(center)+26))
        seeds = _square_boxes(mask,w,top)
        if len(seeds)<3:
            continue
        # Check every fitted position before pruning short runs. One
        # missing square can otherwise hide the rest of a word.
        layout = _layout_from_seeds(frame,seeds,seeds,False,None,adaptive=color)
        if layout is not None and len(layout.slots)>=2:
            return layout
    return None


def catalog_light_layout(frame, boxes=None):
    """Measure an expanded light-tile lattice; NOT proof of a playable board.

    Scenery may erase one side of a tile, preventing a standalone edge seed.
    An independent fitted lattice lets us test opposing contrast at those
    positions too. Callers must match the exact wheel and catalog slot shape
    before using this less restrictive geometry to send any input.
    """
    boxes=red_boxes(frame) if boxes is None else boxes
    if len(boxes)>=3:
        return None
    seeds=_light_edge_boxes(frame)
    if len(seeds)<5:
        return None
    return _layout_from_seeds(frame,boxes,seeds,False,None,
                              light_seeded=True,expand_light=True)


def _layout_from_seeds(frame,boxes,seeds,timed,tesseract_cmd,*,dark_seeded=False,
                       light_seeded=False,expand_light=False,adaptive=None):
    if len(seeds)<3:
        return None
    a=np.asarray(frame.convert("RGB"))
    h,w=a.shape[:2]
    size=float(np.median([min(bw,bh) for _,_,bw,bh in seeds]))
    xs=[x+bw/2 for x,y,bw,bh in seeds]
    ys=[y+bh/2 for x,y,bw,bh in seeds]
    gx=_pitch(xs,size)
    gy=_pitch(ys,size)
    if gy is not None:
        gx=_pitch(xs,size,gy[1]) or gx
    if gx is not None:
        gy=_pitch(ys,size,gx[1]) or gy
    if gx is None or gy is None:
        return None
    x0,px=gx; y0,py=gy
    # Extend measured lattice to the bounded board area, not to the wheel.
    cols=range(int(np.ceil((size*.49-x0)/px)),int(np.floor((w-size*.49-x0)/px))+1)
    rows=range(int(np.ceil((.13*h-y0)/py)),int(np.floor((.60*h-y0)/py))+1)
    tiles={}
    # Dark translucent and pale faces are opposite polarities. On a
    # dark board, reject scenery stripes that pass only two pale edges.
    positions=[(ri,ci,round(x0+ci*px),round(y0+ri*py)) for ri in rows for ci in cols]
    violet=sum(_violet_at(a,round(x+bw/2),round(y+bh/2),min(bw,bh))
               for x,y,bw,bh in boxes)>=3
    dark_positions=({(ri,ci) for ri,ci,x,y in positions if _dark_face(a,x,y,size)}
                    if not violet and adaptive is None else set())
    strict_pale=len(dark_positions)>=3
    # Opaque black blanks cannot coexist with pale background fragments.
    # Count several independently bounded faces before suppressing pale seeds.
    opaque = strict_pale and sum(
        a[y,x].max() <= 24 for ri,ci,x,y in positions if (ri,ci) in dark_positions
    ) >= 3
    for ri in rows:
        y=round(y0+ri*py)
        for ci in cols:
            x=round(x0+ci*px)
            if adaptive is not None:
                cell=Cell(ri-rows.start,ci-cols.start)
                side=round(size)
                tile=Tile(cell,x-side//2,y-side//2,side,side)
                rgb=_measured_color(a,tile,(adaptive,))
                if rgb:
                    tiles[cell]=replace(tile,filled=True,fill_rgb=rgb)
                elif (_white_face(a,tile) and (_pale(a,x,y,size) or _light_face(a,x,y,size))) or _dark_face(a,x,y,size):
                    tiles[cell]=tile
                continue
            if violet:
                filled=_red_face(a,x,y,size,palette=_violet)
                blank=not filled and _violet_blank_face(a,x,y,size)
            else:
                filled=any(abs(x-(bx+bw/2))<px*.18 and abs(y-(by+bh/2))<py*.18
                           for bx,by,bw,bh in boxes) or _red_face(a,x,y,size)
                if light_seeded:
                    # Only independently measured square edges seed this
                    # topology. A scenery stripe may resemble a pale face
                    # at the next lattice pitch but lacks a measured box.
                    blank=not filled and any(abs(x-(bx+bw/2))<px*.18
                                             and abs(y-(by+bh/2))<py*.18
                                             for bx,by,bw,bh in seeds)
                    if expand_light and not filled and not blank:
                        blank=_light_face(a,x,y,size)
                else:
                    blank=not filled and ((ri,ci) in dark_positions or (not opaque and _pale(a,x,y,size,strict=strict_pale)))
            if not filled and not blank and not _coin_blank(a,x,y,size):
                continue
            cell=Cell(ri-rows.start,ci-cols.start)
            side=round(size)
            tiles[cell]=Tile(cell,x-side//2,y-side//2,side,side,filled=filled)
    if light_seeded and expand_light and len(tiles) >= 8:
        # In high contrast the white face survives even around reward art.
        # Use a board-wide consensus first. A bright ice shelf can pass
        # the legacy opposed-edge test without containing any white face.
        white = {c:t for c,t in tiles.items() if _white_face(a,t)}
        if len(white) >= max(8, .85*len(tiles)):
            tiles = white
    slots=build_slots(tiles)
    # Eliminate stray highlights that aren't part of any word.
    used={cell for slot in slots if slot.length>=3 for cell in slot.cells}
    tiles={c:t for c,t in tiles.items() if c in used}
    slots=[s for s in build_slots(tiles) if s.length>=3]
    if len(tiles)<5 or not slots:
        return None
    if light_seeded:
        # The edge bootstrap must have both axes and connected crossword
        # geometry. Avoid selecting an isolated row of landscape/UI shapes.
        if len(slots)<2 or not any(s.direction=="across" for s in slots) or not any(s.direction=="down" for s in slots):
            return None
    if dark_seeded:
        # Do not turn home scenery into an event. The independently read
        # LEVEL heading and connected word geometry must be present.
        if len(slots)<2 or (not timed and red_numbered_level(frame,tesseract_cmd) is None):
            return None
    elif not timed and not expand_light and sum(t.filled for t in tiles.values())<3:
        return None
    return GridLayout(len(rows),len(cols),tiles,slots)


def red_tile_faces(frame,layout,*,measured=None):
    """Independently sample the actual faces at a previously measured grid.

    A missing/occluded tile is unknown, not a deleted cell or a blank.
    """
    a=np.asarray(frame.convert("RGB"))
    faces={}
    violet=violet_surface(a,layout)
    colors = []
    for t in layout.tiles.values():
        if t.filled and t.fill_rgb and not any(similar_fill_rgb(t.fill_rgb,c) for c in colors):
            colors.append(t.fill_rgb)
    for cell,t in layout.tiles.items():
        x,y=t.center
        rgb = _measured_color(a,t,(t.fill_rgb,) if t.fill_rgb else colors)
        if rgb:
            faces[cell]=True
            if measured is not None:
                measured[cell]=rgb
        elif violet:
            if _red_face(a,x,y,t.width,palette=_violet):
                faces[cell]=True
            elif _violet_blank_face(a,x,y,t.width) or _coin_blank(a,x,y,t.width):
                faces[cell]=False
        elif _red_face(a,x,y,t.width):
            faces[cell]=True
        elif (_pale(a,x,y,t.width) or _dark_face(a,x,y,t.width)
              or _light_face(a,x,y,t.width) or _coin_blank(a,x,y,t.width)):
            faces[cell]=False
    return faces


def refresh_red_layout(frame,known,detected=None):
    """Retain measured topology only with substantial live face evidence.

    The caller separately validates the wheel. Missing cells stay in the
    geometry through a reward animation; a new board cannot inherit old
    filled cells. Newly detected aligned cells may extend the lattice.
    Return (layout, directly visible faces), or (None,{}) on lost identity.
    """
    measured={}
    faces=red_tile_faces(frame,known,measured=measured)
    if len(faces)<max(4,int(np.ceil(.65*len(known.tiles)))):
        return None,{}
    if any(known.tiles[c].filled and not value for c,value in faces.items()):
        return None,{}
    tiles={c:replace(t,filled=t.filled or faces.get(c,False),fill_rgb=measured.get(c,t.fill_rgb))
           for c,t in known.tiles.items()}
    if detected is not None:
        # Measured rows/columns may have different numerical origins
        # after a crop. Align by physical centers and fitted tile pitch.
        old=list(tiles.values())
        new=list(detected.tiles.values())
        overlap=sum(any(max(abs(t.center[0]-q.center[0]),abs(t.center[1]-q.center[1]))<=6
                        and abs(t.width-q.width)<=max(6,t.width*.12) for q in old)
                    for t in new)
        if overlap>=max(3,int(np.ceil(.75*min(len(old),len(new))))):
            ax=np.array([t.cell.col for t in old],dtype=float)
            ay=np.array([t.cell.row for t in old],dtype=float)
            xs=np.array([t.center[0] for t in old],dtype=float)
            ys=np.array([t.center[1] for t in old],dtype=float)
            def axis(indices,coords):
                if np.ptp(indices)==0:
                    return None
                pitch,origin=np.linalg.lstsq(
                    np.column_stack((indices,np.ones(len(indices)))),coords,rcond=None)[0]
                return float(pitch),float(origin)
            gx,gy=axis(ax,xs),axis(ay,ys)
            if gx is None and gy is not None:
                gx=(gy[0],float(xs[0]-ax[0]*gy[0]))
            if gy is None and gx is not None:
                gy=(gx[0],float(ys[0]-ay[0]*gx[0]))
            if gx is not None and gy is not None and min(gx[0],gy[0])>0:
                px,ox=gx;py,oy=gy
                for t in new:
                    x,y=t.center
                    col,row=round((x-ox)/px),round((y-oy)/py)
                    if not (0<=row<known.rows and 0<=col<known.cols
                            and abs(x-ox-col*px)<=6 and abs(y-oy-row*py)<=6
                            and abs(t.width-old[0].width)<=max(6,old[0].width*.12)):
                        continue
                    c=Cell(row,col)
                    if c not in tiles:
                        tiles[c]=replace(t,cell=c)
                        faces[c]=t.filled
    slots=[slot for slot in build_slots(tiles) if slot.length>=3]
    used={c for slot in slots for c in slot.cells}
    tiles={c:t for c,t in tiles.items() if c in used}
    return GridLayout(known.rows,known.cols,tiles,slots),{c:v for c,v in faces.items() if c in tiles}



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


def _contrast_ink(patch):
    """Use the local background and the actual ink, even at mid-brightness."""
    gray=patch.mean(axis=2)
    border=np.concatenate((gray[0],gray[-1],gray[:,0],gray[:,-1]))
    bg=float(np.median(border))
    bright=patch.min(axis=2)>=max(175,bg+35)
    dark=patch.max(axis=2)<=min(120,bg-35)
    # A neutral medium background must not force the wrong ink polarity.
    choices=[mask for mask in (bright,dark) if .025<=mask.mean()<=.75]
    if len(choices)==1:
        return choices[0]
    return bright if bg<135 else dark


def _wheel_templates(frame,wheel):
    import cv2
    templates=[]
    for g in wheel:
        if not all(hasattr(g,k) for k in ("x","y","width","height")):
            continue
        pad=max(3,round(min(g.width,g.height)*.12))
        crop=np.asarray(frame.crop((g.x-pad,g.y-pad,g.x+g.width+pad,
                                    g.y+g.height+pad)).convert("RGB"))
        ink=_contrast_ink(crop)
        # The padded crop can include flecks of scenery beyond the rim.
        # Even a single detached pixel changes the scale of the template.
        # Uppercase wheel letters have one connected body.
        _,labels,stats,_ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
        if len(stats)>2:
            main = 1 + stats[1:,cv2.CC_STAT_AREA].argmax()
            if stats[main,cv2.CC_STAT_AREA] >= .95*ink.sum():
                ink = labels == main
        if .06<ink.mean()<.80:
            glyph=_glyph_image(ink)
            if glyph is not None:
                templates.append((g.letter.upper(),glyph))
    return templates


def _decorated(patch,tile):
    # Crimson faces are inherently saturated; only check pale/blank faces.
    # The black hinted glyph is neutral, while reward art is chromatic.
    if tile.filled:
        return False
    color=patch.astype(np.int16)
    border=np.concatenate((color[0],color[-1],color[:,0],color[:,-1]))
    face=np.median(border,axis=0)
    return np.mean((np.ptp(color,axis=2)>90) &
                   (np.linalg.norm(color-face,axis=2)>60))>.09


def _tile_ink(patch,tile):
    # Choose hint contrast from the face itself. White ink on dark empty
    # cells is not a filled square; fill state is independently verified.
    if tile.filled and tile.fill_rgb is not None:
        learned_ink=_unfamiliar_ink(patch,np.asarray(tile.fill_rgb))
        if learned_ink is not None:
            return learned_ink
    if tile.filled and _yellow(patch).mean()>=.25:
        return patch.max(axis=2)<=170
    if tile.filled:
        return patch.min(axis=2)>=180
    return _contrast_ink(patch)


def _template_letter(frame,tile,templates):
    x,y=tile.center;r=round(tile.width*.36)
    patch=np.asarray(frame.crop((x-r,y-r,x+r,y+r)).convert("RGB"))
    if _decorated(patch,tile):
        return None
    ink=_tile_ink(patch,tile)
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


# Exact binary masks only. Never reuse a failed read or a changed hint.
_ink_cache = OrderedDict()


def read_letter(frame,tile,cmd):
    x,y=tile.center;r=round(tile.width*.36)
    patch=np.asarray(frame.crop((x-r,y-r,x+r,y+r)).convert("RGB"))
    if _decorated(patch,tile):
        return None
    ink=_tile_ink(patch,tile)
    if not .04<=ink.mean()<=.65:
        return None
    # A straight I can be OCR'd as L or 1; its silhouette is definitive.
    yy,xx=np.nonzero(ink)
    if xx.max()-xx.min() < .24*(yy.max()-yy.min()):
        return "I"
    key=(cmd,ink.shape,np.packbits(ink).tobytes())
    if key in _ink_cache:
        _ink_cache.move_to_end(key)
        return _ink_cache[key]
    value=_ocr(ink,cmd,psm=10)
    if len(value)==1 and value.isascii() and value.isalpha():
        _ink_cache[key]=value
        if len(_ink_cache)>256:
            _ink_cache.popitem(last=False)
        return value
    return None


def _cached_tile_letter(frame,tile,templates,cmd,letter_cache):
    """Reuse only a positive glyph at the same measured tile and fill state.

    Minor video compression changes should not launch another OCR process
    for an otherwise unchanged crossing. New/changed glyphs are read again.
    The owning board clears this cache on changes of identity or a deliberate
    independent recovery read.
    """
    def read():
        return _template_letter(frame,tile,templates) or (read_letter(frame,tile,cmd) if cmd else None)
    if letter_cache is None:
        return read()
    x,y=tile.center;r=round(tile.width*.36)
    patch=np.asarray(frame.crop((x-r,y-r,x+r,y+r)).convert("RGB"))
    if _decorated(patch,tile):
        return None
    ink=_tile_ink(patch,tile)
    if not .04<=ink.mean()<=.65:
        return None
    glyph=_glyph_image(ink)
    if glyph is None:
        return None
    key=(tile.center,tile.width,tile.height,tile.filled)
    previous=letter_cache.get(key)
    if previous is not None:
        old,value=previous
        overlap=np.count_nonzero(old&glyph)/max(1,np.count_nonzero(old|glyph))
        if overlap>=.97:
            return value
    value=read()
    if value:
        letter_cache[key]=(glyph,value)
    else:
        letter_cache.pop(key,None)
    return value


@dataclass(frozen=True)
class RedCandidate:
    word: str
    blanks: tuple
    pattern: str
    recovery: bool = False
    preferred: bool = False


@dataclass
class RedScan:
    letters: str
    patterns: tuple
    primary: list
    recovery: list
    level: int | None = None
    bank_status: str = "unidentified"
    bank_answers: tuple = ()
    completed: tuple = ()
    bank_levels: tuple = ()  # possible levels for an identical answer set
    open_tiles: tuple = ()


def infer_numbered_level(entries, letters, layout, completed=()):
    """Resolve the exact wheel against independent geometry and filled words.

    An imperfect lattice may split a slot or add a phantom tile. A near
    shape is admissible only with multiple observed complete words, all
    agreeing with one unique catalog level/answer set. Wheel alone is
    never sufficient (AEHLLT occurs on several numbered levels).
    """
    slots=Counter(slot.length for slot in layout.slots)
    inventory=Counter(letters)
    completed=set(completed)
    exact=set()
    near=set()
    if not slots or len(layout.slots)<2:
        return None
    for row in entries_for_wheel(entries,letters):
        number=row.get("level")
        if not isinstance(number,int) or number<1:
            continue
        answers={str(w).upper() for w in row.get("answers",())}
        if not answers or any(Counter(w)-inventory for w in answers):
            continue
        expected=Counter(map(len,answers))
        count=row.get("tile_count")
        if completed and not completed<=answers:
            continue
        identity=(number,frozenset(answers))
        if expected==slots and (count is None or count==len(layout.tiles)):
            exact.add(identity)
        if (len(completed)>=2 and abs(len(layout.slots)-len(answers))<=1
                and sum((expected-slots).values())+sum((slots-expected).values())<=4
                and (count is None or abs(count-len(layout.tiles))<=2)):
            near.add(identity)
    matches=exact or near
    return next(iter(matches))[0] if len(matches)==1 else None



def shared_numbered_catalog(entries,letters,layout,completed=()):
    """Find identical answer sets even if the numbered identity is ambiguous.

    Require exact wheel multiplicity and the full independently measured
    slot-length multiset. Never merge variants, guess a level number or
    choose between different possible answer lists. Missing/stale tile
    counts cannot distinguish two otherwise identical word lists, but at
    least one matching row must have a compatible count or no count.
    """
    slots=Counter(s.length for s in layout.slots)
    if len(layout.slots)<2:
        return None
    inventory=Counter(letters)
    completed=set(completed)
    matches=set()
    count_agrees=False
    for row in entries_for_wheel(entries,letters):
        level=row.get("level")
        if not isinstance(level,int) or level<1:
            continue
        answers=frozenset(str(w).upper() for w in row.get("answers",()))
        if (not answers or any(Counter(w)-inventory for w in answers)
                or Counter(map(len,answers))!=slots or not completed<=answers):
            continue
        matches.add((level,answers))
        count=row.get("tile_count")
        count_agrees |= count is None or count==len(layout.tiles)
    levels={level for level,_ in matches}
    answer_sets={answers for _,answers in matches}
    if len(levels)<2 or len(answer_sets)!=1 or not count_agrees:
        return None
    return tuple(sorted(levels)),tuple(sorted(next(iter(answer_sets))))

def infer_light_catalog_level(entries,letters,layout,level_hint=None):
    """Require an exact shape, not nearest-wheel recovery, for light expansion."""
    if layout is None or any(t.filled for t in layout.tiles.values()):
        return None
    candidates=entries_for_level(entries,level_hint) if level_hint is not None else entries
    return infer_numbered_level(candidates,letters,layout)


def observed_completed_words(frame,layout,wheel,cmd=None,letter_cache=None):
    """Read only complete physical colored slots, independently of the bank."""
    cmd=resolve_tesseract_cmd(cmd,required=False)
    templates=_wheel_templates(frame,wheel)
    inventory=Counter(g.letter.upper() for g in wheel)
    observed={}
    words=set()
    for slot in layout.slots:
        tiles=[layout.tiles[c] for c in slot.cells]
        if not all(t.filled for t in tiles) or slot.length>len(wheel):
            continue
        for t in tiles:
            if t.cell not in observed:
                observed[t.cell]=_cached_tile_letter(frame,t,templates,cmd,letter_cache)
        glyphs=[observed[t.cell] for t in tiles]
        if all(glyphs):
            word="".join(glyphs)
            if not Counter(word)-inventory:
                words.add(word)
    return words


def _numbered_bank(entries,level,letters,require_level):
    if level is None:
        return ("unreadable-level" if require_level and entries else "unidentified"),set()
    rows=entries_for_level(entries,level)
    if not rows:
        return "level-not-in-bank",set()
    inventory=Counter(letters)
    matches=[]
    for row in rows:
        words={str(w).upper() for w in row.get("answers",())}
        if (Counter(str(row.get("wheel","")).upper())==inventory and words
                and all(len(w)>=3 and not Counter(w)-inventory for w in words)):
            matches.append(frozenset(words))
    if not matches:
        return "wheel-mismatch",set()
    if len(set(matches))!=1:
        return "ambiguous-level",set()
    return "matched",set(matches[0])


def scan_red_candidates(frame,layout,wheel,lexicon,entries,cmd=None,*,letter_cache=None,level=None,require_level=False,shared_catalog=None):
    """Rank actually constrained words first, then bounded wheel recovery.

    A timer board may have no word containing every wheel letter. Missing or
    incorrect single-character OCR and variant catalog rows must not create
    a permanent deadlock. Catalog answers are hints, never proof of progress.
    """
    cmd=resolve_tesseract_cmd(cmd,required=False)
    letters="".join(sorted(g.letter.upper() for g in wheel))
    inventory=Counter(letters)
    status,bank_answers=_numbered_bank(entries,level,letters,require_level)
    bank_levels=()
    if status=="unreadable-level" and shared_catalog is not None:
        bank_levels,answers=shared_catalog
        status,bank_answers="matched",set(answers)
    if status in {"wheel-mismatch","ambiguous-level","unreadable-level"}:
        # A numbered board with a catalog entry is not a guessing game.
        # The player will independently reread the heading and wheel.
        return RedScan(letters,(),[],[],level,status)
    if status=="matched":
        exact=bank_answers
        frequency=Counter(bank_answers)
    else:
        frequency=catalog_frequencies(entries, letters)
        exact={w.upper() for e in entries_for_wheel(entries, letters)
               for w in e.get("answers",[]) if not (Counter(w.upper())-inventory)}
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
                value=_cached_tile_letter(frame,t,templates,cmd,letter_cache)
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
    words_by_length=({n:{word for word in bank_answers if len(word)==n} for n in lengths}
                     if status=="matched" else
                     {n:set(lexicon.candidates(letters,n)) |
                      {word for word in frequency if len(word)==n} for n in lengths})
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
            candidate=RedCandidate(word,blanks,pattern,preferred=bool((known and len(matches)==1) or word in exact))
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
        # With a complete catalog shape, a missed glyph on a solved
        # slot cannot justify swiping a word of a closed length.
        verified = (status == "matched" and Counter(s.length for s in layout.slots)
                    == Counter(map(len, bank_answers)))
        for word in exact-completed-set(primary):
            if verified and len(word) not in lengths:
                continue
            priority=(False,0,-frequency[word],-len(word),word)
            if word not in recovery:
                recovery[word]=(priority,RedCandidate(word,all_blanks,"?",True))
    # Event variants may have an extra anagram absent from the regular
    # catalog. A fragmented long slot can masquerade as a short one.
    # Try a bounded set of actual full-wheel dictionary words ahead of
    # arbitrary one-letter-mismatch guesses, on the same verified board.
    if status!="matched" and all_blanks and len(letters)>=5:
        anagrams=set(lexicon.candidates(letters,len(letters)))-completed-set(primary)
        for word in sorted(anagrams,key=lambda w:(-frequency[w],w))[:8]:
            recovery[word]=((-1,0,-frequency[word],-len(word),word),
                           RedCandidate(word,all_blanks,"full-wheel",True))
    # Limit speculative near-pattern trials; a persistent failed list
    # should not turn into an unbounded dictionary sweep.
    ranked_primary=[c for _,c in sorted(primary.values(),key=lambda p:p[0])]
    ranked_recovery=[c for _,c in sorted(recovery.values(),key=lambda p:p[0])
                     if c.word not in primary]
    return RedScan(letters,tuple(p for _,p,_ in pending),
                   ranked_primary[:60],ranked_recovery[:24],level,status,
                   tuple(sorted(bank_answers)),tuple(sorted(completed)),bank_levels,
                   tuple(blanks for _,_,blanks in pending))


def red_candidates(frame,layout,wheel,lexicon,entries,cmd=None):
    """Compatibility helper: the best directly constrained candidates."""
    return scan_red_candidates(frame,layout,wheel,lexicon,entries,cmd).primary


def _filled_at(a,tile):
    x,y=tile.center;r=round(tile.width*.36)
    patch=a[y-r:y+r,x-r:x+r]
    if patch.shape[:2]!=(2*r,2*r):
        return False
    return _red(patch).mean()>=.48 or ((_yellow(patch)|_violet(patch)|_cyan(patch)).mean()>=.35 and _red_face(a,x,y,tile.width))


def red_filled(frame,tile):
    x,y=tile.center;r=round(tile.width*.36)
    patch=np.asarray(frame.crop((x-r,y-r,x+r,y+r)).convert("RGB"))
    return _red(patch).mean()>=.48 or ((_yellow(patch)|_violet(patch)|_cyan(patch)).mean()>=.35 and _red_face(np.asarray(frame.convert("RGB")),x,y,tile.width))


def red_filled_centers(frame,tiles,*,violet=False,focus=None):
    """Check predicted blanks first, retaining full coverage on a miss."""
    a = np.asarray(frame if frame.mode == "RGB" else frame.convert("RGB"))

    def filled(t):
        if violet:
            return _red_face(a, *t.center, t.width, palette=_violet)
        return _filled_at(a, t)

    if focus:
        hits = {t.center for t in tiles if t.center in focus and filled(t)}
        if hits:
            return hits
        return {t.center for t in tiles if t.center not in focus and filled(t)}
    return {t.center for t in tiles if filled(t)}


def compact_countdown(frame):
    """Detect the small M:SS badge under the camera cutout, without OCR.

    This is a changing header, never a level ID. Require three separate
    tall digits and the two dots in the gap on a dark face.
    """
    w,h = frame.size
    if w < 240 or h <= w:
        return False
    crop = frame.crop((round(.415*w),round(.067*h),round(.505*w),round(.082*h)))
    ink = np.asarray(crop.convert("RGB").resize((65,24))).min(axis=2)
    if (ink < 135).mean() < .60:
        return False
    mask = ink >= 165
    runs = _runs(mask[3:21].any(axis=0))
    digits = [(x,y) for x,y in runs if 5<=y-x<=14 and
              mask[3:21,x:y].any(axis=1).sum()>=12]
    if len(digits)!=3:
        return False
    left, right = digits[0][1],digits[1][0]
    if not 20<=left<=24 or not 28<=right<=33:
        return False
    dots = mask[:,left:right].any(axis=1)
    return bool(dots[8:13].any() and dots[15:20].any() and not dots[13:15].any())


def glyph_lattice(frame):
    """Propose a partial high-contrast board from glyphs and white blanks.

    Foreground lettering survives when the filled squares merge into scenery.
    This geometry alone must never authorize input.
    """
    try:
        import cv2
    except ImportError:
        return None
    w,h = frame.size
    top = round(.13*h)
    board = np.asarray(frame.crop((0,top,w,round(.56*h))).convert("RGB"))
    mask = (board.min(axis=2)>190).astype(np.uint8)
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    blanks = [(x+bw/2,top+y+bh/2,bw) for x,y,bw,bh,area in stats
              if .045*w<=bw<=.16*w and .94<=bw/bh<=1.06 and area>.88*bw*bh]
    if not blanks:
        return None
    size = int(np.median([b[2] for b in blanks]))
    points = [(x,y,False) for x,y,width in blanks if abs(width-size)<.1*size]
    points.extend((x+bw/2,top+y+bh/2,True) for x,y,bw,bh,area in stats
                  if .44*size<=bh<=.60*size and .06*size<=bw<=.62*size
                  and area>=.03*size*size)
    if not 8<=len(points)<=120:
        return None
    gx = _pitch([x for x,y,_ in points],size)
    gy = _pitch([y for x,y,_ in points],size)
    if not gx or not gy or abs(gx[1]-gy[1])>.06*size:
        return None
    tiles = {}
    for x,y,filled in points:
        col,row = round((x-gx[0])/gx[1]),round((y-gy[0])/gy[1])
        cell = Cell(row,col)
        if cell in tiles:
            return None
        tiles[cell] = Tile(cell,round(x)-size//2,round(y)-size//2,size,size,filled=filled)
    slots = [s for s in build_slots(tiles) if s.length>=3]
    if len({s.direction for s in slots})!=2 or {c for s in slots for c in s.cells}!=set(tiles):
        return None
    return GridLayout(max(c.row for c in tiles)+1,max(c.col for c in tiles)+1,tiles,slots)
