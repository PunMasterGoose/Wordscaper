"""Recognize the home-screen LEVEL button without guessing tap locations."""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
from PIL import Image
try:
    import cv2
except ImportError:  # The independent outline detector also supports offline tests.
    cv2 = None

from wordscaper.vision.results import _capsule_candidates, _ocr
from wordscaper.vision.tesseract import resolve_tesseract_cmd
from wordscaper.vision.navigation_diagnostics import trace_navigation


@dataclass(frozen=True)
class LevelButton:
    level: int
    bounds: tuple[int, int, int, int]

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.bounds
        return x + w // 2, y + h // 2


@dataclass(frozen=True)
class LevelScreenProbe:
    button: LevelButton | None = None
    # Positive home evidence, but no unambiguous, actionable level label yet.
    waiting_for_label: bool = False


def _valid_box(box, width, height):
    x,y,bw,bh = box
    return (.30*width <= bw <= .72*width and .028*height <= bh <= .10*height
            and 2.5 <= bw/bh <= 6.4 and abs(x+bw/2-width/2) <= .075*width
            and .53*height <= y+bh/2 <= .88*height)


def button_outlines(image: np.ndarray, *, fallback=True) -> list[tuple[int, int, int, int]]:
    """Find centered white-outlined buttons at varying vertical positions."""
    if not isinstance(image, np.ndarray) or image.ndim != 3:
        return []
    h,w = image.shape[:2]
    boxes = []
    if cv2 is not None:
        x0,x1 = round(w*.10),round(w*.90)
        y0,y1 = round(h*.47),round(h*.93)
        hsv = cv2.cvtColor(image[y0:y1,x0:x1],cv2.COLOR_BGR2HSV)
        for threshold in (195,170):
            mask = cv2.inRange(hsv,(0,0,threshold),(180,65,255))
            contours,_ = cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x,y,bw,bh = cv2.boundingRect(contour)
                box=(x+x0,y+y0,bw,bh)
                if _valid_box(box,w,h) and cv2.contourArea(contour)/(bw*bh) >= .78:
                    boxes.append(box)
            if boxes:
                break
    if not boxes and fallback:
        # Independent paired-side geometry works when a contour breaks or a
        # seasonal theme changes the rounded button shape.
        frame=Image.fromarray(image[:,:,::-1].astype(np.uint8),"RGB")
        for sample in (frame,frame.point(lambda v:min(255,round(v*1.16)))):
            for x,y,r,b in _capsule_candidates(sample):
                box=(x,y,r-x,b-y)
                if _valid_box(box,w,h):
                    boxes.append(box)
            if boxes:
                break
    boxes.sort(key=lambda b:b[2]*b[3],reverse=True)
    unique=[]
    for box in boxes:
        if not any(abs(box[0]-b[0]) < .02*w and abs(box[1]-b[1]) < .01*h for b in unique):
            unique.append(box)
    return unique


def _colored_button_outlines(image):
    """Find the upper capsule of difficulty-tagged LEVEL buttons.

    A strongly chromatic rim can be red, magenta, or blue rather than
    white. Require two horizontal rims surrounding a quieter interior,
    plus both measured curved sides. The attached difficulty tab extends
    below the lower rim and must not be included in the label crop.
    """
    h,w=image.shape[:2]
    x0,x1=round(.10*w),round(.90*w)
    y0,y1=round(.49*h),round(.91*h)
    step=max(1,round(w/360))
    sample=image[y0:y1:step,x0:x1:step].astype(np.int16)
    b,g,r=sample.transpose(2,0,1)
    # Red and purple/blue difficulty rims contrast strongly with green;
    # yellow scenery and white text do not meet this criterion.
    peak=np.maximum(r,b)
    # A warm sunset or pink event background can satisfy an absolute
    # channel-difference threshold across an entire side of the screen.
    # Start with relative saturation, which isolates the vivid difficulty
    # rim from pastel scenery. Retain the old looser mask as a fallback
    # for genuinely muted button palettes.
    color=(peak>=120)&(peak-g>=70)
    # Segment locally vivid color families before the broad chroma mask.
    # A blue mountain or warm sunset can share the old green-distance
    # threshold across a whole side of the capsule. Mixing these pixels
    # with a magenta rim breaks its paired-side geometry. Keep the
    # original relative/absolute masks for desaturated or dim controls.
    vivid=(peak>=175)&(g<=75)&(peak-g>=100)
    magenta=vivid&(np.minimum(r,b)>=135)&(np.minimum(r,b)-g>=85)
    red=vivid&(r-b>=45)
    blue=vivid&(b-r>=45)
    for mask in (magenta,red,blue,vivid,color&(2*g<=peak),color):
        boxes=_colored_capsules(mask,h,w,x0,y0,step)
        if boxes:
            return boxes
    return []


def _supported_rim(side):
    """Locate the strongest contiguous strip, excluding detached scenery."""
    support = side.mean(axis=0)
    columns = np.flatnonzero(support >= .45)
    if not len(columns):
        return None
    strips = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    return max(strips, key=lambda strip: support[strip].sum())


def _colored_capsules(color,h,w,x0,y0,step):
    """Measure both sides and rims in a candidate chromatic mask."""
    def sx(f):
        return round((f*w-x0)/step)
    central=color[:,sx(.32):sx(.68)]
    if not central.size:
        return []
    rows=np.flatnonzero(central.mean(axis=1)>=.72)
    if not len(rows):
        return []
    starts=np.r_[0,np.flatnonzero(np.diff(rows)>2)+1]
    ends=np.r_[starts[1:],len(rows)]
    bands=[(int(rows[i]),int(rows[j-1])+1) for i,j in zip(starts,ends)
           if j-i>=max(2,round(.002*h/step))]
    boxes=[]
    for i,(top,top_end) in enumerate(bands):
        if (top_end-top)*step>.016*h:
            continue  # large filled panels are not capsule rims
        for bottom,bottom_end in bands[i+1:]:
            gap=(bottom-top)*step
            if gap>.10*h:
                break
            if gap<.026*h:
                continue
            interior=color[top_end:bottom]
            if not len(interior) or central[top_end:bottom].mean()>.28:
                continue
            middle=interior[round(.24*len(interior)):round(.76*len(interior))]
            left=middle[:,sx(.12):sx(.36)]
            right=middle[:,sx(.64):sx(.88)]
            if not left.size or not right.size:
                continue
            if (min(left.any(axis=1).mean(),right.any(axis=1).mean())<.68
                    or max(left.mean(),right.mean())>.60):
                continue
            # One matching flower or sparkle outside a side must not
            # stretch the label crop. Require vertical support on each rim.
            lx,rx=_supported_rim(left),_supported_rim(right)
            if lx is None or rx is None:
                continue
            l=x0+(sx(.12)+int(lx[0]))*step
            rr=x0+(sx(.64)+int(rx[-1])+1)*step
            # The difficulty footer may be a continuation of the bottom
            # band. Measure only a rim roughly as thick as the top one.
            end=min(bottom_end,bottom+max(2,top_end-top))
            box=(l,y0+top*step,rr-l,(end-top)*step)
            if _valid_box(box,w,h):
                boxes.append(box)
            break
    return boxes


def _logo_mask(image):
    h,w=image.shape[:2]
    logo=image[round(.13*h):round(.26*h),round(.04*w):round(.96*w)]
    mask=(logo.min(axis=2)>195).astype(np.uint8)*255
    return mask,h,w


def _logo_shape(image):
    if cv2 is None or not isinstance(image,np.ndarray) or image.ndim!=3:
        return False
    mask,h,w=_logo_mask(image)
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    return sum(.025*h <= bh <= .075*h and area >= .0004*w*h
               for x,y,bw,bh,area in stats[1:]) >= 5


def _title_landmarks(image):
    h = image.shape[0]
    title = cv2.resize(image[round(.13*h):round(.27*h)],(360,110),
                       interpolation=cv2.INTER_AREA)
    b,g,r = title.astype(np.int16).transpose(2,0,1)
    gold = (r>165)&(g>100)&(b<110)&(r-b>100)
    if gold[28:57,74:97].mean()<.36:
        return False

    def components(mask):
        return cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:]

    suns = [(x+w/2,y+height/2) for x,y,w,height,area in components(gold)
            if 26<=w<=42 and 26<=height<=43 and .80<=w/height<=1.2
            and 78<=x+w/2<=94 and 31<=y+height/2<=60
            and .57<=area/(w*height)<=.90]
    if len(suns)!=1:
        return False
    cy = suns[0][1]
    letters = [x for x,y,w,height,area in components(title.min(axis=2)>185)
               if 101<=x<=330 and 12<=w<=68 and 24<=height<=40
               and abs(y+height/2-cy)<6 and area>=100]
    if len(letters)<4 or min(letters)>144 or max(letters)<268:
        return False
    return True


def _menu_icons(image):
    h = image.shape[0]
    footer = cv2.resize(image[round(.755*h):round(.921*h)],(360,130),
                        interpolation=cv2.INTER_AREA)
    stats = cv2.connectedComponentsWithStats((footer.min(axis=2)>175).astype(np.uint8))[2][1:]
    icons = {i for x,y,w,height,area in stats
             if 39<=w<=56 and 37<=height<=59 and abs(y+height/2-65)<15 and area>=105
             for i in (43,112,180,248,317) if abs(x+w/2-i)<8}
    if len(icons)>=2:
        return True
    # Snow can merge the white rims with the scenery. The inner profile,
    # shield and gear still occupy three distinct aligned positions.
    inner = {i for x,y,w,height,area in stats
             if 21<=w<=35 and 25<=height<=36 and abs(y+height/2-65)<7 and area>=310
             for i in (43,112,317) if abs(x+w/2-i)<6}
    if len(inner)==3:
        return True
    # Bright sand can absorb every rim, and a seasonal mascot can
    # replace the profile. Require both surviving white icons and the
    # three aligned dark discs behind shield, paw and settings.
    if not {112,317}.issubset(inner):
        return False
    dark = (footer.max(axis=2)<155).astype(np.uint8)
    discs = {i for x,y,w,height,area in cv2.connectedComponentsWithStats(dark)[2][1:]
             if 39<=w<=52 and 39<=height<=52 and abs(y+height/2-65)<6
             and .25*w*height<=area<=.72*w*height
             for i in (112,180,317) if abs(x+w/2-i)<6}
    return len(discs)==3


def _tabbed_outline(image):
    """Measure the white rim around a level and its narrower difficulty tab.

    An event banner can replace the title. Sparkles break closed contours
    and scenery can match the rim color, so measure the two horizontal
    edges and check for the inward step on both sides of the tab.
    """
    h,w = image.shape[:2]
    y0 = round(.53*h)
    mask = cv2.inRange(image[y0:round(.86*h)], (155,155,155), (255,255,255))
    rows = np.flatnonzero((mask[:,round(.36*w):round(.64*w)]>0).mean(axis=1)>.9)
    if not len(rows):
        return None
    edges = [int(band[0]) for band in np.split(rows,np.flatnonzero(np.diff(rows)>1)+1)
             if len(band)<=.012*w]
    boxes = []
    for top in edges:
        for bottom in edges:
            span = bottom-top
            if not .175*w<=span<=.215*w:
                continue

            def sides(start,end,left):
                strip = mask[top+round(start*span):top+round(end*span)]
                for center in (left,1-left):
                    band = strip[:,round((center-.016)*w):round((center+.016)*w)]
                    if (band>0).any(axis=1).mean()<.72:
                        return False
                return True

            if sides(.21,.43,.265) and sides(.68,.87,.323):
                boxes.append((round(.263*w),y0+top,round(.474*w),round(.63*span)))
    return boxes[0] if len(boxes)==1 else None


def _home_menu(image):
    if (cv2 is None or not isinstance(image,np.ndarray) or image.ndim!=3
            or image.shape[2]!=3 or image.shape[0]<=image.shape[1] or image.shape[1]<160):
        return False
    return _menu_icons(image)


def home_landmarks(image):
    """Require the menu row plus either the title or a stepped level rim."""
    return _home_menu(image) and (_title_landmarks(image) or _tabbed_outline(image) is not None)


def level_screen_geometry_hint(image):
    """Cheap preflight even when an old crossword identity looks valid."""
    return (isinstance(image,np.ndarray) and image.ndim==3
            and (home_landmarks(image) or bool(_colored_button_outlines(image))
                 or bool(button_outlines(image,fallback=cv2 is None)) or _logo_shape(image)))


def _home_logo(image,cmd):
    if not cmd or not _logo_shape(image):
        return False
    mask,h,_=_logo_mask(image)
    # The O can be a colored sun, absent in the white glyph mask.
    labels={"WORDSCAPES","WRDSCAPES","W0RDSCAPES"}
    # The seasonal badge and background highlights can overlap the wide
    # logo crop. Try the title line alone before the full-height fallback.
    top=round(.16*h)-round(.13*h)
    bottom=round(.213*h)-round(.13*h)
    if _ocr(mask[top:bottom]>0,cmd,psm=7) in labels:
        return True
    return _ocr(mask>0,cmd,psm=7) in labels


def _decorated_button(image, cmd, logo_confirmed):
    """A positive logo and complete label can rescue an obscured outline."""
    if cv2 is None or not logo_confirmed or not cmd:
        return None
    h,w=image.shape[:2]
    x0,x1=round(.20*w),round(.80*w)
    y0,y1=round(.51*h),round(.90*h)
    crop=image[y0:y1,x0:x1]
    mask=(crop.min(axis=2)>195).astype(np.uint8)*255
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    glyphs=[(x,y,bw,bh) for x,y,bw,bh,area in stats[1:]
            if .013*h<=bh<=.040*h and .006*w<=bw<=.09*w and area>=.00005*w*h]
    groups=[]
    for box in sorted(glyphs,key=lambda b:b[1]+b[3]/2):
        cy=box[1]+box[3]/2
        if groups and abs(cy-np.median([b[1]+b[3]/2 for b in groups[-1]]))<=.008*h:
            groups[-1].append(box)
        else:
            groups.append([box])
    matches=[]
    for group in groups:
        if not 6<=len(group)<=12:
            continue
        l=min(b[0] for b in group); r=max(b[0]+b[2] for b in group)
        t=min(b[1] for b in group); b=max(v[1]+v[3] for v in group)
        if not .16*w<=r-l<=.48*w or abs((l+r)/2+x0-w/2)>.075*w:
            continue
        value=_ocr(mask[t:b,l:r]>0,cmd,psm=7)
        match=re.fullmatch(r"LEVEL([1-9]\d{0,5})",value)
        if match:
            matches.append(LevelButton(int(match.group(1)),(int(x0+l),int(y0+t),int(r-l),int(b-t))))
    return matches[0] if len(matches)==1 else None


def _tabbed_label(image, box, cmd):
    """Reject glints and require one full-height glyph per OCR character."""
    x,y,w,h = box
    px,py = round(.08*w),round(.18*h)
    crop = image[y+py:y+h-py,x+px:x+w-px]
    mask = cv2.inRange(crop,(210,210,210),(255,255,255))
    _,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
    tall = stats[:,3] >= .24*h
    tall[0] = False
    # A glint may join adjacent letters. Count a double-width component
    # in the LEVEL prefix as two, never infer extra digits.
    glyphs = sorted(stats[tall],key=lambda box:box[0])
    count = len(glyphs) + sum(int(g[2] > .44*h) for g in glyphs[:4])
    if not 6<=count<=11:
        return None
    ink = tall[labels]
    value = _ocr(ink,cmd,psm=7)
    if len(value)>count:
        # A star attached to a digit can look like an extra character.
        # Clean thin rays only after counting the original glyphs.
        size = max(1,round(.023*h))
        clean = cv2.morphologyEx(ink.astype(np.uint8),cv2.MORPH_OPEN,np.ones((size,size),np.uint8))
        value = _ocr(clean>0,cmd,psm=7)
    match = re.fullmatch(r"LEVEL([1-9]\d{0,5})",value)
    if match and len(value)==count:
        return LevelButton(int(match.group(1)),box)
    return None


def _exclude_detached_rim(mask):
    """Exclude narrow edge fragments separated from the label by a wide gap."""
    height, width = mask.shape
    left, right = 0, width
    for reverse, side in ((False, mask), (True, mask[:, ::-1])):
        columns = np.flatnonzero(side.any(axis=0))
        if not len(columns) or columns[0] != 0:
            continue
        gaps = np.flatnonzero(np.diff(columns) > .7 * height)
        if len(gaps) and columns[gaps[0]] + 1 <= .14 * height:
            cut = int(columns[gaps[0]]) + 1
            if reverse:
                right = width - cut
            else:
                left = cut
    return mask[:, left:right]


def _read_label(image, box, cmd, *, sparkles=False):
    x,y,w,h=box
    px,py=round(w*.08),round(h*.18)
    crop=image[y+py:y+h-py,x+px:x+w-px]
    if not crop.size:
        return None,False,False
    # Preserve text contrast during an entrance fade or a dim transition.
    # Both masks isolate the label; never accept a number alone.
    brightness=crop.min(axis=2)
    masks=[brightness>=195,brightness>=165]
    tight_mask=None
    if sparkles:
        # A resized or dimmed button can have thin antialiased glyphs that
        # disappear at fixed thresholds. Measure contrast within the
        # already isolated dark button, not against the surrounding scene.
        floor=float(np.median(brightness))
        ink=float(np.percentile(brightness,98))
        if floor<=135 and ink-floor>=65:
            threshold=round(floor+.64*(ink-floor))
            if ink<220:
                masks.insert(0,brightness>=threshold)
            else:
                masks.append(brightness>=threshold)
    if sparkles:
        # The rim glitters outside the centered label. On a dark textured
        # interior, the wide crop can join a bright sparkle to a digit
        # (for example 3 becomes 8). Prefer a narrower, higher-contrast
        # label band only if the excluded margins contain no tall glyphs.
        # Preserve the full-width read for long labels and large type.
        inset_x=max(0,round(w*.12)-px)
        inset_y=max(0,round(h*.24)-py)
        ink=brightness>=195
        if inset_x and inset_y:
            band=ink[inset_y:-inset_y]
            sides=max(int(band[:,:inset_x].sum(axis=0).max()),
                      int(band[:,-inset_x:].sum(axis=0).max()))
            top_bottom=max(int(ink[:inset_y,inset_x:-inset_x].sum(axis=1).max()),
                           int(ink[-inset_y:,inset_x:-inset_x].sum(axis=1).max()))
            if sides<.19*h and top_bottom<.12*w:
                tight_mask=band[:,inset_x:-inset_x].copy()
                masks.insert(0,tight_mask)
    if np.median(brightness)>160:
        masks.append(crop.max(axis=2)<=95)
    partial=False
    saw_text=False
    for mask in masks:
        if sparkles and mask is not tight_mask:
            # Animated highlights outside the label often OCR as punctuation.
            # Remove isolated column groups too short to contain a glyph,
            # without trimming the edges of the numeric label.
            columns=np.flatnonzero(mask.any(axis=0))
            starts=np.r_[0,np.flatnonzero(np.diff(columns)>1)+1]
            ends=np.r_[starts[1:],len(columns)]
            for i,j in zip(starts,ends):
                if i>=j:
                    continue
                l,r=int(columns[i]),int(columns[j-1])+1
                if mask[:,l:r].sum(axis=0).max()<.19*h:
                    mask[:,l:r]=False
        if not .012<=float(mask.mean())<=.65:
            continue
        if not sparkles:
            mask = _exclude_detached_rim(mask)
        value=_ocr(mask,cmd,psm=7)
        # A detached glint may be read as terminal punctuation. Only
        # trim non-alphanumeric marks; never repair a missing/uncertain
        # letter or digit. Fresh-frame verification is still mandatory.
        if sparkles:
            value=value.strip(".,|_'")
        saw_text |= bool(value)
        match=re.fullmatch(r"LEVEL([1-9]\d{0,5})",value)
        if match:
            return int(match.group(1)),True,True
        partial |= (value.startswith("LEVE") or
                    bool(re.fullmatch(r"LE[A-Z£]{1,3}[0-9]{1,6}",value)))
    return None,partial,saw_text


@trace_navigation("LEVEL button")
def probe_level_screen(image, *, tesseract_cmd=None):
    """Separate a verified button from a real but temporarily unreadable home."""
    if not isinstance(image,np.ndarray) or image.ndim!=3:
        return LevelScreenProbe()
    colored=_colored_button_outlines(image)
    cmd=resolve_tesseract_cmd(tesseract_cmd,required=False)
    if cmd is None:
        return LevelScreenProbe()
    if not colored and _home_menu(image):
        tab = _tabbed_outline(image)
        if tab is not None:
            return LevelScreenProbe(_tabbed_label(image,tab,cmd),True)
    matches=[]; partial=False; saw_text=False
    for box in colored:
        level,seen,readable=_read_label(image,box,cmd,sparkles=True)
        partial |= seen
        saw_text |= readable
        if level is not None:
            matches.append(LevelButton(level,box))
    if len(matches)==1:
        return LevelScreenProbe(matches[0],True)
    if len(matches)>1:
        return LevelScreenProbe(waiting_for_label=True)
    boxes=button_outlines(image)
    for box in boxes:
        level,seen,readable=_read_label(image,box,cmd)
        partial |= seen
        saw_text |= readable
        if level is not None:
            matches.append(LevelButton(level,box))
    if len(matches)==1:
        return LevelScreenProbe(matches[0],True)
    if len(matches)>1:
        return LevelScreenProbe(waiting_for_label=True)
    logo_confirmed=home_landmarks(image) or _home_logo(image,cmd)
    decorated=_decorated_button(image,cmd,logo_confirmed)
    # A centered outlined control whose label has not rendered yet is a
    # navigation candidate, never permission to tap. A readable unrelated
    # control is not a home button and should go to normal popup routing.
    return LevelScreenProbe(decorated, bool(decorated or partial or logo_confirmed
                                            or ((boxes or colored) and not saw_text)))


def detect_level_button(image: np.ndarray, *, tesseract_cmd: str | None = None,
                        return_probe=False) -> LevelButton | LevelScreenProbe | None:
    probe=probe_level_screen(image,tesseract_cmd=tesseract_cmd)
    return probe if return_probe else probe.button
