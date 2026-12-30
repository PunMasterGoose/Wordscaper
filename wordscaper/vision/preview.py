"""Read the centered selection above the wheel without launching Tesseract."""
from collections import Counter
import cv2
import numpy as np
from wordscaper.vision.red_crossword import _glyph_image, _wheel_templates, _yellow


def _letter(ink, templates):
    glyph = _glyph_image(ink)
    if glyph is None:
        return None
    scores = {}
    for label, template in templates:
        score = np.count_nonzero(glyph & template) / max(1, np.count_nonzero(glyph | template))
        scores[label] = max(score, scores.get(label, 0))
    ranked = sorted(scores, key=scores.get, reverse=True)
    if not ranked or scores[ranked[0]] < .76:
        return None
    if len(ranked) > 1 and scores[ranked[0]] - scores[ranked[1]] < .12:
        return None
    return ranked[0]


def _ordered_strokes(components, row):
    """Check horizontal reading order wherever two glyphs share a scanline.

    A lower stroke can extend below the next letter's upper stroke. There
    is no universal limit on how much the bounding rectangles may overlap.
    """
    for left, right in zip(row,row[1:]):
        x,y,w,h,label = left
        u,v,b,k,other = right
        if u-x-w > .78*min(h,k):
            return False
        if x+w <= u:
            continue
        top, bottom = max(y,v), min(y+h,v+k)
        if top >= bottom:
            return False
        strip = components[top:bottom,x:max(x+w,u+b)]
        a, z = strip==label, strip==other
        shared = a.any(axis=1) & z.any(axis=1)
        if not shared.any():
            return False
        last_left = strip.shape[1]-1-a[:,::-1].argmax(axis=1)
        first_right = z.argmax(axis=1)
        if (last_left[shared] >= first_right[shared]).any():
            return False
    return True


class SelectionPreview:
    def __init__(self, before, wheel, target):
        self.target = target.upper()
        self.available = Counter(g.letter.upper() for g in wheel)
        self.templates = _wheel_templates(before, wheel)
        self.size = w,h = before.size
        self.box = (round(.14*w), round(.49*h), round(.86*w), round(.64*h))
        self.baseline = self.crop(before)
        self.history = []

    def crop(self, image):
        return np.asarray(image.crop(self.box).convert("RGB"))

    def read(self, image):
        if image.size != self.size or set(self.available) != {k for k,_ in self.templates}:
            return None
        crop = self.crop(image)
        w = self.size[0]
        changed = cv2.inRange(cv2.absdiff(crop,self.baseline), (0,0,0), (42,42,42)) == 0
        results = set()
        # Star Rush uses dark blue text on a lemon-yellow selection bubble.
        # The earlier white/black ranges exclude those glyphs completely.
        # Restrict blue components to an independently yellow surround so
        # blue scenery and the coin bar cannot masquerade as selection text.
        yellow=_yellow(crop)
        r,g,b=np.moveaxis(crop.astype(np.int16),2,0)
        blue=((r<=65)&(g<=95)&(b>=95)&(b-g>=55)&(b-r>=55)).astype(np.uint8)*255
        masks=((cv2.inRange(crop,(185,185,185),(255,255,255)),False),
               (cv2.inRange(crop,(0,0,0),(79,79,79)),False),(blue,True))
        # A preview can fade while the game is animating. Keep the normal
        # masks first, then try lighter ink and a brighter cut for glints.
        for mask,needs_yellow in (*masks,
                (cv2.inRange(crop,(150,150,150),(255,255,255)),False),
                (cv2.inRange(crop,(218,218,218),(255,255,255)),False)):
            _, components, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            boxes = [(int(x),int(y),int(b),int(h),index) for index,(x,y,b,h,area) in enumerate(stats[1:],1)
                     if .032*w <= h <= .105*w and .055*h <= b <= 1.45*h
                     and area >= .055*h*h]
            for x,y,b,h,_ in boxes:
                row = sorted(q for q in boxes if abs(q[1]-y) <= .18*h and abs(q[3]-h) <= .2*h)
                if not 2 <= len(row) <= sum(self.available.values()) or row[0][0] != x:
                    continue
                right = row[-1][0]+row[-1][2]
                if abs((x+right)/2 - crop.shape[1]/2) > .04*w:
                    continue
                if not _ordered_strokes(components,row):
                    continue
                letters = []
                for i,j,bw,bh,index in row:
                    if needs_yellow:
                        margin=max(3,round(.20*bh))
                        surround=yellow[max(0,j-margin):j+bh+margin,
                                        max(0,i-margin):i+bw+margin]
                        if not surround.size or surround.mean()<.25:
                            break
                    ink = components[j:j+bh,i:i+bw] == index
                    if changed[j:j+bh,i:i+bw][ink].mean() < .55:
                        break
                    label = _letter(ink, self.templates)
                    if not label:
                        break
                    letters.append(label)
                if len(letters) == len(row) and not Counter(letters)-self.available:
                    results.add("".join(letters))
        return results.pop() if len(results)==1 else None

    def observe(self, image):
        self.history.append(self.read(image))

    def verdict(self):
        if self.history and self.history[-1] == self.target:
            return 'match'
        # A short prefix often means USB video lag. Never penalize one frame.
        if len(self.history) >= 2:
            a,b = self.history[-2:]
            if a and a == b and not self.target.startswith(a):
                return 'mismatch'
        return 'unknown'


class WordDropPreview(SelectionPreview):
    """Read the centered row of pale bubbles independently of the target."""

    def read(self, image):
        if image.size != self.size or set(self.available) != {k for k,_ in self.templates}:
            return None
        w = self.size[0]
        # Ignore the falling pieces above and the selected wheel below.
        height = round(.155*w)
        crop = self.crop(image)[:height]
        changed = cv2.inRange(cv2.absdiff(crop,self.baseline[:height]),(0,0,0),(42,42,42)) == 0
        peak = crop.max(axis=2)
        pale = crop.min(axis=2)>150
        margin = max(2,round(.008*w))
        results = set()
        # The brown lettering is brighter than the standard black ink.
        # Antialiasing changes the stroke edges as the bubble settles.
        for threshold in (110,120,130):
            _,components,stats,_ = cv2.connectedComponentsWithStats(
                (peak<threshold).astype(np.uint8),connectivity=8)
            row = []
            for index,(x,y,b,h,area) in enumerate(stats[1:],1):
                if not (.033*w<=h<=.051*w and .07*h<=b<=1.35*h and area>=.055*h*h):
                    continue
                patch = pale[max(0,y-margin):y+h+margin,max(0,x-margin):x+b+margin]
                if patch.mean()<.32:
                    continue
                row.append((x+b/2,y+h/2,x,y,b,h,index))
            row.sort()
            if not 2<=len(row)<=sum(self.available.values()):
                continue
            if abs(row[0][0]+row[-1][0]-crop.shape[1])>.025*w:
                continue
            if any(not .055*w<=q[0]-p[0]<=.078*w or abs(p[1]-q[1])>.008*w
                   for p,q in zip(row,row[1:])):
                continue
            letters = []
            for _,_,x,y,b,h,index in row:
                ink = components[y:y+h,x:x+b]==index
                # Brown strokes can land on equally dark scenery. Require
                # fresh evidence in the letter or the enclosing pale disc.
                region = np.s_[max(0,y-margin):y+h+margin,max(0,x-margin):x+b+margin]
                if (changed[y:y+h,x:x+b][ink].mean()<.55 and
                        changed[region][pale[region]].mean()<.65):
                    break
                label = _letter(ink,self.templates)
                if not label:
                    break
                letters.append(label)
            if len(letters)==len(row) and not Counter(letters)-self.available:
                results.add("".join(letters))
        return results.pop() if len(results)==1 else None
