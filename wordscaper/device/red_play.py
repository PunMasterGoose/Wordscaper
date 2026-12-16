"""Play crimson event crossword slots with independent visual verification."""
from dataclasses import dataclass,field
import time
import numpy as np
from wordscaper.vision.red_crossword import red_layout, red_candidates, red_filled
from wordscaper.vision.wheel import detect_wheel_letters, valid_wheel_ring


@dataclass
class RedPlayState:
    attempts: dict = field(default_factory=dict)
    identity: tuple | None = None
    wheel: list = field(default_factory=list)
    reference: object = None
    last_signature: tuple | None = None
    cached_candidates: list = field(default_factory=list)

    def reset(self):
        self.attempts.clear()
        self.identity=None
        self.wheel=[]
        self.reference=None
        self.last_signature=None
        self.cached_candidates=[]

    def observe(self,layout,letters):
        identity=(letters,tuple(sorted((t.center,t.width) for t in layout.tiles.values())))
        if self.identity is not None:
            old_letters,old_tiles=self.identity
            new_tiles=identity[1]
            overlap=sum(any(abs(x-a)<=5 and abs(y-b)<=5 and abs(s-r)<=5
                            for (a,b),r in old_tiles) for (x,y),s in new_tiles)
            same=(old_letters==letters and overlap>=.70*max(len(old_tiles),len(new_tiles)))
            if not same:
                self.reset()
        self.identity=identity


def play_red_crossword(native,frame,layout,state,*,guard,tesseract_cmd,
                       to_bgr,same_surface,build_path,lexicon,entries,wheel_cache=None):
    """One constrained word per call; a changed red face is the success signal."""
    if all(t.filled for t in layout.tiles.values()):
        return False,frame
    image=to_bgr(frame)
    wheel=state.wheel if state.reference is not None and same_surface(
        state.reference,image,state.wheel,None) else detect_wheel_letters(
        image,tesseract_cmd=tesseract_cmd,cache=wheel_cache,require_ring=True)
    if not valid_wheel_ring([g.center for g in wheel],image.shape):
        return False,frame
    letters="".join(sorted(g.letter for g in wheel))
    state.observe(layout,letters)
    state.wheel,state.reference=list(wheel),image
    # Cache OCR/candidate ranking on unchanged physical tile glyphs, ignoring
    # the animated canyon background outside the tiles.
    tiles=sorted(layout.tiles.values(),key=lambda t:t.cell)
    shape=tuple((t.cell,t.filled) for t in tiles)
    patches=np.stack([np.asarray(frame.crop((
        t.center[0]-round(t.width*.32),t.center[1]-round(t.height*.32),
        t.center[0]+round(t.width*.32),t.center[1]+round(t.height*.32)
        )).convert("L").resize((18,18)),dtype=np.int16) for t in tiles])
    previous=state.last_signature
    if previous is None or previous[0]!=shape or np.mean(np.abs(previous[1]-patches))>5:
        state.cached_candidates=red_candidates(frame,layout,wheel,lexicon,entries,tesseract_cmd)
        state.last_signature=(shape,patches)
    for candidate in state.cached_candidates:
        key=(candidate.word,candidate.pattern,tuple(t.cell for t in candidate.blanks))
        if state.attempts.get(key,0)>=2:
            continue
        guard()
        fresh=native.capture()
        if not same_surface(image,to_bgr(fresh),wheel,None):
            return False,fresh
        # Verify the actual crimson grid is still present; don't swipe behind
        # a dialog or after a transition. No fixed screen coordinates are used.
        current=red_layout(fresh,tesseract_cmd=tesseract_cmd)
        if current is None or not all(any(not q.filled and
                max(abs(a-b) for a,b in zip(t.center,q.center))<=5
                for q in current.tiles.values()) for t in candidate.blanks):
            return False,fresh
        state.attempts[key]=state.attempts.get(key,0)+1
        print(f"Red crossword: {candidate.pattern} -> {candidate.word}.",flush=True)
        native.swipe_points(fresh,build_path(candidate.word,wheel),guard=guard)
        deadline=time.monotonic()+1.6
        latest=fresh
        previous=False
        while time.monotonic()<deadline:
            guard()
            next_frame=native.capture_fresh(latest,timeout=.25)
            if next_frame is None:
                continue
            latest=next_frame
            filled=all(red_filled(latest,t) for t in candidate.blanks)
            if filled and previous:
                print(f"Red crossword confirmed {candidate.word}.",flush=True)
                return True,latest
            previous=filled
        print(f"Red crossword: {candidate.word} not visually confirmed; rescanning.",flush=True)
        return False,latest
    print("Red crossword: no new constrained candidate; waiting for a changed board.",flush=True)
    return False,frame
