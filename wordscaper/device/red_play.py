"""Play event crosswords with independent crimson-tile verification."""
from dataclasses import dataclass,field
import time
import numpy as np
from wordscaper.vision.red_crossword import red_layout, scan_red_candidates, red_filled
from wordscaper.vision.wheel import detect_wheel_letters, valid_wheel_ring


@dataclass
class RedPlayState:
    attempts: dict = field(default_factory=dict)
    confirmed: set = field(default_factory=set)
    identity: tuple | None = None
    wheel: list = field(default_factory=list)
    reference: object = None
    last_signature: tuple | None = None
    scan: object = None
    rechecked: bool = False
    exhaustion_logged: bool = False

    def reset(self):
        self.attempts.clear()
        self.confirmed.clear()
        self.identity=None
        self.wheel=[]
        self.reference=None
        self.last_signature=None
        self.scan=None
        self.rechecked=False
        self.exhaustion_logged=False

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

    def diagnostics(self):
        return {
            "wheel":"".join(sorted(g.letter for g in self.wheel)),
            "patterns":list(self.scan.patterns) if self.scan else [],
            "primary":[c.word for c in self.scan.primary] if self.scan else [],
            "recovery":[c.word for c in self.scan.recovery] if self.scan else [],
            "attempts":dict(self.attempts),
            "confirmed":sorted(self.confirmed),
            "independent_wheel_recheck":self.rechecked,
        }


def _signature(frame,layout):
    tiles=sorted(layout.tiles.values(),key=lambda t:t.cell)
    shape=tuple((t.cell,t.filled) for t in tiles)
    patches=np.stack([np.asarray(frame.crop((
        t.center[0]-round(t.width*.32),t.center[1]-round(t.height*.32),
        t.center[0]+round(t.width*.32),t.center[1]+round(t.height*.32)
        )).convert("L").resize((18,18)),dtype=np.int16) for t in tiles])
    return shape,patches


def _pending(state):
    if state.scan is None:
        return []
    # Complete the first pass before repeating any word; a legal fallback
    # can make progress even when the fixture's OCR pattern was incorrect.
    choices=state.scan.primary+state.scan.recovery
    return sorted((c for c in choices if c.word not in state.confirmed
                   and state.attempts.get(c.word,0)<(1 if c.recovery else 2)),
                  key=lambda c:(state.attempts.get(c.word,0),c.recovery))


def _wheel_order(wheel):
    return tuple((g.letter,round(g.center[0]/8),round(g.center[1]/8)) for g in
                 sorted(wheel,key=lambda g:(round(g.center[1]/8),round(g.center[0]/8))))


def play_red_crossword(native,frame,layout,state,*,guard,tesseract_cmd,
                       to_bgr,same_surface,build_path,lexicon,entries,wheel_cache=None):
    """Try constrained or catalog/dictionary recovery words, verify real progress."""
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
    if state.wheel and _wheel_order(wheel)!=_wheel_order(state.wheel):
        state.last_signature=None
    state.wheel,state.reference=list(wheel),image
    # Cache OCR/candidate ranking while physical tiles and glyphs are stable.
    shape,patches=_signature(frame,layout)
    previous=state.last_signature
    if previous is None or previous[0]!=shape or np.mean(np.abs(previous[1]-patches))>5:
        state.scan=scan_red_candidates(frame,layout,wheel,lexicon,entries,tesseract_cmd)
        state.last_signature=(shape,patches)
        state.exhaustion_logged=False
        print(f"Red crossword scan: wheel {letters}; "
              f"slots {', '.join(state.scan.patterns) or 'unreadable'}; "
              f"{len(state.scan.primary)} candidates, {len(state.scan.recovery)} recovery.",flush=True)
    pending=_pending(state)
    if not pending and not state.rechecked:
        # A stalled screen needs independent evidence, not another cached OCR
        # pass. Re-read the wheel once, even when the screenshot is unchanged.
        state.rechecked=True
        guard()
        fresh=native.capture()
        current=red_layout(fresh,tesseract_cmd=tesseract_cmd)
        if current is None or not same_surface(image,to_bgr(fresh),wheel,None):
            return False,fresh
        revised=detect_wheel_letters(to_bgr(fresh),tesseract_cmd=tesseract_cmd,
                                     force_individual=True,require_ring=True)
        if valid_wheel_ring([g.center for g in revised],image.shape):
            revised_letters="".join(sorted(g.letter for g in revised))
            if _wheel_order(revised)!=_wheel_order(wheel):
                print(f"Red crossword: independent wheel reread {letters} -> {revised_letters}.",flush=True)
                state.observe(current,revised_letters)
                state.rechecked=True
                state.wheel,state.reference=list(revised),to_bgr(fresh)
                state.scan=None
                state.last_signature=None
                return False,fresh
        # A new tile observation can recover a transient OCR miss without
        # clearing the per-board word attempt history.
        state.scan=scan_red_candidates(fresh,current,wheel,lexicon,entries,tesseract_cmd)
        pending=_pending(state)
    if not pending:
        if not state.exhaustion_logged:
            print("Red crossword: candidate recovery exhausted on this board; "
                  "waiting for a real screen change (see red_crossword_wait.json).",flush=True)
            state.exhaustion_logged=True
        return False,frame
    candidate=pending[0]
    guard()
    fresh=native.capture()
    if not same_surface(image,to_bgr(fresh),wheel,None):
        return False,fresh
    # Verify the actual grid is still present and its physical cells haven't
    # changed. Recovery is never allowed behind a dialog or on scenery.
    current=red_layout(fresh,tesseract_cmd=tesseract_cmd)
    if current is None:
        return False,fresh
    original_blanks=[t for t in layout.tiles.values() if not t.filled]
    blanks=[t for t in original_blanks if not red_filled(fresh,t) and any(not q.filled and
              max(abs(a-b) for a,b in zip(t.center,q.center))<=5
              for q in current.tiles.values())]
    if len(blanks)!=len(original_blanks):
        return False,fresh
    if not all(any(max(abs(a-b) for a,b in zip(t.center,q.center))<=5
                   for q in blanks) for t in candidate.blanks):
        return False,fresh
    state.attempts[candidate.word]=state.attempts.get(candidate.word,0)+1
    print(f"Red crossword{' recovery' if candidate.recovery else ''}: "
          f"{candidate.pattern} -> {candidate.word}.",flush=True)
    native.swipe_points(fresh,build_path(candidate.word,wheel),guard=guard)
    deadline=time.monotonic()+1.6
    latest=fresh
    previous=set()
    while time.monotonic()<deadline:
        guard()
        next_frame=native.capture_fresh(latest,timeout=.25)
        if next_frame is None:
            continue
        latest=next_frame
        # A word may fill a different slot than OCR predicted. Only accept
        # stable new crimson faces at previously pale physical tile centers.
        changed={t.center for t in blanks if red_filled(latest,t)}
        if changed & previous:
            state.confirmed.add(candidate.word)
            state.last_signature=None
            state.rechecked=False
            print(f"Red crossword confirmed {candidate.word}; "
                  f"{len(changed & previous)} newly red tiles.",flush=True)
            return True,latest
        previous=changed
    print(f"Red crossword: {candidate.word} not visually confirmed; rescanning.",flush=True)
    return False,latest
