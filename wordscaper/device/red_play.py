"""Play event crosswords with independent crimson-tile verification."""
from collections import Counter
from dataclasses import dataclass,field,replace
import time
import numpy as np
from wordscaper.device.native_ios import PreviewCheck
from wordscaper.device.catalog_paths import CatalogPaths
from wordscaper.device.reliability import unique_missing, save_verified
from wordscaper.vision.red_crossword import RedCandidate, calibrated_fills, unfamiliar_catalog_layout
from wordscaper.vision.red_crossword import red_layout, scan_red_candidates, red_filled_centers, refresh_red_layout, red_numbered_level, numbered_header_matches, amber_board, dark_board, numbered_palette, violet_surface, infer_numbered_level, observed_completed_words, catalog_light_layout, infer_light_catalog_level, unfamiliar_word_fills, stable_unfamiliar_fills, shared_numbered_catalog
from wordscaper.vision.wheel import detect_wheel_letters, valid_wheel_ring
from wordscaper.solver.answer_bank import entries_for_level, entries_for_wheel, wheel_key


@dataclass
class RedPlayState:
    attempts: dict = field(default_factory=dict)
    confirmed: set = field(default_factory=set)
    observed_completed: set = field(default_factory=set)
    identity: tuple | None = None
    wheel: list = field(default_factory=list)
    reference: object = None
    last_signature: tuple | None = None
    scan: object = None
    rechecked: bool = False
    exhaustion_logged: bool = False
    layout: object = None
    last_candidate_sent: bool = False
    clean_streak: int = 0
    board_advanced: bool = False
    wait_reason: str | None = None
    letter_cache: dict = field(default_factory=dict,repr=False)
    level: int | None = None
    level_checked: bool = False
    heading_reference: object = None
    require_level: bool = False
    bank_log: tuple | None = None
    bank_stall_scans: int = 0
    idle_scans: int = 0
    input_recovery: int = 0
    paths: CatalogPaths = field(default_factory=CatalogPaths, repr=False)

    # A contradictory, independently re-read crossing may reopen a word
    # once. Keep this separate from attempts across the current board.
    reopened: set = field(default_factory=set)
    session: object = None
    supplemental_path: object = None

    def wait(self, frame, reason):
        if self.wait_reason != reason:
            print(f"Red crossword waiting: {reason}.", flush=True)
        self.wait_reason = reason
        return False, frame

    def reset(self):
        self.wait_reason = None
        self.level=None
        self.level_checked=False
        self.heading_reference=None
        self.require_level=False
        self.bank_log=None
        self.bank_stall_scans=0
        self.idle_scans=0
        self.input_recovery=0
        self.board_advanced=False
        self.clean_streak=0
        self.paths = CatalogPaths()
        self.attempts.clear()
        self.letter_cache.clear()
        self.confirmed.clear()
        self.reopened.clear()
        self.observed_completed.clear()
        self.identity=None
        self.wheel=[]
        self.reference=None
        self.last_signature=None
        self.scan=None
        self.rechecked=False
        self.exhaustion_logged=False
        self.layout=None
        self.last_candidate_sent=False

    def catalog_shape_verified(self):
        return bool(self.layout is not None and self.scan is not None
                    and self.scan.bank_status=="matched" and self.scan.bank_answers
                    and Counter(s.length for s in self.layout.slots)==
                        Counter(map(len,self.scan.bank_answers)))

    def retain_verified(self,frame,image,same_surface):
        """Recheck fixed geometry without carrying a stale wheel onto another level."""
        if (not self.catalog_shape_verified() or self.level is None
                or self.scan.level != self.level or self.reference is None
                or (self.heading_reference is not None
                    and not numbered_header_matches(self.heading_reference,frame))):
            return False
        tracked = self.stabilize(frame,None,image,same_surface)
        if tracked is None:
            return False
        self.reference = image
        self.idle_scans = 0
        return True

    def stabilize(self,frame,detected,image,same_surface):
        if self.layout is not None and self.reference is not None and same_surface(
                self.reference,image,self.wheel,None):
            # A catalog-matched shape must not grow phantom slots when
            # scenery or animations become new color seeds. Keep its
            # independently measured topology while live faces agree.
            locked=self.catalog_shape_verified()
            tracked,_=refresh_red_layout(frame,self.layout,None if locked else detected)
            if tracked is not None:
                # Early scans can lock onto scenery. The incremental tracker
                # only adds cells, so a phantom slot can otherwise live forever.
                # After a blocked preflight, prefer an independently measured
                # grid if it preserves the real red crossings. Swipe preflight
                # still rechecks wheel and target faces on a separate capture.
                if (not locked and detected is not None and (self.wait_reason or
                        all(t.filled for t in tracked.tiles.values()))
                        and any(not t.filled for t in detected.tiles.values())):
                    old = [t for t in tracked.tiles.values() if t.filled]
                    new = [t for t in detected.tiles.values() if t.filled]
                    overlap = sum(any(max(abs(x-a), abs(y-b)) <= 6
                                      for a,b in (t.center for t in new))
                                  for x,y in (t.center for t in old))
                    if overlap >= max(3, .8*len(old)):
                        tracked = detected
                        self.last_signature = None
                        self.wait_reason = None
                        print("Red crossword: rebuilt grid from visible crossings.", flush=True)
                old_filled=[t.center for t in self.layout.tiles.values() if t.filled]
                if any(t.filled and not any(max(abs(t.center[0]-x),abs(t.center[1]-y))<=6
                                          for x,y in old_filled)
                       for t in tracked.tiles.values()):
                    self.bank_stall_scans=0
                self.layout=tracked
                return tracked
        return detected

    def observe(self,layout,letters):
        identity=(letters,tuple(sorted((t.center,t.width) for t in layout.tiles.values())))
        if self.identity is not None:
            old_letters,old_tiles=self.identity
            new_tiles=identity[1]
            overlap=sum(any(abs(x-a)<=5 and abs(y-b)<=5 and abs(s-r)<=5
                            for (a,b),r in old_tiles) for (x,y),s in new_tiles)
            same=(old_letters==letters and overlap>=.70*max(len(old_tiles),len(new_tiles)))
            if self.layout is layout and old_letters==letters:
                # stabilize() already proved the retained topology on fresh pixels.
                same=True
            if self.layout is not None and self.layout is not layout:
                if any(t.filled and any(not q.filled and
                        max(abs(a-b) for a,b in zip(t.center,q.center))<=5
                        for q in layout.tiles.values()) for t in self.layout.tiles.values()):
                    same=False
            if not same:
                self.reset()
        self.identity=identity
        self.layout=layout

    def diagnostics(self):
        return {
            "level":self.level,
            "answer_bank_status":self.scan.bank_status if self.scan else None,
            "possible_bank_levels":list(self.scan.bank_levels) if self.scan else [],
            "bank_answers":list(self.scan.bank_answers) if self.scan else [],
            "already_filled_words":list(self.scan.completed) if self.scan else [],
            "wheel":"".join(sorted(g.letter for g in self.wheel)),
            "wait_reason": self.wait_reason,
            "patterns":list(self.scan.patterns) if self.scan else [],
            "primary":[c.word for c in self.scan.primary] if self.scan else [],
            "recovery":[c.word for c in self.scan.recovery] if self.scan else [],
            "attempts":dict(self.attempts),
            "confirmed":sorted(self.confirmed),
            "observed_completed":sorted(self.observed_completed),
            "independent_wheel_recheck":self.rechecked,
            "retained_tiles":len(self.layout.tiles) if self.layout is not None else 0,
            "bank_stall_scans":self.bank_stall_scans,
            "idle_scans":self.idle_scans,
            "input_recovery":self.input_recovery,
        }


def catalog_light_bootstrap(frame,entries,read_wheel,image_shape,*,boxes=None,level_hint=None):
    """Recover an empty translucent numbered board before trusting its palette.

    Geometry is measured first; no wheel OCR on plain scenery. The live
    ring, exact wheel and full slot-length multiset must independently
    resolve a level. A known opening number narrows, but never bypasses,
    the check. No dictionary candidates are generated here.
    """
    layout=catalog_light_layout(frame,boxes)
    if layout is None or any(t.filled for t in layout.tiles.values()):
        return None
    wheel=read_wheel()
    if not valid_wheel_ring([g.center for g in wheel],image_shape):
        return None
    letters="".join(sorted(g.letter.upper() for g in wheel))
    level=infer_light_catalog_level(entries,letters,layout,level_hint)
    if level is None:
        return None
    return layout,level,wheel


def recover_colored_catalog(frame, entries, read_wheel, image_shape, level_hint=None, cmd=None):
    """No color assumption: demand exact geometry, ring and readable bank ink."""
    layout = unfamiliar_catalog_layout(frame)
    if layout is None:
        return None
    wheel = read_wheel()
    if not valid_wheel_ring([g.center for g in wheel], image_shape):
        return None
    letters = "".join(sorted(g.letter.upper() for g in wheel))
    rows = entries_for_level(entries,level_hint) if level_hint is not None else entries
    level = infer_numbered_level(rows, letters, layout)
    if level is None:
        return None
    completed = observed_completed_words(frame,layout,wheel,cmd,{})
    if not completed or infer_numbered_level(rows,letters,layout,completed) != level:
        return None
    return layout,level,wheel


def _read_new_word(frame, layout, wheel, changes, word, cmd):
    """Only the slot that just changed may replace a missing gesture preview."""
    slots = [slot for slot in layout.slots if slot.length == len(word)
             and {layout.tiles[c].center for c in slot.cells if not layout.tiles[c].filled}
                 == set(changes)]
    if len(slots) != 1:
        return False
    tiles = {c:replace(t,filled=True,fill_rgb=changes[t.center]) if t.center in changes else t
             for c,t in layout.tiles.items()}
    proof = replace(layout,tiles=tiles,slots=slots)
    return word in observed_completed_words(frame,proof,wheel,cmd,{})


def catalog_resume_snapshot(state):
    """Keep only previously matched level identity, never an attempted word."""
    if (state.level is None or state.scan is None or state.scan.bank_status!="matched"
            or state.reference is None or state.layout is None or not state.wheel):
        return None
    return state.level,state.reference,tuple(state.wheel),state.layout


def catalog_resume_hint(snapshot,frame,image,same_surface):
    if snapshot is None:
        return None
    level,reference,wheel,layout=snapshot
    if (same_surface(reference,image,wheel,None)
            and refresh_red_layout(frame,layout)[0] is not None):
        return level
    return None


def _signature(frame,layout):
    tiles=sorted(layout.tiles.values(),key=lambda t:t.cell)
    # Cached candidates carry physical centers. Invalidate them when a
    # new lattice maps the same row and column to a different location.
    shape=tuple((t.cell,t.filled,t.center,t.width,t.height) for t in tiles)
    patches=np.stack([np.asarray(frame.crop((
        t.center[0]-round(t.width*.32),t.center[1]-round(t.height*.32),
        t.center[0]+round(t.width*.32),t.center[1]+round(t.height*.32)
        )).convert("L").resize((18,18)),dtype=np.int16) for t in tiles])
    return shape,patches


def _endgame_retry(state):
    """Use fresh crossing evidence only on a numbered, exact-wheel board."""
    scan = state.scan
    if (scan is None or state.level is None or scan.level != state.level
            or scan.bank_status != "matched" or not 1 <= len(scan.patterns) <= 3
            or not state.wheel or wheel_key("".join(g.letter for g in state.wheel)) != scan.letters):
        return []
    for choice in scan.primary:
        word, pattern = choice.word, choice.pattern
        if (choice.recovery or not choice.blanks or word in state.reopened
                or word in scan.completed or word not in scan.bank_answers
                or state.attempts.get(word,0) >= 3 or "_" not in pattern
                or sum(c.isalpha() for c in pattern) < 2):
            continue
        matches = {w for w in scan.bank_answers if len(w) == len(pattern)
                   and all(c == "_" or c == letter for c,letter in zip(pattern,w))}
        if matches == {word}:
            return [choice]
    return []


def _record(state):
    scan = state.scan
    if state.session and scan and scan.bank_status == "matched" and scan.level == state.level:
        record = state.session.board(state.level, scan.letters, scan.bank_answers)
        if record:
            record.restore(state.attempts, state.confirmed)
            state.reopened.update(record.reopened)
            if state.catalog_shape_verified():
                record.colors.update(t.fill_rgb for t in state.layout.tiles.values()
                                     if t.filled and t.fill_rgb is not None)
                control = getattr(state.session,"supervisor",None)
                if control and state.wheel and control.bind(state.level,state.wheel,record):
                    from .supervisor import Phase
                    if control.phase != Phase.CROSS:
                        control.enter(Phase.CROSS)
                    signature = tuple((t.center,t.filled,t.letter,t.fill_rgb)
                                      for t in state.layout.tiles.values())
                    if signature != getattr(record,"last_layout",None):
                        record.last_layout = signature
                        control.log("layout",dict(grid=state.layout.to_dict(),
                                                  palette=sorted(record.colors),
                                                  words=record.snapshot()))
            return record


def _missing_candidate(state, record, lexicon):
    # Only after independent wheel OCR and bank exhaustion. One trial per
    # puzzle, with one known physical slot and no compatible catalog answer.
    scan = state.scan
    if (not record or record.trials or len(scan.patterns) != 1
            or len(scan.open_tiles) != 1 or not scan.open_tiles[0]):
        return None
    pattern = scan.patterns[0]
    if any(len(w)==len(pattern) and all(a=="_" or a==b for a,b in zip(pattern,w))
           for w in scan.bank_answers):
        return None
    word = unique_missing(lexicon, scan.letters, pattern, set(scan.completed))
    if word and word not in state.attempts:
        return RedCandidate(word, scan.open_tiles[0], pattern)


def _pending(state):
    if state.scan is None:
        return []
    # Prefer a bounded retry that fits two or more crossings over
    # speculative one-letter conflicts, after fresh direct candidates.
    choices=state.scan.primary+state.scan.recovery
    def rank(c):
        # Trust strong slot or catalog matches; a full-wheel recovery
        # precedes weak short-word guesses and one-letter-mismatch words.
        bucket=0 if c.preferred and not c.recovery else (
            1 if c.pattern=="full-wheel" else (2 if not c.recovery else 4))
        attempts = state.attempts.get(c.word,0)
        if attempts and not c.recovery and sum(ch.isalpha() for ch in c.pattern) >= 2:
            return 0, 3
        return attempts,bucket
    finished=state.confirmed | state.observed_completed
    normal=sorted((c for c in choices if c.word not in finished
                   and state.attempts.get(c.word,0)<(1 if c.recovery else 2)),
                  key=rank)
    if state.session and state.scan.bank_status == "matched":
        # No uncertain retry can outrank an untried answer, even when
        # broken geometry puts that answer in the recovery list.
        # A missing glyph in a completed word must not put that answer
        # ahead of a visible crossing. Prefer untried, fitting answers.
        normal.sort(key=lambda c: (state.attempts.get(c.word,0), c.recovery))
    if normal or state.scan.bank_status!="matched":
        return normal
    # Final recovery is ONLY for a catalog word with an actual crossing
    # and a visible unfinished slot. Do not reopen dictionary guesses or
    # repeat every word if a damaged OCR lattice is still present.
    return sorted((c for c in state.scan.primary if c.word in state.scan.bank_answers
                   and c.word not in finished and c.blanks
                   and "_" in c.pattern and any(ch.isalpha() for ch in c.pattern)
                   and state.attempts.get(c.word,0)==2),key=rank)


def _alternate_duplicate_path(word,wheel,points):
    """Rotate equal-letter positions on a final retry; never reuse a glyph."""
    groups={}
    for glyph in wheel:
        groups.setdefault(glyph.letter,[]).append(glyph.center)
    if len(points)!=len(word):
        return points
    changed=list(points)
    for i,(ch,point) in enumerate(zip(word,points)):
        positions=groups.get(ch,[])
        if len(positions)>1 and point in positions:
            changed[i]=positions[(positions.index(point)+1)%len(positions)]
    return changed if len(set(changed))==len(changed) else points


def _wheel_order(wheel):
    return tuple((g.letter,round(g.center[0]/8),round(g.center[1]/8)) for g in
                 sorted(wheel,key=lambda g:(round(g.center[1]/8),round(g.center[0]/8))))


def _read_board_level(state,frame,layout,cmd,level_hint,entries=(),letters=""):
    visible=red_numbered_level(frame,cmd)
    if visible is not None:
        # Prefer the live heading to a predicted/opened number.
        state.level=visible
        state.heading_reference=frame
        state.require_level=True
    elif state.level is None:
        state.require_level=amber_board(frame,layout) or dark_board(frame,layout) or numbered_palette(frame,layout,cmd)
        # An observed opening level plus exact live wheel is stronger than
        # the selected tile palette. Star Rush yellow/orange faces fluctuate
        # and the timer hides the level heading. Preserve catalog identity
        # through that handoff; never select an unrelated same-color event.
        matching=[e for e in entries_for_level(entries,level_hint)
                  if wheel_key(e.get("wheel",""))==letters] if level_hint is not None else []
        if level_hint is not None and (state.require_level or len(matching)==1):
            state.level=level_hint
            state.require_level=True
    state.level_checked=True


def _bank_scan(state,frame,layout,wheel,lexicon,entries,cmd):
    shared=None
    if state.level is None and state.require_level:
        letters="".join(sorted(g.letter for g in wheel))
        shared=shared_numbered_catalog(entries,letters,layout)
        inferred=None if shared else infer_numbered_level(entries,letters,layout)
        method="exact wheel and slot lengths"
        if inferred is None and shared is None and entries_for_wheel(entries,letters):
            completed=observed_completed_words(frame,layout,wheel,cmd,state.letter_cache)
            shared=shared_numbered_catalog(entries,letters,layout,completed)
            inferred=None if shared else infer_numbered_level(entries,letters,layout,completed)
            method="exact wheel, nearby slot shape and observed completed words"
        if inferred is not None:
            state.level=inferred
            print(f"Answer bank: recovered LEVEL {inferred} from {method}.",flush=True)
    options={"shared_catalog":shared} if shared is not None else {}
    scan=scan_red_candidates(frame,layout,wheel,lexicon,entries,cmd,
                             letter_cache=state.letter_cache,level=state.level,
                             require_level=state.require_level,**options)
    if scan.bank_status == "wheel-mismatch" and state.level is not None:
        # A second independent heading reader must agree with both the
        # slot geometry and the catalog wheel before replacing an OCR digit.
        inferred = infer_numbered_level(entries, scan.letters, layout)
        if inferred is not None and inferred != state.level:
            from wordscaper.vision.level import detect_level
            heading = detect_level(np.asarray(frame.convert("RGB"))[:, :, ::-1].copy(), tesseract_cmd=cmd)
            if heading == inferred:
                state.level = inferred
                state.heading_reference = frame
                state.observed_completed.clear()
                scan = scan_red_candidates(frame,layout,wheel,lexicon,entries,cmd,
                    letter_cache=state.letter_cache,level=inferred,require_level=True)
    if scan.bank_status=="matched":
        # The same physically retained board can momentarily lose readable
        # glyphs under a notification. Do not resend words already observed
        # on fully colored slots. Identity reset clears this evidence.
        state.observed_completed.update(set(scan.completed)&set(scan.bank_answers))
    status=(scan.level,scan.letters,scan.bank_status,scan.bank_answers,scan.bank_levels)
    if status!=state.bank_log:
        if scan.bank_status=="matched":
            label=(f"LEVEL unknown (identical catalog: {', '.join(map(str,scan.bank_levels))})"
                   if scan.bank_levels else f"LEVEL {scan.level}")
            print(f"Answer bank: {label} | wheel {scan.letters} | "
                  f"{len(scan.bank_answers)} audited/catalog words. BANK ONLY: "
                  f"{', '.join(scan.bank_answers)}.",flush=True)
        elif scan.bank_status in {"wheel-mismatch","ambiguous-level","unreadable-level"}:
            print(f"Answer bank: LEVEL {scan.level or '?'} | {scan.bank_status}; "
                  "rechecking without dictionary guesses.",flush=True)
        elif scan.bank_status=="level-not-in-bank":
            print(f"Answer bank: LEVEL {scan.level} absent; using dictionary recovery.",flush=True)
        else:
            print("Answer bank: no numbered heading; using event/dictionary recovery.",flush=True)
        state.bank_log=status
    return scan


def _healthy_frame(info, now, previous_id):
    frame_id = info.get("native_frame_id")
    interval = info.get("native_frame_interval")
    published = info.get("native_published_at")
    age = info.get("native_conversion_age")
    return (isinstance(frame_id,int) and isinstance(previous_id,int) and frame_id>previous_id
            and isinstance(interval,(int,float)) and 0 < interval <= .08
            and isinstance(published,(int,float)) and 0 <= now-published < .25
            and isinstance(age,(int,float)) and 0 <= age < .18)


def _play_red_word(native,frame,layout,state,*,guard,tesseract_cmd,
                   to_bgr,same_surface,build_path,lexicon,entries,wheel_cache=None,level_hint=None):
    """Submit at most one candidate and verify the actual new colored faces."""
    word_start=time.perf_counter()
    state.last_candidate_sent=False
    state.board_advanced=False
    if all(t.filled for t in layout.tiles.values()):
        return False,frame
    image=to_bgr(frame)
    if state.heading_reference is not None and not numbered_header_matches(state.heading_reference,frame):
        # A notification or timer can briefly obscure the number. A
        # verified same physical board may keep the bank identity; a
        # genuinely different visible number still invalidates it.
        visible=red_numbered_level(frame,tesseract_cmd)
        if (visible is None and state.level is not None and state.scan is not None
                and state.scan.bank_status=="matched" and state.reference is not None
                and state.layout is not None and same_surface(state.reference,image,state.wheel,None)
                and refresh_red_layout(frame,state.layout)[0] is not None):
            state.heading_reference=None
            print(f"Answer bank: keeping LEVEL {state.level} through an obscured heading.",flush=True)
        else:
            state.reset()
    wheel=state.wheel if state.reference is not None and same_surface(
        state.reference,image,state.wheel,None) else detect_wheel_letters(
        image,tesseract_cmd=tesseract_cmd,cache=wheel_cache,require_ring=True)
    if not valid_wheel_ring([g.center for g in wheel],image.shape):
        return state.wait(frame, "wheel ring incomplete")
    letters="".join(sorted(g.letter for g in wheel))
    state.observe(layout,letters)
    if not state.level_checked:
        _read_board_level(state,frame,layout,tesseract_cmd,level_hint,entries,letters)
    if state.wheel and _wheel_order(wheel)!=_wheel_order(state.wheel):
        state.last_signature=None
        state.letter_cache.clear()
    state.wheel,state.reference=list(wheel),image
    # Cache OCR/candidate ranking while physical tiles and glyphs are stable.
    shape,patches=_signature(frame,layout)
    previous=state.last_signature
    if previous is None or previous[0]!=shape or np.mean(np.abs(previous[1]-patches))>5:
        state.scan=_bank_scan(state,frame,layout,wheel,lexicon,entries,tesseract_cmd)
        state.last_signature=(shape,patches)
        state.exhaustion_logged=False
        print(f"Red crossword scan: wheel {letters}; "
              f"slots {', '.join(state.scan.patterns) or 'unreadable'}; "
              f"{len(state.scan.primary)} candidates, {len(state.scan.recovery)} recovery.",flush=True)
    record = _record(state)
    pending=_pending(state)
    trial = None
    reopened = False
    if not pending and not state.rechecked:
        # A stalled screen needs independent evidence, not another cached OCR
        # pass. Re-read the wheel once, even when the screenshot is unchanged.
        state.rechecked=True
        state.letter_cache.clear()
        guard()
        fresh=native.capture()
        if not same_surface(image,to_bgr(fresh),wheel,None):
            return False,fresh
        if state.heading_reference is not None and not numbered_header_matches(state.heading_reference,fresh):
            return state.wait(fresh, "heading changed during catalog recheck")
        current,_=refresh_red_layout(fresh,layout)
        if current is None:
            return False,fresh
        revised=detect_wheel_letters(to_bgr(fresh),tesseract_cmd=tesseract_cmd,
                                     force_individual=True,require_ring=True)
        valid_reread = valid_wheel_ring([g.center for g in revised],image.shape)
        if valid_reread:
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
        layout=current
        state.layout=current
        if state.scan.bank_status in {"wheel-mismatch","ambiguous-level","unreadable-level"}:
            _read_board_level(state,fresh,current,tesseract_cmd,level_hint,entries,letters)
        state.scan=_bank_scan(state,fresh,current,wheel,lexicon,entries,tesseract_cmd)
        record = _record(state)
        pending=_pending(state)
        if not pending and valid_reread:
            pending = _endgame_retry(state)
            reopened = bool(pending)
            if not pending:
                trial = _missing_candidate(state, record, lexicon)
                if trial:
                    pending = [trial]
    if not pending:
        if state.scan.bank_status in {"wheel-mismatch","ambiguous-level","unreadable-level"}:
            if state.scan.bank_status=="unreadable-level":
                state.level_checked=False
                state.last_signature=None
            return state.wait(frame,f"answer bank {state.scan.bank_status}; no unverified guesses")
        if state.scan.bank_status=="matched":
            state.bank_stall_scans+=1
            return state.wait(frame,f"Level {state.level} bank exhausted; remaining tiles need a catalog/vision check")
        state.wait_reason = "candidate recovery exhausted"
        if not state.exhaustion_logged:
            print("Red crossword: candidate recovery exhausted on this board; "
                  "waiting for a real screen change (see red_crossword_wait.json).",flush=True)
            state.exhaustion_logged=True
        return False,frame
    guard()
    fresh=native.capture()
    if (not same_surface(image,to_bgr(fresh),wheel,None) or
            (state.heading_reference is not None and not numbered_header_matches(state.heading_reference,fresh))):
        return state.wait(fresh, "wheel or numbered heading changed before swipe")
    # Recheck directly at the retained physical tile centers. A lost
    # unrelated rectangle must not cancel a valid six-letter swipe.
    current,faces=refresh_red_layout(fresh,layout)
    if current is None:
        return state.wait(fresh, "grid changed before swipe")
    state.layout=current
    if any(not t.filled and current.tiles.get(c,t).filled for c,t in layout.tiles.items()):
        state.last_signature=None
        state.board_advanced=True
        state.bank_stall_scans=0
        state.input_recovery=0
        return False,fresh
    blanks=[t for c,t in layout.tiles.items() if not t.filled and faces.get(c) is False]
    # A retained slot may be hidden by an animation or a spurious edge.
    # Keep that word eligible, but do not let it block other visible slots.
    candidate = next((option for option in pending if any(
        max(abs(a-b) for a,b in zip(t.center,q.center)) <= 6
        for t in option.blanks for q in blanks)), None)
    if candidate is None:
        # A retained width/center can drift when the last reward animates.
        # Refit once from pixels; never swipe an invisible or inferred blank.
        if (state.scan.bank_status == "matched" and 1 <= len(state.scan.patterns) <= 3
                and not state.wait_reason):
            measured = red_layout(fresh, timed=False, tesseract_cmd=tesseract_cmd)
            if measured is not None and any(not t.filled for t in measured.tiles.values()):
                known = [t for t in current.tiles.values() if t.filled]
                overlap = sum(any(q.filled and max(abs(x-y) for x,y in zip(q.center,t.center)) <= 6
                                  for q in measured.tiles.values()) for t in known)
                if overlap >= max(3, .85 * len(known)) and not state.catalog_shape_verified():
                    state.layout = measured
                    state.letter_cache.clear()
                    state.last_signature = None
                    state.rechecked = False
        return state.wait(fresh, f"no visible target among {len(pending)} choices "
                          f"({len(blanks)} visible blanks)")
    state.wait_reason = None
    state.bank_stall_scans=0
    if reopened:
        state.reopened.add(candidate.word)
        if record:
            record.reopened.add(candidate.word)
        print(f"Endgame: retrying {candidate.word} on independently verified {candidate.pattern}.", flush=True)
    state.attempts[candidate.word]=state.attempts.get(candidate.word,0)+1
    bank_label=("[dictionary trial]" if trial else "[BANK shared]" if state.scan.bank_levels else f"[BANK L{state.level}]") if state.scan.bank_status=="matched" else ""
    print(f"Red crossword{' recovery' if candidate.recovery else ''}: "
          f"{candidate.pattern} -> {candidate.word}"
          f"{' '+bank_label if bank_label else ''}.",flush=True)
    state.last_candidate_sent=True
    streak,state.clean_streak=state.clean_streak,0
    swipe_start=time.perf_counter()
    if state.scan.bank_status == "matched":
        state.paths.prepare(state.level, wheel, state.scan.bank_answers, build_path)
        path = state.paths.take(candidate.word, wheel, build_path)
    else:
        path = build_path(candidate.word, wheel)
    final_retry=state.attempts[candidate.word]>=3
    careful=bool(reopened or trial or state.attempts[candidate.word]>1 or state.input_recovery>0
                 or (state.session and state.session.stage>=20))
    options={}
    if careful:
        if final_retry:
            path=_alternate_duplicate_path(candidate.word,wheel,path)
        options=dict(duration=max(.85,.23*(len(candidate.word)-1)),
                     start_hold=.24,waypoint_hold=.10,end_hold=.28)
        print(f"Catalog recovery: deliberate swipe for {candidate.word} "
              f"({'final retry' if final_retry else 'previous gesture not observed'}).",flush=True)
    preview=native.swipe_points(fresh,path,guard=guard,
                        target=candidate.word,wheel=wheel,accelerate=streak>=2 and not careful,
                        fast=not careful and not candidate.recovery and state.attempts[candidate.word] == 1,**options)
    if record:
        record.sent(candidate.word, state.attempts[candidate.word], preview)
        if trial:
            record.trials.add(candidate.word)
    native_video=fresh.info.get("native_frame_id") is not None
    selection = PreviewCheck(native, candidate.word, preview, max_delay=5.5, max_frames=24) if native_video else PreviewCheck(native,candidate.word,preview)
    verify_start=time.perf_counter()
    def timing():
        print(f"Red word timing {candidate.word}: ready {swipe_start-word_start:.2f}s | "
              f"swipe {verify_start-swipe_start:.2f}s | verify {time.perf_counter()-verify_start:.2f}s",flush=True)
    # Native video can arrive several seconds behind HID. In the recorded
    # Star Rush session the full HELL preview appeared >4s after release.
    # Keep the ordinary fast path (return immediately on two filled frames),
    # but allow late native frames to settle before routing or retrying.
    started=time.monotonic()
    deadline=started+(6.5 if native_video else 1.6)+(1.0 if careful else 0)
    normal_deadline = deadline
    late_preview_grace=False
    previous_id = fresh.info.get("native_frame_id")
    healthy_frames = 0
    latest=fresh
    previous=set()
    previous_unfamiliar={}
    learn_color=state.catalog_shape_verified() and candidate.word in state.scan.bank_answers
    palette = record.colors if record and learn_color else ()
    violet=violet_surface(fresh,current)
    # Only use measured, currently blank centers, never a predicted crossing.
    targets = {t.center for t in candidate.blanks}
    focus = targets if learn_color and not candidate.recovery else None
    while time.monotonic()<deadline:
        guard()
        next_frame=native.capture_fresh(latest,timeout=.25)
        if next_frame is None:
            healthy_frames = 0
            deadline = max(deadline, normal_deadline)
            continue
        latest=next_frame
        selection.observe(latest)
        if native_video and record and not careful:
            now = time.monotonic()
            info = latest.info
            healthy_frames = healthy_frames+1 if _healthy_frame(info,now,previous_id) else 0
            previous_id = info.get("native_frame_id")
            # A slow feed or late selection still gets its full grace window.
            # Return for a fresh observation, never credit a timeout.
            if (healthy_frames>=6 and preview=="match" and now-started>=2.0
                    and not previous and not previous_unfamiliar):
                deadline = min(deadline, now+.40)
            else:
                deadline = max(deadline, normal_deadline)
        if record:
            record.previews[candidate.word] = selection.verdict
        # A late exact preview means the video is still showing the gesture.
        # Allow a bounded extra animation interval, not another swipe.
        if (native_video and not late_preview_grace and preview=="unknown"
                and selection.verdict=="match" and time.monotonic()-started>=1.6):
            deadline=max(deadline,min(started+10.0,time.monotonic()+4.5))
            late_preview_grace=True
        # A word may fill a different slot than OCR predicted. Only accept
        # stable new crimson faces at previously pale physical tile centers.
        # Check the expected slot first. A different slot can accept the
        # same letters, so fall back to the remaining blanks on a miss.
        changed = red_filled_centers(latest, blanks, violet=violet, focus=focus)
        # If the native preview was dropped, require the actual newly
        # rendered letters as independent evidence on a numbered board.
        unfamiliar={}
        read_back = (record is not None and selection.verdict=="unknown"
                     and not candidate.recovery and preview!="mismatch")
        if (not changed and learn_color and (selection.verdict=="match" or read_back)
                and same_surface(to_bgr(fresh),to_bgr(latest),wheel,None)
                and (state.heading_reference is None or
                     numbered_header_matches(state.heading_reference,latest))):
            if palette and not candidate.recovery:
                hits = calibrated_fills(latest, blanks, palette)
                if set(hits) == targets:
                    unfamiliar = hits
            if not unfamiliar:
                unfamiliar=unfamiliar_word_fills(fresh,latest,current,blanks,candidate.word)
        learned=unfamiliar if stable_unfamiliar_fills(previous_unfamiliar,unfamiliar) else {}
        if learned and read_back and (set(learned)!=targets or not _read_new_word(
                latest,current,wheel,learned,candidate.word,tesseract_cmd)):
            learned = {}
        if changed & previous or learned:
            if selection.verdict == "mismatch" or preview == "mismatch":
                state.last_signature=None
                timing()
                return False,latest
            if selection.verdict=="match" and not candidate.recovery and state.attempts[candidate.word]==1:
                state.clean_streak=streak+1
            # A delayed fill elsewhere is progress, but cannot by itself
            # prove that the intended crossing was accepted.
            if (state.scan.bank_status == "matched" and not candidate.recovery
                    and not targets.intersection((changed & previous) | set(learned))
                    and selection.verdict != "match"):
                state.last_signature = None
                state.board_advanced = True
                timing()
                return False, latest
            if record and not trial:
                record.confirm(candidate.word)
            state.confirmed.add(candidate.word)
            state.input_recovery=0
            # Remember confirmed faces immediately; later animations can no
            # longer temporarily turn them into fake unfilled slots.
            stable=(changed & previous)|set(learned)
            state.layout.tiles={c:replace(t,filled=True,fill_rgb=learned.get(t.center,t.fill_rgb)) if t.center in stable else t
                                for c,t in state.layout.tiles.items()}
            if (trial and state.supplemental_path and selection.verdict=="match"
                    and stable==targets and same_surface(image,to_bgr(latest),wheel,None)
                    and candidate.word in observed_completed_words(
                        latest,state.layout,wheel,tesseract_cmd,{})):
                save_verified(state.supplemental_path, state.level, letters, candidate.word)
            state.last_signature=None
            state.rechecked=False
            timing()
            if learned:
                if record:
                    record.colors.update(learned.values())
                print(f"Catalog color recovery: verified unfamiliar RGB {next(iter(learned.values()))} "
                      f"on {len(learned)} cells.",flush=True)
            print(f"Red crossword confirmed {candidate.word}; "
                  f"{len(stable)} newly {'colored' if learned else 'red'} tiles.",flush=True)
            return True,latest
        previous=changed
        previous_unfamiliar=unfamiliar
    timing()
    # A failed preview with no new faces is an input/visibility problem
    # until proven otherwise; changing candidate words alone cannot fix it.
    # Use deliberate contact on the next verified candidate, even on a
    # first attempt, and restore fast play only after a real tile change.
    if selection.verdict=="unknown":
        state.input_recovery=min(3,state.input_recovery+1)
        print("No selection or confirmed fill observed; next swipe uses deliberate contacts.",flush=True)
    print(f"Red crossword: {candidate.word} not visually confirmed; rescanning.",flush=True)
    return False,latest


def try_last_unseen(native, frame, layout, state, *, guard, to_bgr, same_surface,
                    build_path, tesseract_cmd):
    """One elimination attempt for a hidden slot, never infer completion."""
    record = _record(state)
    word = record.last_untried() if record else None
    if (not word or state.session.stage < 20 or state.reference is None
            or state.layout is None or len(layout.tiles) < 5
            or not all(t.filled for t in layout.tiles.values())
            or not same_surface(state.reference, to_bgr(frame), state.wheel, None)):
        return False
    guard()
    fresh = native.capture()
    image = to_bgr(fresh)
    if (not same_surface(state.reference, image, state.wheel, None)
            or red_numbered_level(fresh, tesseract_cmd) != state.level):
        return False
    revised = detect_wheel_letters(image, tesseract_cmd=tesseract_cmd,
                                   force_individual=True, require_ring=True)
    if (not valid_wheel_ring([g.center for g in revised], image.shape)
            or _wheel_order(revised) != _wheel_order(state.wheel)):
        return False
    current, faces = refresh_red_layout(fresh, layout)
    if current is None or sum(faces.values()) < .9*len(layout.tiles):
        return False
    guard()
    print(f"Elimination: verified LEVEL {state.level}, one untried answer {word}.", flush=True)
    verdict = native.swipe_points(fresh, build_path(word, revised), guard=guard,
                                  target=word, wheel=revised, fast=False, end_hold=.28)
    record.sent(word, 1, verdict)
    state.attempts[word] = 1
    return True


def play_red_crossword(native,frame,layout,state,*,guard,tesseract_cmd,
                       to_bgr,same_surface,build_path,lexicon,entries,wheel_cache=None,
                       batch_limit=1,level_hint=None):
    """Keep confirmed words on the live board rather than rerouting each time.

    Each submission still has the original fresh wheel/face preflight and two
    frame acceptance check. A changed board, missing visible targets, failed
    selection or fully filled layout immediately returns to the screen router.
    The bounded batch also allows periodic discovery of omitted/decorated cells.
    """
    any_progress=any_sent=any_advanced=False
    limit=max(1,min(int(batch_limit),12))
    if state.session:
        limit = min(limit, 1 if state.session.stage>=20 or state.input_recovery else 4)
    for index in range(limit):
        progressed,frame=_play_red_word(native,frame,layout,state,guard=guard,
            tesseract_cmd=tesseract_cmd,to_bgr=to_bgr,same_surface=same_surface,
            build_path=build_path,lexicon=lexicon,entries=entries,wheel_cache=wheel_cache,level_hint=level_hint)
        any_progress |= progressed
        any_sent |= state.last_candidate_sent
        any_advanced |= state.board_advanced
        if not progressed or index+1>=limit or state.layout is None:
            break
        if all(t.filled for t in state.layout.tiles.values()):
            break
        # Only the last independently confirmed frame may seed the next word.
        # Never start wheel OCR against a changed home/reward/next-puzzle screen.
        guard()
        if (state.reference is None or not same_surface(state.reference,to_bgr(frame),state.wheel,None)
                or (state.heading_reference is not None and not numbered_header_matches(state.heading_reference,frame))):
            break
        current,faces=refresh_red_layout(frame,state.layout)
        if current is None or not any(not t.filled and faces.get(c) is False
                                     for c,t in current.tiles.items()):
            break
        layout=state.layout=current
    state.last_candidate_sent=any_sent
    state.board_advanced=any_advanced
    return any_progress,frame
