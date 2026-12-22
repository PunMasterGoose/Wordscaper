"""Timed crimson boards are not catalog/green crosswords."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from PIL import Image,ImageDraw

from wordscaper.vision import red_crossword as red
from wordscaper.solver.lexicon import Lexicon


def sample():
    # The observed structure contains a disconnected completed BRED row
    # and a six-letter partially hinted word. No screenshot asset needed.
    im=Image.new("RGB",(720,1561),(175,76,54))
    d=ImageDraw.Draw(im)
    rows=("BRED....",".....BID","biR__E..","..I..D..","..D.....","..E.....")
    for r,row in enumerate(rows):
        for c,ch in enumerate(row):
            if ch==".":
                continue
            x,y=22+86*c,278+86*r
            filled=ch.isupper()
            d.rounded_rectangle((x,y,x+79,y+79),radius=7,
                fill=(201,2,61) if filled else (212,180,173))
    return im


def test_crimson_grid_allows_disconnected_words_and_pale_hints():
    im=sample()
    layout=red.red_layout(im)
    assert layout is not None
    assert len(layout.tiles)==17
    assert sum(t.filled for t in layout.tiles.values())==13
    assert sorted(s.length for s in layout.slots)==[3,3,4,4,6]
    expected={62:"B",148:"I",234:"R",490:"E"}
    def read(frame,tile,cmd):
        x,y=tile.center
        return next((v for k,v in expected.items() if abs(x-k)<=4),None)
    wheel=[SimpleNamespace(letter=ch) for ch in "BDEIIR"]
    with patch.object(red,"read_letter",side_effect=read), \
         patch.object(red,"resolve_tesseract_cmd",return_value="tesseract"):
        opts=red.red_candidates(im,layout,wheel,Lexicon(["BIRDIE","BRIDE","BRED"]),[])
    assert [c.word for c in opts]==["BIRDIE"]
    assert opts[0].pattern=="BIR__E"
    assert len(opts[0].blanks)==4


def test_red_background_does_not_make_a_timed_grid():
    im=Image.new("RGB",(720,1561),(198,18,22))
    assert red.red_layout(im) is None


def test_red_filled_uses_crimson_not_green_or_pale():
    im=sample()
    layout=red.red_layout(im)
    assert all(red.red_filled(im,t)==t.filled for t in layout.tiles.values())
    pale=next(t for t in layout.tiles.values() if not t.filled)
    d=ImageDraw.Draw(im)
    d.rectangle((pale.x,pale.y,pale.x+pale.width,pale.y+pale.height),fill=(201,2,61))
    assert red.red_filled(im,pale)


def test_timed_blank_board_requires_timer_and_real_squares():
    im=sample()
    a=np.array(im)
    a[red._red(a)]=(212,180,173)
    im=Image.fromarray(a)
    with patch.object(red,"_timer",return_value=False):
        assert red.red_layout(im) is None
    with patch.object(red,"_timer",return_value=True):
        layout=red.red_layout(im)
    assert layout is not None and not any(t.filled for t in layout.tiles.values())


def test_red_play_confirms_only_red_changes_and_not_green_or_old_tiles():
    from wordscaper.device import red_play
    from wordscaper.vision.wheel import WheelLetter
    import math
    im=sample()
    layout=red.red_layout(im)
    blanks=tuple(t for t in layout.tiles.values() if not t.filled)
    candidate=red.RedCandidate("BIRDIE",blanks,"BIR__E")
    completed=im.copy()
    d=ImageDraw.Draw(completed)
    for t in blanks:
        d.rectangle((t.x,t.y,t.x+t.width-1,t.y+t.height-1),fill=(201,2,61))
    wheel=[WheelLetter(c,round(360+150*math.cos(i*math.tau/6))-20,
                      round(1150+150*math.sin(i*math.tau/6))-40,40,80)
           for i,c in enumerate("BDEIIR")]
    native=Mock()
    native.capture.return_value=im.copy()
    native.capture_fresh.side_effect=[completed,completed.copy()]
    with patch.object(red_play,"detect_wheel_letters",return_value=wheel), \
         patch.object(red_play,"scan_red_candidates",return_value=red.RedScan(
             "BDEIIR",("BIR__E",),[candidate],[])):
        progressed,latest=red_play.play_red_crossword(
            native,im,layout,red_play.RedPlayState(),guard=lambda:None,
            tesseract_cmd="tesseract",to_bgr=lambda x:np.asarray(x),
            same_surface=lambda *a:True,build_path=lambda w,wh:w,
            lexicon=Lexicon(["BIRDIE"]),entries=[])
    assert progressed
    native.swipe_points.assert_called_once()
    assert native.swipe_points.call_args.args[1]=="BIRDIE"


def decorated_sample():
    """Event row of prize coins plus two decorated squares in CRISPY."""
    im=Image.new("RGB",(720,1561),(175,76,54))
    d=ImageDraw.Draw(im)
    rows=("P.ooooo","I......","CRbS_b.",".I.I...",".P.R...")
    letters={}
    for r,row in enumerate(rows):
        for c,ch in enumerate(row):
            if ch==".":
                continue
            x,y=22+98*c,291+98*r
            d.rounded_rectangle((x,y,x+91,y+91),radius=7,
                fill=(201,2,61) if ch.isupper() else (212,180,173))
            if ch=="o":
                d.ellipse((x+11,y+11,x+80,y+80),fill=(255,196,0))
            elif ch=="b":
                d.ellipse((x+18,y+7,x+70,y+80),fill=(105,35,200))
            if ch.isupper():
                letters[(r,c)]=ch
    return im,letters


def test_decorated_crossword_recovers_coin_row_and_butterfly_end():
    im,letters=decorated_sample()
    layout=red.red_layout(im)
    assert layout is not None
    assert len(layout.tiles)==17
    assert sorted(s.length for s in layout.slots)==[3,3,3,5,6]
    wheel=[SimpleNamespace(letter=c) for c in "CIPRSY"]
    bank=[{"wheel":"CIPRSY","answers":["CRISP","PIC","PRY","RIP","SIR","SIP","SPRY","SPY"]}]
    def read(frame,tile,cmd):
        x,y=tile.center
        return letters.get((round((y-337)/98),round((x-68)/98)))
    with patch.object(red,"read_letter",side_effect=read):
        scan=red.scan_red_candidates(im,layout,wheel,
                     Lexicon(["CRISPY","CRISP","SPICY","PRICY","PIC","RIP","SIR"]),
                     bank,"tesseract")
    assert scan.patterns==("_____","CR_S__")
    assert scan.primary[0].word=="CRISPY"
    assert "CRISP" in [c.word for c in scan.primary]
    assert "PIC" not in [c.word for c in scan.primary+scan.recovery]
    assert "RIP" not in [c.word for c in scan.primary+scan.recovery]
    assert "SIR" not in [c.word for c in scan.primary+scan.recovery]


def test_unhinted_five_letter_slot_allowed_with_six_letter_wheel():
    im,letters=decorated_sample()
    layout=red.red_layout(im)
    # Keep only the top blank coin row, as if all other slots were filled.
    slot=next(s for s in layout.slots if s.length==5)
    layout.slots=[slot]
    with patch.object(red,"read_letter",return_value=None):
        scan=red.scan_red_candidates(im,layout,[SimpleNamespace(letter=c) for c in "CIPRSY"],
                 Lexicon(["CRISP","SPICY"]),[{"wheel":"CIPRSY","answers":["CRISP"]}],
                 "tesseract")
    assert scan.patterns==("_____",)
    assert [c.word for c in scan.primary]==["CRISP","SPICY"]


def test_wrong_crossing_cannot_suppress_exact_wheel_recovery():
    im,letters=decorated_sample()
    layout=red.red_layout(im)
    slot=next(s for s in layout.slots if s.length==6)
    layout.slots=[slot]
    # A mistaken 'P' instead of the real 'R' invalidates strict CRISPY.
    def misread(frame,tile,cmd):
        x,y=tile.center
        return {68:"C",166:"P",361:"S"}.get(x)
    with patch.object(red,"read_letter",side_effect=misread):
        scan=red.scan_red_candidates(im,layout,[SimpleNamespace(letter=c) for c in "CIPRSY"],
                 Lexicon(["CRISPY"]),[{"wheel":"CIPRSY","answers":["CRISP"]}],
                 "tesseract")
    assert not scan.primary
    assert {"CRISPY","CRISP"} <= {c.word for c in scan.recovery}


def test_reward_art_not_misread_as_hint_letter():
    im,_=decorated_sample()
    layout=red.red_layout(im)
    coin=next(t for t in layout.tiles.values() if not t.filled and t.center[1]<400)
    with patch.object(red,"_ocr",side_effect=AssertionError("reward should not be OCRed")):
        assert red.read_letter(im,coin,"tesseract") is None


def distant_columns_sample():
    """Two filled words are five lattice pitches apart, with transient art."""
    im=Image.new("RGB",(720,1561),(175,76,54))
    d=ImageDraw.Draw(im)
    rows=("...._..B.","....___E.","..B__..I.","..E....N.",
          "..G.___G_","..I._....","__N___...")
    boxes=[]
    for row,line in enumerate(rows):
        for col,ch in enumerate(line):
            if ch==".":
                continue
            x,y=21+76*col,269+76*row
            filled=ch.isupper()
            d.rounded_rectangle((x,y,x+70,y+70),radius=6,
                fill=(201,2,61) if filled else (212,180,173))
            if filled and (row,col) not in {(1,7),(2,7)}:
                boxes.append((x,y,71,71))
    # The moving prize overlaps the boundary of two completed red cells.
    d.ellipse((596,400,636,440),fill=(255,192,0))
    return im,boxes


def test_sparse_columns_and_occluded_red_faces_reconstruct_entire_grid():
    im,boxes=distant_columns_sample()
    layout=red.red_layout(im,boxes=boxes)
    assert layout is not None
    assert len(layout.tiles)==26
    assert sum(t.filled for t in layout.tiles.values())==10
    assert sorted(s.length for s in layout.slots)==[3,3,3,4,5,5,5,6]
    assert abs(red._pitch([209,589],71,76)[1]-76)<.01


def test_blue_timer_requires_actual_digits():
    im,_=distant_columns_sample()
    d=ImageDraw.Draw(im)
    d.ellipse((298,86,364,134),fill=(13,40,60),outline=(0,135,255),width=5)
    d.rectangle((312,109,350,121),fill=(235,235,235))
    with patch.object(red,"resolve_tesseract_cmd",return_value="tesseract"), \
         patch.object(red,"_ocr",return_value="2:45"):
        assert red.red_timer(im)
    with patch.object(red,"resolve_tesseract_cmd",return_value="tesseract"), \
         patch.object(red,"_ocr",return_value="LEVEL"):
        assert not red.red_timer(im)


def test_retained_layout_survives_missing_cells_and_recovers_larger_slot():
    im,boxes=distant_columns_sample()
    layout=red.red_layout(im,boxes=boxes)
    longest=next(slot for slot in layout.slots if slot.length==6)
    damaged=im.copy()
    draw=ImageDraw.Draw(damaged)
    missing=set(longest.cells[:2])
    for c in missing:
        t=layout.tiles[c]
        draw.rectangle((t.x,t.y,t.x+t.width,t.y+t.height),fill=(175,76,54))
    partial_tiles={c:t for c,t in layout.tiles.items() if c not in missing}
    partial=red.GridLayout(layout.rows,layout.cols,partial_tiles,red.build_slots(partial_tiles))
    retained,faces=red.refresh_red_layout(damaged,layout,partial)
    assert len(retained.tiles)==26
    assert longest in retained.slots
    assert not missing & faces.keys()
    expanded,faces=red.refresh_red_layout(im,partial,layout)
    assert len(expanded.tiles)==26
    assert sorted(s.length for s in expanded.slots)==[3,3,3,4,5,5,5,6]
    # Neither same wheel nor remembered coordinates alone authorize a swipe.
    blank=Image.new("RGB",im.size,(175,76,54))
    assert red.refresh_red_layout(blank,layout)==(None,{})


def test_benign_full_wheel_recovery_without_catalog_or_six_letter_slot():
    from wordscaper.device.red_play import RedPlayState,_pending
    im,boxes=distant_columns_sample()
    layout=red.red_layout(im,boxes=boxes)
    layout.slots=[s for s in layout.slots if s.length==3 and not any(layout.tiles[c].filled for c in s.cells)][:1]
    assert layout.slots
    lexicon=Lexicon(["BENIGN","GIN","INN","GEN","BIG"])
    entries=[{"wheel":"BEGINN","answers":["BEGIN","BEING","INN","BINGE","NINE","BIN","BEG"]}]
    last=layout.slots[0].cells[-1]
    def read(frame,tile,cmd):
        return "N" if tile.cell==last else None
    with patch.object(red,"read_letter",side_effect=read):
        scan=red.scan_red_candidates(im,layout,[SimpleNamespace(letter=c) for c in "BEGINN"],lexicon,entries,"tesseract")
    assert scan.patterns==("__N",)
    assert any(c.word=="BENIGN" and c.pattern=="full-wheel" for c in scan.recovery)
    state=RedPlayState(scan=scan,attempts={"INN":1},confirmed={"BIN"})
    assert _pending(state)[0].word=="BENIGN"


def test_red_preflight_uses_visible_faces_not_perfect_rectangle_rescan():
    from wordscaper.device import red_play
    from wordscaper.vision.wheel import WheelLetter
    import math
    im,boxes=distant_columns_sample()
    layout=red.red_layout(im,boxes=boxes)
    target=next(s for s in layout.slots if s.length==6)
    blanks=tuple(layout.tiles[c] for c in target.cells if not layout.tiles[c].filled)
    fresh=im.copy()
    draw=ImageDraw.Draw(fresh)
    hidden=blanks[0]
    draw.rectangle((hidden.x,hidden.y,hidden.x+hidden.width,hidden.y+hidden.height),fill=(175,76,54))
    completed=im.copy()
    draw=ImageDraw.Draw(completed)
    for t in blanks:
        draw.rectangle((t.x,t.y,t.x+t.width-1,t.y+t.height-1),fill=(201,2,61))
    wheel=[WheelLetter(c,round(360+150*math.cos(i*math.tau/6))-20,
                       round(1150+150*math.sin(i*math.tau/6))-40,40,80)
           for i,c in enumerate("BEGINN")]
    native=Mock()
    native.capture.return_value=fresh
    native.capture_fresh.side_effect=[completed,completed.copy()]
    # An earlier candidate with only a hidden target must not block BENIGN.
    scan=red.RedScan("BEGINN",("BI_", "__N_G_"),[
        red.RedCandidate("BIN",(hidden,),"BI_"),
        red.RedCandidate("BENIGN",blanks,"__N_G_")],[])
    state=red_play.RedPlayState()
    with patch.object(red_play,"detect_wheel_letters",return_value=wheel), \
         patch.object(red_play,"scan_red_candidates",return_value=scan):
        progressed,_=red_play.play_red_crossword(native,im,layout,state,guard=lambda:None,
            tesseract_cmd="tesseract",to_bgr=np.asarray,same_surface=lambda *a:True,
            build_path=lambda w,wh:w,lexicon=Lexicon(["BENIGN"]),entries=[])
    assert progressed and state.last_candidate_sent
    assert "BENIGN" in state.confirmed
    assert state.attempts == {"BENIGN": 1}
    native.swipe_points.assert_called_once()


def test_scarlet_event_without_visible_timer_keeps_filled_crossings():
    im = Image.new("RGB", (720, 1561), (14, 68, 125))
    draw = ImageDraw.Draw(im)
    for row, pattern in enumerate((".#.###", ".#...#", "_#_#_#", ".#.#.#", "_#_#..", "...#..")):
        for col, face in enumerate(pattern):
            if face == ".":
                continue
            x, y = 41 + col * 108, 212 + row * 108
            draw.rounded_rectangle((x, y, x+100, y+100), radius=9,
                                   fill=(195, 0, 22) if face == "#" else (165, 185, 207))
    boxes = red.red_boxes(im)
    assert len(boxes) == 15
    layout = red.red_layout(im, boxes, timed=False)
    assert len(layout.tiles) == 20
    assert sorted(s.length for s in layout.slots) == [3, 4, 4, 4, 5, 6]
    assert all(red.red_filled(im, t) == t.filled for t in layout.tiles.values())
    assert len(red.red_tile_faces(im, layout)) == 20


def test_warm_square_scenery_does_not_trigger_scarlet_detection():
    im = sample()
    pixels = np.array(im)
    pixels[red._red(pixels)] = (195, 45, 55)
    assert not red.red_boxes(Image.fromarray(pixels))


def test_pillar_pure_red_handoff_after_court_and_partial_board():
    from wordscaper.device.bank_first import _event_boxes, _event_ready

    rows = ("..___...C", "..._....U", ".COT.TOUR", ".O..._..T",
            "_U_C__...", ".R.R.....", ".T_Y.____")
    for first in (True, False):
        im = Image.new("RGB", (720, 1561), (43, 78, 104))
        draw = ImageDraw.Draw(im)
        for row, line in enumerate(rows):
            for col, ch in enumerate(line):
                if ch == ".":
                    continue
                filled = ch != "_" and (not first or col == 1)
                x, y = 22 + 76*col, 270 + 76*row
                draw.rounded_rectangle((x, y, x+70, y+70), 6,
                                       fill=(195, 1, 3) if filled else (240, 242, 244))
        boxes = _event_boxes(im, np.asarray(im)[:, :, ::-1])
        assert len(boxes) == (5 if first else 17)
        assert not _event_ready(im, [], boxes)
        assert _event_ready(im, boxes, boxes)
        layout = red.red_layout(im, boxes, timed=False)
        assert len(layout.tiles) == 31
        assert len(layout.slots) == 11
        assert sum(red.red_filled(im, t) for t in layout.tiles.values()) == len(boxes)


def test_adjacent_edges_of_sky_do_not_extend_a_crossword():
    pixels = np.full((200, 200, 3), 195, dtype=np.uint8)
    pixels[:65, :] = 30
    pixels[:, 135:] = 30
    assert not red._pale(pixels, 100, 100, 70)
    pixels[:, :65] = 30
    assert red._pale(pixels, 100, 100, 70)


def test_pillar_retry_crossings_before_speculative_recovery():
    from wordscaper.device.red_play import RedPlayState, _pending
    primary = [red.RedCandidate("TUSK", (), "T__K"),
               red.RedCandidate("TRUCK", (), "_____")]
    recovery = [red.RedCandidate("RUSK", (), "T__K", recovery=True)]
    scan = red.RedScan("CKRSTU", ("T__K", "_____"), primary, recovery)
    state = RedPlayState(scan=scan, attempts={"TUSK": 1})
    assert [c.word for c in _pending(state)] == ["TRUCK", "TUSK", "RUSK"]
    state.attempts["TUSK"] = 2
    assert [c.word for c in _pending(state)] == ["TRUCK", "RUSK"]


def test_red_cache_tracks_physical_centers_even_with_identical_pixels():
    from wordscaper.device.red_play import _signature
    frame = Image.new("RGB", (720, 1561), "white")
    layout = red.red_layout(sample())
    original, pixels = _signature(frame, layout)
    layout.tiles = {c: replace(t, x=t.x+10) for c,t in layout.tiles.items()}
    moved, same_pixels = _signature(frame, layout)
    assert np.array_equal(pixels, same_pixels)
    assert moved != original


def test_level_152_rebuild_drops_stale_slots_without_losing_attempts():
    from wordscaper.device.red_play import RedPlayState
    from wordscaper.models import Cell, Tile, build_slots
    im = Image.new("RGB", (720, 1561), (45, 70, 92))
    draw = ImageDraw.Draw(im)
    rows = ("....._.REDS...", "....RIDE..E...", "....._.E.DEER.",
            "....REEDS...E.", "........E.RIDS", "...DESIRE.I..E",
            "...R....D.DIRE", "...I.........R", "RIDES.RESIDE..", "...S..........")
    for i,row in enumerate(rows):
        for j,ch in enumerate(row):
            if ch == ".":
                continue
            x,y = 21+49*j,291+49*i
            draw.rounded_rectangle((x,y,x+44,y+44), 4,
                fill="white" if ch=="_" else (195,1,3),
                outline="black" if ch=="_" else None, width=2)
    fresh = red.red_layout(im, timed=False)
    assert sum(not t.filled for t in fresh.tiles.values()) == 2
    tiles = dict(fresh.tiles)
    for col in range(3):
        c = Cell(0,col)
        tiles[c] = Tile(c,21+49*col,242,44,44)
    stale = replace(fresh, tiles=tiles, slots=build_slots(tiles))
    state = RedPlayState(reference=np.asarray(im), confirmed={"RESIDE"}, attempts={"EIDERS":1})
    state.observe(stale, "DEEIRS")
    state.wait(im, "no visible target")
    rebuilt = state.stabilize(im,fresh,np.asarray(im),lambda *a:True)
    state.observe(rebuilt, "DEEIRS")
    assert rebuilt is fresh
    assert state.confirmed == {"RESIDE"} and state.attempts == {"EIDERS":1}
    open_slots = [s for s in rebuilt.slots if any(not rebuilt.tiles[c].filled for c in s.cells)]
    assert [s.length for s in open_slots] == [4]


def test_wind_170_first_word_and_filled_board():
    from wordscaper.device.bank_first import _event_boxes, _event_ready
    rows = (".F.LED.....", ".I.I.E..F.D", "FLED.L..I.I", ".E..FIELD.E",
            ".D..E...DID", "...IDLE.L..", "......LIE..", ".LIFE.F....")
    for stage in ("sunset", "first", "filled"):
        frame = Image.new("RGB",(720,1561),(245,174,134))
        draw = ImageDraw.Draw(frame)
        for i,row in enumerate(rows):
            for j,ch in enumerate(row):
                if ch == ".":
                    continue
                x,y = 21+j*62,286+i*62
                color = (240,77,27) if stage=="filled" or (stage=="first" and i==3 and 4<=j<=8) else (243,237,228)
                draw.rounded_rectangle((x,y,x+57,y+57),radius=5,fill=color)
                if stage=="filled" and (i,j)==(2,8):
                    draw.rectangle((x,y,x+57,y+34),fill=(195,74,30))
        boxes = _event_boxes(frame, np.asarray(frame)[:,:,::-1])
        if stage=="sunset":
            assert not boxes
            continue
        assert not _event_ready(frame, [], boxes)
        assert _event_ready(frame, boxes, boxes)
        layout = red.red_layout(frame,boxes,timed=False)
        assert len(layout.tiles)==41
        assert sum(t.filled for t in layout.tiles.values()) == (5 if stage=="first" else 41)


def test_amber_palette_preserves_solved_and_decorated_tiles():
    im, _ = decorated_sample()
    original = red.red_layout(im, timed=False)
    a = np.array(im)
    a[red._red(a)] = (242, 121, 37)
    amber = Image.fromarray(a)
    detected = red.red_layout(amber, timed=False)
    assert original is not None and detected is not None
    assert {(t.center, t.filled) for t in detected.tiles.values()} == {
        (t.center, t.filled) for t in original.tiles.values()
    }
    assert all(red.red_filled(amber, t) == t.filled for t in detected.tiles.values())
    assert sorted(s.length for s in detected.slots) == sorted(s.length for s in original.slots)


def test_amber_palette_rejects_rewards_and_warm_background():
    colors = np.array([[[242, 121, 37], [255, 196, 0], [175, 76, 54],
                        [222, 149, 79], [214, 161, 78]]], dtype=np.uint8)
    assert red._red(colors).tolist() == [[True, False, False, False, False]]
    canvas = Image.new('RGB', (720, 1561), (242, 121, 37))
    assert red.red_layout(canvas, timed=False) is None
