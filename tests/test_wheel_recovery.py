from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np

from wordscaper.device import bank_first, wheel_recovery as recovery
from wordscaper.models import Cell,Tile,GridLayout,build_slots
from wordscaper.solver.answer_bank import load_answer_bank
from wordscaper.solver.lexicon import Lexicon


def logged_level45():
    # Exactly the malformed 19-tile layout and two green strings in the log.
    rows = ("BARS....","...#.#..","...BRASS",".#.#.#..",".#.#....",".###....")
    tiles = {}
    for r,row in enumerate(rows):
        for c,ch in enumerate(row):
            if ch != ".":
                cell = Cell(r,c)
                tiles[cell] = Tile(cell,100+65*c,200+65*r,60,60,
                                   filled=ch!="#",letter=None if ch=="#" else ch)
    layout = GridLayout(6,8,tiles,build_slots(tiles))
    glyphs = [SimpleNamespace(letter=l,center=(x,y)) for l,x,y in [
        ("A",359,1026),("S",503,1133),("R",218,1134),("B",273,1302),("S",448,1302)]]
    image = np.zeros((1561,720,3),np.uint8)
    for t in tiles.values():
        image[t.y:t.y+t.height,t.x:t.x+t.width] = (20,210,20) if t.filled else 230
    return layout,glyphs,image


def test_catalog_conflict_does_not_block_verified_candidate_order():
    layout,wheel,image = logged_level45()
    assert layout.occupied_count == 19
    assert any(s.length == 6 for s in layout.slots)
    entries = load_answer_bank("data/wordscapes_answers.json")
    lexicon = Lexicon(["BARS","BRASS","BRAS","BASS","BAR","BRA","ABS","BRR","BRASSY","ASS"])
    state = recovery.WheelRecoveryState()
    assert state.prepare(image,wheel,layout,entries,lexicon,{})
    assert state.letters == "ABRSS" and len(state.anchors) == 19
    assert state.observed == {"BARS","BRASS"}
    assert set(state.ranked[:4]) == {"ABS","BAR","BRA","BASS"}
    assert "BRAS" in state.ranked and "ASS" in state.ranked
    assert "BRR" not in state.ranked and "BRASSY" not in state.ranked
    assert set(state.ranked[-2:]) == state.observed
    assert not state.confirmed and state.level is None
    state.attempts["ABS"] = 1
    assert state.prepare(image,wheel,layout,entries,lexicon,{})
    assert state.attempts["ABS"] == 1
    assert state.pending()[0] != "ABS"


def test_recovery_tries_variant_words_and_confirms_only_green_changes(monkeypatch):
    layout,wheel,image = logged_level45()
    entries = load_answer_bank("data/wordscapes_answers.json")
    state = recovery.WheelRecoveryState()
    assert state.prepare(image.copy(),wheel,layout,entries,
                         Lexicon(["ABS","BAR","BRA","BASS","BRAS","BARS","BRASS"]),{})
    targets = [t for t in layout.tiles.values() if not t.filled]
    submitted = []
    current = image.copy()
    accepted = {"ABS","BAR","BRA","BASS","BRAS"}
    actual = []
    native = Mock()
    native.capture.side_effect = lambda:current.copy()
    native.capture_fresh.side_effect = lambda *a,**k:current.copy()

    def swipe(frame,word,**kwargs):
        submitted.append(word)
        if word in accepted and word not in actual:
            t = targets[len(actual)]
            current[t.y:t.y+t.height,t.x:t.x+t.width] = (20,210,20)
            actual.append(word)

    def green(img):
        return [(*t.center,t.width) for t in layout.tiles.values()
                if tuple(img[t.y+5,t.x+5]) == (20,210,20)]

    native.swipe_points.side_effect = swipe
    monkeypatch.setattr(bank_first,"green_squares",green)
    monkeypatch.setattr(recovery.time,"sleep",lambda *a:None)
    handled,progress,_ = recovery.play_wheel_recovery(
        native,image.copy(),state,guard=lambda:None,tesseract_cmd=None,
        to_bgr=lambda x:x,same_surface=lambda *a:True,build_path=lambda w,wh:w,
        completion_level=lambda *a:None,limit=5,
    )
    assert handled and progress
    # Even full catalog success isn't enough to claim completion, and a
    # variant-only word can be verified without a complete crossword map.
    assert set(submitted) == accepted
    assert state.confirmed == accepted
    assert not state.completed and state.level is None


def test_unknown_level_missing_completion_is_not_success(monkeypatch):
    layout,wheel,image = logged_level45()
    state = recovery.WheelRecoveryState()
    assert state.prepare(image,wheel,layout,[],Lexicon(["BAR"]),{})
    disappeared = np.zeros_like(image)
    native = Mock()
    native.capture.return_value = image.copy()
    native.capture_fresh.return_value = disappeared
    monkeypatch.setattr(bank_first,"green_squares",lambda *a:[])
    clock = iter([0.,.1,.2,.3,1.6,1.7,2.])
    monkeypatch.setattr(recovery.time,"monotonic",lambda:next(clock,3.))
    handled,progress,_ = recovery.play_wheel_recovery(
        native,image,state,guard=lambda:None,tesseract_cmd=None,
        to_bgr=lambda x:x,same_surface=lambda ref,cur,*a:bool(cur.any()),
        build_path=lambda w,wh:w,completion_level=lambda *a:None,
    )
    assert handled and not progress and not state.completed and not state.confirmed
    assert native.swipe_points.call_count == 1


def test_recovery_is_bounded_and_observed_words_are_not_false_confirmations():
    layout,wheel,image = logged_level45()
    state = recovery.WheelRecoveryState()
    assert state.prepare(image,wheel,layout,[],Lexicon(["BAR","BARS","BRASS"]),{})
    for word in state.ranked:
        state.attempts[word] = 2
    assert state.pending() == []
    assert not state.completed and not state.confirmed


def test_real_completion_is_the_only_advance_signal(monkeypatch):
    layout,wheel,image = logged_level45()
    state = recovery.WheelRecoveryState()
    assert state.prepare(image,wheel,layout,[],Lexicon(["ABS","BAR"]),{})
    disappeared = np.zeros_like(image)
    native = Mock()
    native.capture.return_value = image.copy()
    native.capture_fresh.return_value = disappeared
    monkeypatch.setattr(bank_first,"green_squares",lambda *a:[])
    handled,progress,_ = recovery.play_wheel_recovery(
        native,image,state,guard=lambda:None,tesseract_cmd=None,
        to_bgr=lambda x:x,same_surface=lambda ref,cur,*a:bool(cur.any()),
        build_path=lambda w,wh:w,completion_level=lambda *a:45,
    )
    assert handled and progress and state.completed and state.level == 45
    assert len(state.confirmed) == 1
    native.swipe_points.assert_called_once()


def test_runner_retains_recovery_queue_without_repeating_ocr(tmp_path):
    from PIL import Image
    from threading import Event
    from unittest.mock import patch
    from wordscaper.device import runner
    layout,wheel,image = logged_level45()
    frame = Image.fromarray(image)
    dictionary = tmp_path/"dictionary.txt"
    dictionary.write_text("ABS\nBAR\nBRA\nBASS\nBRASS\nBARS\nBRAS\n",encoding="utf-8")
    args = SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                           max_solutions=25,tesseract_cmd=None)
    stop = Event()
    native = Mock()
    native.capture.return_value = frame
    hotkeys = Mock()
    hotkeys.wait_to_start.return_value = True
    runs = []

    def play(native,frame,state,**kwargs):
        runs.append(state)
        if len(runs) == 1:
            state.attempts["ABS"] = 1
        else:
            assert state.attempts["ABS"] == 1
            stop.set()
        return True,False,frame

    entries = load_answer_bank("data/wordscapes_answers.json")
    analysis = Mock(return_value=({"solutions":[],"level":None},layout,wheel))
    counter=Mock(return_value=None)
    hints = Mock(return_value=(False,False))
    with patch.multiple(
        runner,Hotkeys=Mock(return_value=hotkeys),DIAGNOSTICS=tmp_path/"diagnostics",
        load_answer_bank=Mock(return_value=entries),detect_circled_close=Mock(return_value=None),
        special_screen_hints=hints,word_drop_count=counter,
        completion_level=Mock(return_value=None),detect_level_button=Mock(return_value=None),
        pil_to_bgr=Mock(return_value=image),clear_popups=Mock(return_value=frame),
        play_bank_first=Mock(return_value=(False,False,frame)),_same_play_surface=Mock(return_value=True),
        open_level_if_visible=Mock(return_value=(frame,None)),analyze_image=analysis,
        play_wheel_recovery=play,wait_for_recovery=Mock(return_value=None),
    ), patch.object(bank_first,"green_squares",return_value=[]):
        runner.run_interactive(native,args,stop)
    assert len(runs) == 2 and runs[0] is runs[1]
    analysis.assert_called_once()
    # The cheap entrance hint must run even on a retained wheel, but
    # expensive Word Drop counter OCR belongs only to the initial frame.
    assert hints.call_count == 2
    counter.assert_called_once()


def test_recovery_hands_off_on_two_red_frames_without_word_credit(monkeypatch):
    from PIL import Image
    from wordscaper.device.runner import pil_to_bgr
    initial = Image.new("RGB", (720, 1561), (20, 60, 100))
    after = initial.copy()
    for col in range(5):
        x = 100 + 108*col
        after.paste((195, 1, 3), (x, 400, x+100, 500))
    state = recovery.WheelRecoveryState(reference=pil_to_bgr(initial),
        anchors=[(150+i*108, 450, 25) for i in range(5)], ranked=["DRIES", "RIDE"])
    native = Mock()
    native.capture.return_value = initial
    native.capture_fresh.side_effect = [after, initial, after, after.copy()]
    native.swipe_points.return_value = "match"
    handled, progressed, _ = recovery.play_wheel_recovery(
        native, initial, state, guard=lambda: None, tesseract_cmd=None,
        to_bgr=pil_to_bgr, same_surface=lambda *a: True,
        build_path=lambda w, wh: w, completion_level=lambda *a: None)
    assert handled and progressed and not state.confirmed and not state.completed
    assert native.capture_fresh.call_count == 4
    native.swipe_points.assert_called_once()


def test_level_170_partial_ring_and_shifted_anchors_keep_attempts_only():
    layout, _, image = logged_level45()
    wheel = [SimpleNamespace(letter=c, center=pt) for c,pt in zip(
        "EDFLID", [(360,1018),(222,1101),(500,1101),(360,1341),(222,1261),(500,1261)])]
    partial = [wheel[i] for i in (1,2,3,4)]
    state = recovery.WheelRecoveryState()
    bank = bank_first.BankFirstState(level=170, reference=image, wheel=wheel,
                                    attempts={"FILED":1}, confirmed={"DIED"})
    lex = Lexicon(["FILED","DIED","FIELD","LID"])
    assert state.prepare(image, partial, layout, [], lex, {}, level=170,
                         bank=bank, same_surface=lambda *args: True)
    assert state.letters == "DDEFIL" and state.attempts == {"FILED":1}
    assert not state.confirmed
    state.anchors = [(0,0,10)]*10
    state.attempts["FIELD"] = 1
    state.confirmed.add("LID")
    assert state.prepare(image, wheel, layout, [], lex, {}, level=170,
                         same_surface=lambda *args: True)
    assert state.attempts == {"FILED":1,"FIELD":1} and not state.confirmed
    assert state.prepare(image, wheel, layout, [], lex, {}, level=171,
                         bank=bank, same_surface=lambda *args: True)
    assert not state.attempts
