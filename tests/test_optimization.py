"""Frame-scoped routing and cross-solver retry/history regressions."""
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from wordscaper.device import bank_first
from wordscaper.solver.lexicon import Lexicon
from wordscaper.vision.observation import FrameObservation


def test_observation_caches_negative_results_and_errors_only_on_same_capture():
    frame = object()
    convert = Mock(return_value=object())
    observation = FrameObservation(frame,convert)
    assert observation.image is observation.image
    convert.assert_called_once_with(frame)
    read = Mock(return_value=None)
    assert observation.read("level",read) is None
    assert observation.read("level",read) is None
    read.assert_called_once()
    failure = Mock(side_effect=ValueError("unstable grid"))
    for _ in range(2):
        try:
            observation.read("grid",failure)
        except ValueError:
            pass
        else:
            raise AssertionError("grid error not propagated")
    failure.assert_called_once()
    assert observation.hits == 3
    other = FrameObservation(object(),convert)
    assert not other.accepts(frame)
    other.read("level",read)
    assert read.call_count == 2


def test_dictionary_cache_preserves_duplicates_and_isolation():
    lexicon = Lexicon(["BAR","BARS","BRASS","BASS","RAB","PASS"])
    candidates = lexicon.candidates("SSRAB",5)
    assert candidates == ["BRASS"]
    candidates.clear()
    assert lexicon.candidates("ABRSS",5) == ["BRASS"]
    assert len(lexicon._candidate_cache) == 1
    assert lexicon.candidates("ABRS",5) == []


def test_attempt_history_merges_maximum_and_resets_changed_routes():
    img = np.zeros((100,100,3),np.uint8)
    anchors = [(20,20,5),(40,20,5),(20,40,5),(40,40,5)]
    wheel = [SimpleNamespace(letter=c,center=(x,80)) for c,x in zip("BARS",(20,40,60,80))]
    history = bank_first.VerifiedBoardWords()
    same_surface = lambda *a: True
    history.merge(img,wheel,anchors,{"BAR"},{"BARS":1},same_surface)
    history.merge(img.copy(),wheel,anchors,{"RAB"},{"BARS":2,"ABS":1,"ARS":1},same_surface)
    assert history.matching(img,same_surface) == {"BAR","RAB"}
    assert history.matching_attempts(img,same_surface,wheel) == {"BARS":2,"ABS":1,"ARS":1}
    changed = [SimpleNamespace(letter="P",center=wheel[0].center),*wheel[1:]]
    assert history.matching_attempts(img,same_surface,changed) == {"ARS":1}
    assert history.matching_attempts(img,lambda *a:False,wheel) == {}
    history.reset()
    assert history.matching(img,same_surface) == set()


def test_bank_fallback_changed_frame_is_classified_before_analysis(tmp_path):
    from wordscaper.device import runner
    normal = Image.new("RGB",(720,1561),(20,40,60))
    changed = Image.new("RGB",normal.size,(200,100,60))
    dictionary = tmp_path/"dictionary.txt"
    dictionary.write_text("CAT\n",encoding="utf-8")
    args = SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                           max_solutions=25,tesseract_cmd=None)
    native = Mock()
    native.capture.side_effect = [normal,changed]
    stop = Event()
    hotkeys = Mock()
    hotkeys.wait_to_start.return_value = True
    tile = SimpleNamespace(filled=False)
    red_layout = SimpleNamespace(tiles={0:tile})
    def red_play(*a,**k):
        stop.set()
        return True,changed
    bank = Mock(return_value=(False,False,changed))
    red = Mock(side_effect=lambda frame,**k:red_layout if frame is changed else None)
    analysis = Mock(side_effect=AssertionError("stale route used changed frame"))
    with patch.multiple(runner,Hotkeys=Mock(return_value=hotkeys),
          DIAGNOSTICS=tmp_path/"diagnostics",load_answer_bank=Mock(return_value=[]),
          detect_circled_close=Mock(return_value=None),red_layout=red,
          play_red_crossword=Mock(side_effect=red_play),special_screen_hints=Mock(return_value=(False,False)),
          word_drop_entry=Mock(return_value=None),word_drop_count=Mock(return_value=None),
          completion_level=Mock(return_value=None),detect_level_button=Mock(return_value=None),
          pil_to_bgr=Mock(side_effect=np.asarray),clear_popups=Mock(side_effect=lambda n,f,**k:f),
          play_bank_first=bank,analyze_image=analysis,wait_for_recovery=Mock()):
        runner.run_interactive(native,args,stop)
    bank.assert_called_once()
    analysis.assert_not_called()
    assert red.call_count == 2


def test_shared_strict_wheel_prevents_second_ocr_on_catalog_miss(tmp_path):
    from wordscaper.vision import analyze, wheel
    frame = object()
    image = np.zeros((1561,720,3),np.uint8)
    observation = FrameObservation(frame,lambda _:image)
    # A catalog miss with no ring must not repeat wheel OCR in geometry.
    read = Mock(return_value=[])
    with patch.object(bank_first,"detect_level",return_value=None),patch.object(bank_first,"detect_wheel_letters",read):
        assert bank_first.play_bank_first(Mock(),frame,[],bank_first.BankFirstState(),
            guard=lambda:None,tesseract_cmd=None,to_bgr=lambda _:image,
            same_surface=lambda *a:True,build_path=None,completion_level=None,
            observation=observation) == (False,False,frame)
    with patch.object(analyze,"detect_wheel_letters",side_effect=AssertionError("duplicate OCR")):
        try:
            analyze.analyze_image(image,tmp_path/"dict.txt",require_complete_wheel=True,observation=observation)
        except wheel.NoPlayableWheel:
            pass
        else:
            raise AssertionError("incomplete ring accepted")
    read.assert_called_once()


def test_opened_level_always_goes_through_screen_router(tmp_path):
    from wordscaper.device import runner
    home = Image.new("RGB",(720,1561),(20,40,60))
    opened = Image.new("RGB",home.size,(200,100,60))
    dictionary = tmp_path/"dictionary.txt"
    dictionary.write_text("CAT\n",encoding="utf-8")
    args = SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                           max_solutions=25,tesseract_cmd=None)
    native = Mock()
    native.capture.side_effect = [home,opened]
    stop = Event()
    hotkeys = Mock()
    hotkeys.wait_to_start.return_value = True
    red_layout = SimpleNamespace(tiles={0:SimpleNamespace(filled=False)})
    red = Mock(side_effect=lambda frame,**k:red_layout if frame is opened else None)
    def red_play(*a,**k):
        stop.set()
        return True,opened
    bank = Mock(side_effect=AssertionError("opened event entered regular solver"))
    with patch.multiple(runner,Hotkeys=Mock(return_value=hotkeys),
          DIAGNOSTICS=tmp_path/"diagnostics",load_answer_bank=Mock(return_value=[]),
          detect_circled_close=Mock(return_value=None),red_layout=red,
          play_red_crossword=Mock(side_effect=red_play),special_screen_hints=Mock(return_value=(False,False)),
          word_drop_entry=Mock(return_value=None),word_drop_count=Mock(return_value=None),
          completion_level=Mock(return_value=None),
          detect_level_button=Mock(side_effect=lambda im,**k:SimpleNamespace(level=98) if np.array_equal(im,np.asarray(home)) else None),
          pil_to_bgr=Mock(side_effect=np.asarray),open_level_if_visible=Mock(return_value=(opened,98)),
          clear_popups=Mock(side_effect=lambda n,f,**k:f),play_bank_first=bank,
          wait_for_recovery=Mock()):
        runner.run_interactive(native,args,stop)
    bank.assert_not_called()
    assert red.call_count == 2
    assert native.capture.call_count == 2


def test_red_evidence_preempts_cached_regular_and_blocks_unstable_layout(tmp_path):
    from wordscaper.device import runner
    normal=Image.new("RGB",(720,1561),(20,40,60))
    event=Image.new("RGB",normal.size,(200,100,60))
    dictionary=tmp_path/"dictionary.txt"
    dictionary.write_text("CAT\n",encoding="utf-8")
    args=SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                         max_solutions=25,tesseract_cmd=None)
    native=Mock()
    native.capture.side_effect=[normal,event]
    stop=Event()
    hotkeys=Mock()
    hotkeys.wait_to_start.return_value=True
    def first_bank(native,frame,entries,state,**kwargs):
        state.entry={"answers":["CAT"]}
        state.level=43
        state.reference=np.asarray(normal)
        return True,False,frame
    bank=Mock(side_effect=first_bank)
    pauses=[]
    def wait(*a,**k):
        pauses.append(1)
        if len(pauses)>=2:
            stop.set()
    with patch.multiple(runner,Hotkeys=Mock(return_value=hotkeys),
          DIAGNOSTICS=tmp_path/"diagnostics",load_answer_bank=Mock(return_value=[]),
          detect_circled_close=Mock(return_value=None),
          red_boxes=Mock(side_effect=lambda im:[(1,1,70,70)]*3 if im is event else []),
          red_timer=Mock(return_value=False),red_layout=Mock(return_value=None),
          special_screen_hints=Mock(return_value=(False,False)),
          word_drop_entry=Mock(return_value=None),word_drop_count=Mock(return_value=None),
          completion_level=Mock(return_value=None),detect_level_button=Mock(return_value=None),
          same_identity=Mock(return_value=True),pil_to_bgr=Mock(side_effect=np.asarray),
          clear_popups=Mock(side_effect=lambda n,f,**k:f),play_bank_first=bank,
          analyze_image=Mock(side_effect=AssertionError("event fell into regular analysis")),
          wait_for_recovery=Mock(side_effect=wait)):
        runner.run_interactive(native,args,stop)
    bank.assert_called_once()
    assert native.capture.call_count==2
