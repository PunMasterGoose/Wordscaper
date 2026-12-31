"""Home-screen recognition and post-word router regressions."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance
from wordscaper.vision import level_button as home


def capsule(label='LEVEL 245', y=1100, brightness=255):
    frame=Image.new('RGB',(720,1561),(30,40,60))
    draw=ImageDraw.Draw(frame)
    ink=(brightness,)*3
    draw.rounded_rectangle((190,y-42,530,y+42),radius=42,outline=ink,width=5)
    try:
        font=ImageFont.load_default(size=38)
    except TypeError:
        font=ImageFont.load_default()
    draw.text((360,y),label,font=font,fill=ink,anchor='mm')
    return frame


class LevelButtonTests(TestCase):
    def test_capsule_varied_positions_and_dimmed_outline(self):
        for y,brightness in ((900,255),(1100,255),(1320,255),(1120,182)):
            with self.subTest(y=y,brightness=brightness):
                im=np.asarray(capsule(y=y,brightness=brightness))[:,:,::-1].copy()
                with patch.object(home,'resolve_tesseract_cmd',return_value='tesseract'), \
                     patch.object(home,'_ocr',return_value='LEVEL245'):
                    result=home.detect_level_button(im,return_probe=True)
                self.assertIsNotNone(result.button)
                self.assertEqual(result.button.level,245)
                self.assertLessEqual(abs(result.button.center[1]-y),5)

    def test_partial_level_label_is_navigation_not_action(self):
        im=np.asarray(capsule('LEVEL'))[:,:,::-1].copy()
        with patch.object(home,'resolve_tesseract_cmd',return_value='tesseract'), \
             patch.object(home,'_ocr',return_value='LEVEL'):
            result=home.detect_level_button(im,return_probe=True)
        self.assertTrue(result.waiting_for_label)
        self.assertIsNone(result.button)

    def test_outline_without_readable_label_waits_without_tapping(self):
        im=np.asarray(capsule(''))[:,:,::-1].copy()
        with patch.object(home,'resolve_tesseract_cmd',return_value='tesseract'), \
             patch.object(home,'_ocr',return_value=''):
            result=home.detect_level_button(im,return_probe=True)
        self.assertTrue(result.waiting_for_label)
        self.assertIsNone(result.button)

    def test_unrelated_control_is_not_level_screen(self):
        im=np.asarray(capsule('CONTINUE'))[:,:,::-1].copy()
        with patch.object(home,'resolve_tesseract_cmd',return_value='tesseract'), \
             patch.object(home,'_ocr',return_value='CONTINUE'):
            result=home.detect_level_button(im,return_probe=True)
        self.assertFalse(result.waiting_for_label)
        self.assertIsNone(result.button)

    def test_no_capsule_no_level_button_from_plain_background(self):
        im=np.zeros((1561,720,3),np.uint8)
        with patch.object(home,'resolve_tesseract_cmd',return_value='tesseract'), \
             patch.object(home,'_ocr',side_effect=AssertionError('unnecessary OCR')):
            self.assertIsNone(home.detect_level_button(im))


def difficulty_capsule(label='LEVEL 204', y=1090, rim=(238,34,42), background=None):
    frame=(background.copy() if background is not None else
           Image.new('RGB',(720,1561),(240,230,135)))
    draw=ImageDraw.Draw(frame)
    # The footer is joined to the main control. It is not a separate
    # candidate and the tap must remain in the upper label capsule.
    draw.rounded_rectangle((232,y+17,488,y+97),radius=18,fill=rim)
    draw.rounded_rectangle((190,y-42,530,y+42),radius=42,fill=rim)
    draw.rounded_rectangle((201,y-32,519,y+32),radius=32,fill=(120,120,68))
    try:
        font=ImageFont.truetype('DejaVuSans-Bold.ttf',42)
    except OSError:
        font=ImageFont.load_default()
    draw.text((360,y),label,font=font,fill='white',anchor='mm')
    draw.text((360,y+65),'HARD',font=font,fill='white',anchor='mm')
    # Outer sparkles should not be treated as digits or punctuation.
    draw.ellipse((487,y+13,495,y+19),fill='white')
    draw.line((191,y-10,203,y-10),fill='white',width=3)
    return frame


class DifficultyButtonTests(TestCase):
    def test_colored_rims_and_footer(self):
        for rim in ((238,34,42),(165,45,210),(45,65,230)):
            for y in (970,1090,1260):
                with self.subTest(rim=rim,y=y):
                    im=np.asarray(difficulty_capsule(y=y,rim=rim))[:,:,::-1].copy()
                    self.assertTrue(home.level_screen_geometry_hint(im))
                    with patch.object(home,'resolve_tesseract_cmd',return_value='tesseract'), \
                         patch.object(home,'_ocr',return_value='LEVEL204'):
                        result=home.probe_level_screen(im)
                    self.assertEqual(result.button.level,204)
                    self.assertLessEqual(abs(result.button.center[1]-y),10)
                    self.assertLessEqual(abs(result.button.center[0]-360),10)

    def test_warm_pastel_scenery_does_not_extend_colored_rim(self):
        # A warm gradient on the left exceeds the OLD absolute channel
        # difference threshold even though it is much less saturated than
        # the button. Its pixels must not become part of the measured side.
        gradient=np.linspace((235,132,140),(155,118,150),720).astype(np.uint8)
        background=Image.fromarray(np.tile(gradient,(1561,1,1)))
        im=np.asarray(difficulty_capsule('LEVEL 226',background=background))[:,:,::-1].copy()
        boxes=home._colored_button_outlines(im)
        self.assertEqual(len(boxes),1)
        self.assertLessEqual(abs(boxes[0][0]-190),10)
        self.assertLessEqual(abs(boxes[0][2]-340),15)
        with patch.object(home,'resolve_tesseract_cmd',return_value='tesseract'), \
             patch.object(home,'_ocr',return_value='LEVEL226'):
            probe=home.probe_level_screen(im)
        self.assertEqual(probe.button.level,226)
        self.assertLessEqual(abs(probe.button.center[0]-360),10)

    def test_vivid_rim_isolated_from_chromatic_scenery(self):
        # An original blue-textured backdrop overlaps the broad chroma
        # mask, joining scenery to both sides of the magenta control.
        # The actual rim has a distinctly vivid, independent palette.
        h,w=1561,720
        background=np.full((h,w,3),(85,90,190),dtype=np.uint8)
        background[:,230:490]=(200,180,205)
        xx=np.arange(w); yy=np.arange(h)
        shade=(5*np.sin(xx[None,:]/11)+4*np.cos(yy[:,None]/15)).astype(np.int16)
        background=np.clip(background.astype(np.int16)+shade[:,:,None],0,255).astype(np.uint8)
        im=np.asarray(difficulty_capsule("LEVEL 481",rim=(211,0,248),
                      background=Image.fromarray(background)))[:,:,::-1].copy()
        x0,x1=round(w*.10),round(w*.90)
        y0,y1=round(h*.49),round(h*.91)
        b,g,r=im[y0:y1:2,x0:x1:2].astype(np.int16).transpose(2,0,1)
        peak=np.maximum(r,b)
        old=(peak>=120)&(peak-g>=70)
        self.assertFalse(home._colored_capsules(old,h,w,x0,y0,2))
        boxes=home._colored_button_outlines(im)
        self.assertEqual(len(boxes),1)
        self.assertLessEqual(abs(boxes[0][0]-190),5)
        self.assertLessEqual(abs(boxes[0][2]-340),5)
        with patch.object(home,'resolve_tesseract_cmd',return_value='tesseract'), \
             patch.object(home,'_ocr',return_value='LEVEL481.'):
            probe=home.probe_level_screen(im)
        self.assertEqual(probe.button.level,481)
        self.assertLessEqual(abs(probe.button.center[0]-360),5)

    def test_detached_sparkle_never_repairs_uncertain_digit_or_prefix(self):
        im=np.asarray(difficulty_capsule())[:,:,::-1].copy()
        for value in ("LEEL204.", "LEVEL2?4.", "LEVEL", "204."):
            with self.subTest(value=value), \
                 patch.object(home,'resolve_tesseract_cmd',return_value='tesseract'), \
                 patch.object(home,'_ocr',return_value=value):
                self.assertIsNone(home.probe_level_screen(im).button)

    def test_muted_rim_can_still_use_absolute_color_geometry(self):
        # Relative saturation deliberately excludes this subdued rim; the
        # existing geometry remains available when the strong mask is empty.
        im=np.asarray(difficulty_capsule(rim=(220,125,130)))[:,:,::-1].copy()
        with patch.object(home,'resolve_tesseract_cmd',return_value='tesseract'), \
             patch.object(home,'_ocr',return_value='LEVEL204'):
            probe=home.probe_level_screen(im)
        self.assertEqual(probe.button.level,204)

    def test_colored_control_requires_complete_level_number(self):
        im=np.asarray(difficulty_capsule('LEVEL'))[:,:,::-1].copy()
        with patch.object(home,'resolve_tesseract_cmd',return_value='tesseract'), \
             patch.object(home,'_ocr',return_value='LEVEL'):
            probe=home.probe_level_screen(im)
        self.assertIsNone(probe.button)
        self.assertTrue(probe.waiting_for_label)

    def test_colored_control_with_unrelated_label_never_tapped(self):
        im=np.asarray(difficulty_capsule('CONTINUE'))[:,:,::-1].copy()
        with patch.object(home,'resolve_tesseract_cmd',return_value='tesseract'), \
             patch.object(home,'_ocr',return_value='CONTINUE'):
            probe=home.probe_level_screen(im)
        self.assertIsNone(probe.button)
        self.assertFalse(probe.waiting_for_label)

    def test_dimmed_and_rescaled_label_uses_measured_text_contrast(self):
        cmd=home.resolve_tesseract_cmd(None,required=False)
        if not cmd:
            self.skipTest('Tesseract unavailable')
        frame=ImageEnhance.Brightness(difficulty_capsule()).enhance(.80).resize((540,1171))
        im=np.asarray(frame)[:,:,::-1].copy()
        probe=home.probe_level_screen(im,tesseract_cmd=cmd)
        self.assertIsNotNone(probe.button)
        self.assertEqual(probe.button.level,204)

    def test_damaged_level_prefix_is_wait_only_not_permission_to_tap(self):
        im=np.asarray(difficulty_capsule())[:,:,::-1].copy()
        with patch.object(home,'resolve_tesseract_cmd',return_value='tesseract'), \
             patch.object(home,'_ocr',return_value='LEEL226'):
            probe=home.probe_level_screen(im)
        self.assertIsNone(probe.button)
        self.assertTrue(probe.waiting_for_label)

    def test_solid_colored_panel_without_rim_is_not_home_geometry(self):
        frame=Image.new('RGB',(720,1561),(240,230,135))
        ImageDraw.Draw(frame).rounded_rectangle((190,1020,530,1150),radius=45,fill=(238,34,42))
        im=np.asarray(frame)[:,:,::-1].copy()
        self.assertFalse(home._colored_button_outlines(im))

    def test_real_ocr_difficulty_label_with_sparkles(self):
        cmd=home.resolve_tesseract_cmd(None,required=False)
        if not cmd:
            self.skipTest('Tesseract unavailable')
        im=np.asarray(difficulty_capsule())[:,:,::-1].copy()
        probe=home.probe_level_screen(im,tesseract_cmd=cmd)
        self.assertIsNotNone(probe.button)
        self.assertEqual(probe.button.level,204)


class HomeRouterTests(TestCase):
    def _run(self, *, completed=False):
        from wordscaper.device import runner
        puzzle=Image.new('RGB',(720,1561),(10,20,30))
        partial=capsule('LEVEL')
        ready=capsule('LEVEL 246')
        opened=Image.new('RGB',puzzle.size,(100,120,140))
        stop=Event()
        native=Mock()
        native.capture.side_effect=[puzzle,partial,ready]
        hotkeys=Mock(); hotkeys.wait_to_start.return_value=True
        button=home.LevelButton(246,(190,1058,340,84))
        def read(im,**kwargs):
            if np.array_equal(im,np.asarray(partial)):
                assert kwargs.get('return_probe')
                return home.LevelScreenProbe(waiting_for_label=True)
            if np.array_equal(im,np.asarray(ready)):
                assert kwargs.get('return_probe')
                return home.LevelScreenProbe(button,True)
            return None
        def play(device,frame,entries,state,**kwargs):
            state.entry={'level':244,'answers':['CAT']}
            state.level=244
            state.reference=np.asarray(puzzle)
            state.completed=completed
            return True,True,frame
        bank=Mock(side_effect=play)
        def open_button(device,frame,**kwargs):
            self.assertIs(frame,ready)
            self.assertEqual(kwargs['button'],button)
            self.assertTrue(kwargs['already_scanned'])
            stop.set()
            return opened,246
        open_level=Mock(side_effect=open_button)
        entry=Mock(return_value=None)
        grid=Mock(side_effect=AssertionError('navigation must never enter grid analysis'))
        red=Mock(return_value=None)
        with TemporaryDirectory() as td:
            root=Path(td); dictionary=root/'dict.txt'; dictionary.write_text('CAT\n')
            args=SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                                 max_solutions=25,tesseract_cmd=None)
            with patch.multiple(runner,Hotkeys=Mock(return_value=hotkeys),
                    DIAGNOSTICS=root/'diag',load_answer_bank=Mock(return_value=[]),
                    detect_circled_close=Mock(return_value=None),red_boxes=Mock(return_value=[]),
                    red_timer=Mock(return_value=False),red_layout=red,
                    special_screen_hints=Mock(return_value=(False,False)),
                    word_drop_entry=entry,word_drop_count=Mock(return_value=None),
                    completion_level=Mock(return_value=None),detect_level_button=Mock(side_effect=read),
                    pil_to_bgr=Mock(side_effect=np.asarray),same_identity=Mock(return_value=True),
                    level_screen_geometry_hint=Mock(return_value=True),
                    clear_popups=Mock(side_effect=lambda n,f,**k:f),play_bank_first=bank,
                    analyze_image=grid,open_level_if_visible=open_level,
                    wait_for_recovery=Mock()):
                runner.run_interactive(native,args,stop)
        bank.assert_called_once()
        red.assert_called_once()
        grid.assert_not_called()
        open_level.assert_called_once()
        self.assertFalse(any(call.args[0] is ready for call in entry.call_args_list),
                         "verified numbered button should skip speculative bonus OCR")
        self.assertEqual(native.capture.call_count,3)

    def test_home_preempts_stale_cached_crossword_and_waits_for_label(self):
        self._run()

    def test_visible_home_level_recovers_from_stale_predicted_next_level(self):
        self._run(completed=True)

    def test_button_changed_before_tap_is_not_clicked(self):
        from wordscaper.device import runner
        native=Mock();first=capsule();native.capture.return_value=first
        seen=home.LevelButton(245,(190,1058,340,84))
        changed=home.LevelButton(246,(190,1058,340,84))
        with patch.object(runner,'detect_level_button',return_value=changed), \
             patch.object(runner,'pil_to_bgr',side_effect=np.asarray):
            with self.assertRaisesRegex(ValueError,'Level button changed'):
                runner.open_level_if_visible(native,first,guard=lambda:None,button=seen)
        native.tap.assert_not_called()

    def test_unresponsive_level_uses_bounded_distinct_contacts_and_pauses(self):
        from wordscaper.device import runner
        frame=capsule('LEVEL 316')
        button=home.LevelButton(316,(190,1058,340,84))
        native=Mock(supports_held_tap=True)
        native.capture.return_value=frame
        clock=[0.0]
        def fresh(*args,**kwargs):
            clock[0]+=4
            return frame.copy()
        native.capture_fresh.side_effect=fresh
        retry=runner.LevelOpenRetry()
        with TemporaryDirectory() as td, \
             patch.multiple(runner,DIAGNOSTICS=Path(td),
                            detect_level_button=Mock(return_value=button),
                            pil_to_bgr=Mock(side_effect=np.asarray)), \
             patch.object(runner.time,'monotonic',side_effect=lambda:clock[0]), \
             patch.object(runner.cv2,'absdiff',side_effect=lambda a,b:np.abs(a.astype(int)-b.astype(int)),create=True):
            for _ in range(2):
                with self.assertRaisesRegex(ValueError,'did not open'):
                    runner.open_level_if_visible(native,frame,guard=lambda:None,button=button,retry_state=retry)
            with self.assertRaises(runner.PauseRequested):
                runner.open_level_if_visible(native,frame,guard=lambda:None,button=button,retry_state=retry)
            self.assertTrue((Path(td)/'home_input_stall.png').is_file())
            self.assertTrue((Path(td)/'home_input_stall.json').is_file())
        self.assertEqual(native.tap.call_count,3)
        first,second,third=native.tap.call_args_list
        self.assertEqual(first.args[1],button.center)
        self.assertEqual(first.kwargs,{})
        self.assertEqual(second.args[1],button.center)
        self.assertEqual(second.kwargs,{'hold':.15})
        self.assertGreater(third.args[1][0],button.center[0])
        self.assertEqual(third.kwargs,{'hold':.20})
        self.assertEqual(retry.profile(home.LevelButton(317,button.bounds),native),(button.center,{}))
        self.assertEqual(retry.failures,0)

    def test_held_contact_has_stationary_move_and_releases(self):
        from wordscaper.device.native_transport import NativeIOS
        device=NativeIOS(None,None,None,('start','move','end'))
        device.send=Mock()
        frame=Image.new('RGB',(100,200))
        with patch('wordscaper.device.native_transport.time.sleep'):
            device.tap(frame,(50,100),hold=.15)
            self.assertEqual([call.args for call in device.send.call_args_list],
                             [((.5,.5),'start'),((.5,.5),'move'),((.5,.5),'end')])
            device.send.reset_mock()
            device.tap(frame,(50,100))
            self.assertEqual([call.args[1] for call in device.send.call_args_list],['start','end'])

    def test_retry_resets_once_a_verified_entrance_transitions(self):
        from wordscaper.device import runner
        frame=capsule('LEVEL 316')
        opened=Image.new('RGB',frame.size,(200,200,180))
        button=home.LevelButton(316,(190,1058,340,84))
        native=Mock(supports_held_tap=True)
        native.capture.side_effect=[frame,opened]
        native.capture_fresh.side_effect=[opened,None]
        retry=runner.LevelOpenRetry()
        retry.level,retry.failures=316,1
        with patch.multiple(runner,detect_level_button=Mock(side_effect=[button,None]),
                            pil_to_bgr=Mock(side_effect=np.asarray)), \
             patch.object(runner.time,'sleep'), \
             patch.object(runner.cv2,'absdiff',side_effect=lambda a,b:np.abs(a.astype(int)-b.astype(int)),create=True):
            result,level=runner.open_level_if_visible(native,frame,guard=lambda:None,button=button,retry_state=retry)
        self.assertIs(result,opened)
        self.assertEqual(level,316)
        self.assertEqual(retry.failures,0)
        self.assertIsNone(retry.level)
        self.assertEqual(native.tap.call_args.kwargs,{'hold':.15})


class AmbiguousHomeRecoveryTests(TestCase):
    def test_retained_event_board_overrules_unreadable_outline_without_fresh_seeds(self):
        from wordscaper.device import runner
        from wordscaper.vision import red_crossword as red
        from test_violet_numbered_crossword import VioletBoardTests
        puzzle=VioletBoardTests().sample()
        next_frame=puzzle.copy()
        layout=red.red_layout(puzzle,timed=False)
        self.assertIsNotNone(layout)
        stop=Event()
        native=Mock()
        native.capture.side_effect=[puzzle,next_frame]
        hotkeys=Mock(); hotkeys.wait_to_start.return_value=True
        def play(device,frame,measured,state,**kwargs):
            if frame is puzzle:
                state.observe(measured,"ACRT")
                state.reference=np.asarray(puzzle)
                state.wheel=[SimpleNamespace(letter=c) for c in "ACRT"]
            else:
                self.assertIs(frame,next_frame)
                self.assertEqual(len(measured.tiles),len(layout.tiles))
                stop.set()
            return True,frame
        play_event=Mock(side_effect=play)
        clear=Mock(side_effect=lambda n,f,**k:f)
        with TemporaryDirectory() as td:
            root=Path(td); dictionary=root/'dict.txt'; dictionary.write_text('CAT\n')
            args=SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                                 max_solutions=25,tesseract_cmd=None)
            with patch.multiple(runner,Hotkeys=Mock(return_value=hotkeys),
                    DIAGNOSTICS=root/'diag',load_answer_bank=Mock(return_value=[]),
                    detect_circled_close=Mock(return_value=None),
                    red_boxes=Mock(side_effect=lambda f: [(0,0,1,1)]*3 if f is puzzle else []),
                    red_timer=Mock(return_value=False),
                    red_layout=Mock(side_effect=lambda f,**k:layout if f is puzzle else None),
                    special_screen_hints=Mock(return_value=(False,False)),
                    word_drop_entry=Mock(return_value=None),word_drop_count=Mock(return_value=None),
                    completion_level=Mock(return_value=None),
                    detect_level_button=Mock(side_effect=[home.LevelScreenProbe(),
                                                         home.LevelScreenProbe(waiting_for_label=True)]),
                    pil_to_bgr=Mock(side_effect=np.asarray),
                    _same_play_surface=Mock(return_value=True),
                    level_screen_geometry_hint=Mock(return_value=True),
                    clear_popups=clear,play_red_crossword=play_event,
                    open_level_if_visible=Mock(side_effect=AssertionError("no verified button")),
                    wait_for_recovery=Mock()):
                runner.run_interactive(native,args,stop)
        self.assertEqual(play_event.call_count,2)
        clear.assert_not_called()

    def test_global_watchdog_bounds_indefinite_ambiguous_home_wait(self):
        from wordscaper.device import runner
        frame=capsule('')
        stop=Event()
        native=Mock();native.capture.return_value=frame
        hotkeys=Mock();hotkeys.wait_to_start.side_effect=[True,False]
        now=[0.0]
        def wait(*args,**kwargs):
            now[0]+=50
        with TemporaryDirectory() as td:
            root=Path(td); dictionary=root/'dict.txt'; dictionary.write_text('CAT\n')
            args=SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                                 max_solutions=25,tesseract_cmd=None)
            with patch.multiple(runner,Hotkeys=Mock(return_value=hotkeys),
                    DIAGNOSTICS=root/'diag',load_answer_bank=Mock(return_value=[]),
                    detect_circled_close=Mock(return_value=None),red_boxes=Mock(return_value=[]),
                    red_timer=Mock(return_value=False),red_layout=Mock(return_value=None),
                    special_screen_hints=Mock(return_value=(False,False)),
                    word_drop_entry=Mock(return_value=None),word_drop_count=Mock(return_value=None),
                    completion_level=Mock(return_value=None),
                    detect_level_button=Mock(return_value=home.LevelScreenProbe(waiting_for_label=True)),
                    pil_to_bgr=Mock(side_effect=np.asarray),
                    level_screen_geometry_hint=Mock(return_value=True),
                    clear_popups=Mock(side_effect=lambda n,f,**k:f),
                    open_level_if_visible=Mock(side_effect=AssertionError("no verified button")),
                    wait_for_recovery=Mock(side_effect=wait)), \
                 patch.object(runner.time,'monotonic',side_effect=lambda:now[0]):
                runner.run_interactive(native,args,stop)
            self.assertTrue((root/'diag'/'recovery_stall.png').is_file())
            self.assertTrue((root/'diag'/'recovery_stall.json').is_file())
            self.assertFalse(args._perpetual_active)
        self.assertEqual(native.capture.call_count,3)
        native.tap.assert_not_called()

    def test_bank_handoff_retains_catalog_wheel_and_skips_expensive_navigation(self):
        from wordscaper.device import runner
        from test_red_batch import two_rows
        from wordscaper.vision import red_crossword as red
        from dataclasses import replace
        layout,initial,one,_,_,wheel=two_rows()
        layout.tiles={c:replace(t,filled=(c.row==0)) for c,t in layout.tiles.items()}
        stop=Event()
        native=Mock();native.capture.side_effect=[initial,one]
        hotkeys=Mock();hotkeys.wait_to_start.return_value=True
        entry={"level":801,"wheel":"ACT","answers":["CAT","ACT"]}
        def play_bank(device,frame,entries,state,**kwargs):
            state.entry=entry
            state.level=801
            state.reference=np.asarray(initial)
            state.wheel=list(wheel)
            return True,True,one
        def play_event(device,frame,measured,state,**kwargs):
            self.assertIs(frame,one)
            self.assertEqual(state.level,801)
            self.assertEqual(state.wheel,wheel)
            self.assertTrue(state.level_checked)
            self.assertTrue(state.require_level)
            self.assertFalse(state.confirmed)
            stop.set()
            return True,frame
        close=Mock(return_value=None)
        home_probe=Mock(return_value=home.LevelScreenProbe())
        bank=Mock(side_effect=play_bank)
        event=Mock(side_effect=play_event)
        with TemporaryDirectory() as td:
            root=Path(td);dictionary=root/'dict.txt';dictionary.write_text('CAT\nACT\n')
            args=SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                                 max_solutions=25,tesseract_cmd=None)
            with patch.multiple(runner,Hotkeys=Mock(return_value=hotkeys),
                    DIAGNOSTICS=root/'diag',load_answer_bank=Mock(return_value=[entry]),
                    detect_circled_close=close,
                    red_boxes=Mock(side_effect=lambda f:[(1,1,1,1)]*3 if f is one else []),
                    red_timer=Mock(return_value=False),
                    red_layout=Mock(side_effect=lambda f,**k:layout if f is one else None),
                    special_screen_hints=Mock(return_value=(False,False)),
                    word_drop_entry=Mock(return_value=None),word_drop_count=Mock(return_value=None),
                    completion_level=Mock(return_value=None),detect_level_button=home_probe,
                    pil_to_bgr=Mock(side_effect=np.asarray),_same_play_surface=Mock(return_value=True),
                    valid_wheel_ring=Mock(return_value=True),
                    level_screen_geometry_hint=Mock(return_value=True),
                    clear_popups=Mock(side_effect=lambda n,f,**k:f),play_bank_first=bank,
                    play_red_crossword=event,wait_for_recovery=Mock()):
                runner.run_interactive(native,args,stop)
        close.assert_called_once_with(initial)
        self.assertEqual(home_probe.call_count,1)
        bank.assert_called_once()
        event.assert_called_once()


def test_beach_home_with_mascot_and_butterfly():
    import json
    import os
    import zipfile
    import pytest

    path = os.getenv("WORDSCAPER_BEACH_ZIP")
    if not path:
        pytest.skip("Set WORDSCAPER_BEACH_ZIP to the level 850 session")
    with zipfile.ZipFile(path) as z:
        frames = json.loads(z.read("session.json"))["frames"]
        for i in (0,len(frames)//2,-1):
            with z.open(frames[i]["path"]) as file:
                image = np.asarray(Image.open(file).convert("RGB"))[:,:,::-1].copy()
            assert home.home_landmarks(image)
            with patch.object(home,"_home_logo",return_value=False):
                button = home.detect_level_button(image)
            assert button and button.level==850
            assert abs(button.center[0]-360)<8 and abs(button.center[1]-1095)<8
        # Removing the central disc leaves two icons, insufficient evidence.
        masked = image.copy()
        masked[1200:1410,300:420] = 255
        assert not home.home_landmarks(masked)
        # Landmarks alone cannot authorize a tap.
        image[1030:1140,180:540] = 90
        assert home.detect_level_button(image) is None
