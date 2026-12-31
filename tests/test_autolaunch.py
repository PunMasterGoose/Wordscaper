"""Unit and integration coverage for the reusable AutoLaunch startup path."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import ModuleType, SimpleNamespace
import sys
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch, sentinel

from PIL import Image
import numpy as np

from phonebotcore import AutoLaunch, GameTarget, launch_game, wait_for_game


TARGET = GameTarget("Wordscapes", "com.peoplefun.wordcross")


class PolicyTest(TestCase):
    def test_standby_never_starts_without_f12(self):
        state = AutoLaunch(TARGET)
        self.assertTrue(state.needs_launch(False))
        self.assertFalse(state.finish_launch(True, False))
        self.assertFalse(state.consume_start())
        self.assertFalse(state.needs_launch(False))

    def test_autostart_once_and_paused_reconnect(self):
        state = AutoLaunch(TARGET, autostart=True)
        self.assertFalse(state.finish_launch(True, False))
        self.assertTrue(state.needs_launch(False))  # transport lost before starting
        self.assertTrue(state.consume_start())
        self.assertFalse(state.consume_start())
        self.assertFalse(state.needs_launch(False)) # pause
        self.assertTrue(state.needs_launch(True))   # active reconnect
        self.assertTrue(state.finish_launch(True, True))
        self.assertFalse(state.consume_start())

    def test_unverified_screen_disarms_initial_start_and_resume(self):
        state = AutoLaunch(TARGET, autostart=True)
        self.assertFalse(state.finish_launch(False, False))
        self.assertFalse(state.consume_start())
        self.assertFalse(state.finish_launch(False, True))
        self.assertFalse(state.needs_launch(False))

    def test_wait_for_fresh_game_frame(self):
        first, ready = object(), object()
        capture = Mock(side_effect=[None,ready])
        recognize = Mock(side_effect=[None,"Level 236"])
        self.assertEqual(wait_for_game(first,capture,recognize,timeout=2),"Level 236")
        self.assertEqual(recognize.call_count,2)
        self.assertEqual(capture.call_args_list[0].args,(first,))
        self.assertEqual(capture.call_args_list[1].args,(first,))

    def test_cancelled_or_timeout_is_not_ready(self):
        recognize = Mock(return_value="must not read")
        self.assertIsNone(wait_for_game(object(),Mock(),recognize,cancelled=lambda:True))
        self.assertIsNone(wait_for_game(object(),Mock(),recognize,timeout=0))
        recognize.assert_not_called()


class LaunchServiceTest(IsolatedAsyncioTestCase):
    async def test_existing_game_is_never_killed(self):
        service = Mock()
        service.launch_application = AsyncMock(return_value={"processToken": 1})
        context = Mock()
        context.__aenter__ = AsyncMock(return_value=service)
        context.__aexit__ = AsyncMock(return_value=None)
        factory = Mock(return_value=context)
        await launch_game(sentinel.rsd,TARGET,service_factory=factory)
        factory.assert_called_once_with(sentinel.rsd)
        service.launch_application.assert_awaited_once_with(TARGET.bundle_id,kill_existing=False)
        context.__aexit__.assert_awaited_once()

    async def test_launch_is_bounded(self):
        service = Mock()
        service.launch_application = AsyncMock(side_effect=lambda *a,**k:None)
        async def slow(*a,**k):
            await asyncio.sleep(10)
        service.launch_application.side_effect = slow
        context = Mock()
        context.__aenter__ = AsyncMock(return_value=service)
        context.__aexit__ = AsyncMock(return_value=None)
        with self.assertRaises(asyncio.TimeoutError):
            await launch_game(sentinel.rsd,TARGET,service_factory=Mock(return_value=context),timeout=.02)


class CLIStartupTest(TestCase):
    def test_native_port_defaults_to_automatic_and_preserves_override(self):
        from wordscaper.cli import build_parser
        self.assertEqual(build_parser().parse_args(["ios"]).ios_port, 0)
        self.assertEqual(build_parser().parse_args(["ios", "--port", "8765"]).ios_port, 8765)

    def test_cli_modes_and_preflight_order(self):
        from wordscaper import cli
        for flags,mode in (([],None),(["--autolaunch"],False),(["--standby"],False),
                           (["--autolaunch","--autostart"],True),(["--autostart"],True)):
            with self.subTest(flags=flags):
                calls=[]
                def preflight(**kw):
                    calls.append(("dns",kw))
                    return True
                def native(args):
                    calls.append(("native",args.startup))
                with patch("wordscaper.phone_network_bridge.preflight",side_effect=preflight), \
                     patch("wordscaper.device.native_ios.run_native",side_effect=native):
                    self.assertEqual(cli.main(["ios",*flags]),0)
                self.assertEqual(calls[0],("dns",{"skip":False,"enable_filter":mode is not None}))
                self.assertEqual(calls[1][0],"native")
                if mode is None:
                    self.assertIsNone(calls[1][1])
                else:
                    self.assertEqual(calls[1][1].target,TARGET)
                    self.assertEqual(calls[1][1].autostart,mode)

    def test_failed_dns_never_connects_or_launches(self):
        from wordscaper import cli
        with patch("wordscaper.phone_network_bridge.preflight",return_value=False), \
             patch("wordscaper.device.native_ios.run_native") as native:
            self.assertEqual(cli.main(["ios","--autostart"]),2)
        native.assert_not_called()


class NativeSessionTest(IsolatedAsyncioTestCase):
    async def _run(self, *, mode, launch_error=False, recognized="Level 236 home button",
                   reconnect=None, controls=None):
        from wordscaper.device import native_ios, runner
        calls=[]
        ports={}
        frame=Mock(width=720,height=1561)
        class Tunnel:
            def __init__(self, **kwargs): pass
            async def __aenter__(self): return sentinel.rsd
            async def __aexit__(self,*a): pass
        class HID:
            def __init__(self,rsd): pass
            async def __aenter__(self): return sentinel.hid
            async def __aexit__(self,*a): pass
        class Server:
            def __init__(self,rsd,**kwargs): ports["server"] = kwargs["http_port"]
            async def serve(self): await asyncio.Future()
        class Reader:
            def __init__(self,*a,**k):
                ports["reader"] = a[0]
                self.stop=Event()
            def start(self): calls.append("video")
            def capture(self,*a): return frame
            def close(self): pass
        modules={}
        for name, attrs in (
            ("pymobiledevice3.remote.userspace_tunnel",{"UserspaceRsdTunnel":Tunnel}),
            ("pymobiledevice3.remote.core_device.screen_stream",{"ScreenStreamServer":Server}),
            ("pymobiledevice3.remote.core_device.hid_service",{"IndigoHIDService":HID,
                  "DIGITIZER_EVENT_START":0,"DIGITIZER_EVENT_POSITION":1,"DIGITIZER_EVENT_END":2}),
            ("av",{}),
        ):
            module=ModuleType(name)
            module.__dict__.update(attrs)
            modules[name]=module
        async def launch(rsd,target):
            calls.append("launch")
            self.assertIs(rsd,sentinel.rsd)
            self.assertEqual(target,TARGET)
            if launch_error:
                raise RuntimeError("service unavailable")
        def verify(*a,**kw):
            calls.append("verify")
            return recognized
        def play(native,args,stop):
            calls.append("worker")
        state=AutoLaunch(TARGET,autostart=mode)
        if reconnect is not None:
            state.finish_launch(True,False)
            state.consume_start()
        args=SimpleNamespace(ios_udid=None,ios_port=0,ios_width=720,
                             tesseract_cmd=None,startup=state,
                             _perpetual_active=bool(reconnect))
        args._answer_controls = controls
        keys=Mock(); keys.stopped.return_value=False
        with patch.dict(sys.modules,modules), \
             patch.object(native_ios,"VideoReader",Reader), \
             patch.object(native_ios,"Hotkeys",return_value=keys), \
             patch.object(native_ios,"Path"), \
             patch("phonebotcore.launch_game",side_effect=launch), \
             patch("phonebotcore.wait_for_game",side_effect=verify), \
             patch.object(runner,"run_interactive",side_effect=play):
            await native_ios.run_session(args)
        self.assertGreater(ports["reader"], 0)
        self.assertEqual(ports["reader"], ports["server"])
        self.assertEqual(args.ios_port, 0)
        return calls,state,args

    async def test_buffered_start_only_survives_verified_standby(self):
        for mode,screen,discard in [(False,"home",False),(False,None,True),(True,"home",True)]:
            controls=Mock()
            controls.stopped.return_value=False
            await self._run(mode=mode,recognized=screen,controls=controls)
            self.assertEqual(controls.f12_pressed.call_count,int(discard))

    async def test_launch_then_video_then_verified_autostart(self):
        calls,state,args=await self._run(mode=True)
        self.assertEqual(calls,["launch","video","verify","worker"])
        self.assertTrue(state.consume_start())

    async def test_standby_and_unknown_screen(self):
        calls,state,args=await self._run(mode=False)
        self.assertEqual(calls,["launch","video","verify","worker"])
        self.assertFalse(state.consume_start())
        calls,state,args=await self._run(mode=True,recognized=None)
        self.assertFalse(state.consume_start())
        self.assertFalse(args._perpetual_active)

    async def test_failed_launch_is_manual_standby(self):
        calls,state,args=await self._run(mode=True,launch_error=True)
        self.assertEqual(calls,["launch","video","worker"])
        self.assertFalse(state.consume_start())

    async def test_reconnect_only_opens_if_active(self):
        calls,state,args=await self._run(mode=True,reconnect=True)
        self.assertEqual(calls,["launch","video","verify","worker"])
        self.assertTrue(args._perpetual_active)
        calls,state,args=await self._run(mode=True,reconnect=False)
        self.assertEqual(calls,["video","worker"])
        self.assertFalse(state.consume_start())


class StartupScreenTest(TestCase):
    def test_positive_home_control_only(self):
        from wordscaper.vision import startup
        frame=Image.new("RGB",(720,1561))
        with patch.multiple(startup,word_drop_entry=Mock(return_value=None),
            detect_level_button=Mock(return_value=SimpleNamespace(level=236))):
            self.assertEqual(startup.game_screen_ready(frame),"Level 236 home button")

    def test_unrelated_screen_and_false_level_header_do_not_start(self):
        from wordscaper.vision import startup
        frame=Image.new("RGB",(720,1561))
        with patch.multiple(startup,word_drop_entry=Mock(return_value=None),
            detect_level_button=Mock(return_value=None),prize_dash_panel=Mock(return_value=None),
            detect_level=Mock(return_value=236),detect_wheel_letters=Mock(return_value=[]),
            word_drop_count=Mock(return_value=None),red_layout=Mock(return_value=None)), \
            patch("wordscaper.device.runner.completion_level",return_value=None):
            self.assertIsNone(startup.game_screen_ready(frame))


class RunnerAutoStartTest(TestCase):
    def test_runner_starts_without_f12_once(self):
        from wordscaper.device import runner
        frame=Image.new("RGB",(720,1561))
        stop=Event()
        device=Mock(); device.capture.return_value=frame
        keys=Mock(); keys.stopped.return_value=False
        keys.wait_to_start.return_value=False
        state=AutoLaunch(TARGET,autostart=True)
        state.finish_launch(True,False)
        bank=Mock(side_effect=lambda *a,**k:(stop.set() or (True,True,frame)))
        with TemporaryDirectory() as td:
            root=Path(td); dictionary=root/"dict.txt"; dictionary.write_text("CAT\n")
            args=SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                                 tesseract_cmd=None,startup=state)
            with patch.multiple(runner,Hotkeys=Mock(return_value=keys),
                 DIAGNOSTICS=root/"diag",load_answer_bank=Mock(return_value=[]),
                 detect_circled_close=Mock(return_value=None),prize_dash_panel=Mock(return_value=None),
                 special_screen_hints=Mock(return_value=(False,False)),
                 word_drop_entry=Mock(return_value=None),word_drop_count=Mock(return_value=None),
                 detect_level_button=Mock(return_value=None),completion_level=Mock(return_value=None),
                 red_boxes=Mock(return_value=[]),red_timer=Mock(return_value=False),
                 red_layout=Mock(return_value=None),pil_to_bgr=Mock(side_effect=np.asarray),
                 clear_popups=Mock(side_effect=lambda n,f,**k:f),play_bank_first=bank,
                 wait_for_recovery=Mock(side_effect=lambda *a,**k:stop.set())):
                runner.run_interactive(device,args,stop)
        bank.assert_called_once()
        keys.wait_to_start.assert_not_called()
        self.assertFalse(state.consume_start())


class BufferedControlsTest(TestCase):
    def test_press_during_startup_and_short_pause_between_guards(self):
        from wordscaper.device import native_ios as ios
        down = set()
        user = SimpleNamespace(GetAsyncKeyState=lambda vk:0x8000 if vk in down else 0)
        with patch.object(ios.ctypes,"windll",SimpleNamespace(user32=user),create=True):
            keys = ios.BufferedHotkeys()
            stop = Event()
            down.add(keys.VK_F12)
            keys._sample()
            keys._sample()
            down.clear()
            keys._sample()
            self.assertTrue(keys.wait_to_start(stop))
            keys.guard(stop)
            down.add(keys.VK_F12)
            keys._sample()
            down.clear()
            keys._sample()
            with self.assertRaises(ios.PauseRequested):
                keys.guard(stop)
            keys.guard(stop)
            down.add(keys.VK_ESCAPE)
            keys._sample()
            down.clear()
            with self.assertRaises(ios.StopRequested):
                keys.guard(stop)

    def test_held_key_and_repeated_start_requests(self):
        from wordscaper.device import native_ios as ios
        down = {ios.Hotkeys.VK_F12}
        user = SimpleNamespace(GetAsyncKeyState=lambda vk:0x8000 if vk in down else 0)
        with patch.object(ios.ctypes,"windll",SimpleNamespace(user32=user),create=True):
            keys = ios.BufferedHotkeys()
            keys._sample()
            self.assertFalse(keys.f12_pressed())
            for _ in range(3):
                down.clear()
                keys._sample()
                down.add(keys.VK_F12)
                keys._sample()
            self.assertTrue(keys.f12_pressed())
            keys._sample()
            self.assertFalse(keys.f12_pressed())

    def test_listener_spans_connection_loop_and_joins_on_error(self):
        from wordscaper.device import native_ios as ios
        args = SimpleNamespace(answer_list=True)
        sampled = Event()
        def read(vk):
            if vk==ios.Hotkeys.VK_ESCAPE:
                sampled.set()
            return 0
        def connection(args):
            self.assertTrue(sampled.wait(1))
            self.listener = args._answer_controls._thread
            raise RuntimeError("disconnect")
        user = SimpleNamespace(GetAsyncKeyState=read)
        with patch.object(ios.ctypes,"windll",SimpleNamespace(user32=user),create=True), \
             patch.object(ios,"_connection_loop",side_effect=connection), \
             self.assertRaisesRegex(RuntimeError,"disconnect"):
            ios._run_connections(args)
        self.assertFalse(self.listener.is_alive())
        self.assertFalse(hasattr(args,"_answer_controls"))
