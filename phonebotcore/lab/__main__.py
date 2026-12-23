"""Run with python -m phonebotcore.lab --help."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
from threading import Event

from .android import DeviceError, Emulator
from .report import Console, EndRun, Run
from .replay import replay

PACKAGE = "com.peoplefun.wordcross"


class Controls:
    def __init__(self,run):
        self.run = run
        self.started = False

    def wait_to_start(self,stop):
        if self.started:
            raise EndRun("solver requested manual intervention")
        self.started = True
        return True

    def guard(self,stop):
        if stop.is_set():
            raise EndRun("stopped")
        self.run.guard()

    def stopped(self):
        return False


def parser():
    p=argparse.ArgumentParser(description="PhoneBot Lab for Wordscaper")
    subs=p.add_subparsers(dest="mode",required=True)
    for mode in ("replay","probe","run"):
        sub=subs.add_parser(mode)
        sub.add_argument("--output",type=Path,default=Path("lab-runs"))
        sub.add_argument("--tesseract-cmd")
        if mode=="replay":
            sub.add_argument("manifest",type=Path)
            continue
        sub.add_argument("--serial",required=True,help="explicit Android emulator serial")
        sub.add_argument("--adb",help="path to adb executable")
        if mode=="run":
            sub.add_argument("--execute",action="store_true",required=True,
                             help="allow game input on the selected test emulator")
            sub.add_argument("--seconds",type=int,default=600)
            sub.add_argument("--stall",type=int,default=90)
            sub.add_argument("--snapshot-on-stall",action="store_true")
            sub.add_argument("--recover-once",action="store_true",
                             help="retry once from a freshly verified game screen on a stall")
            sub.add_argument("--dictionary",type=Path,default=Path("data/enable1.txt"))
            sub.add_argument("--answer-bank",type=Path,default=Path("data/wordscapes_answers.json"))
    recorded = subs.add_parser("session-replay", help="inspect recorded iPhone screens offline")
    recorded.add_argument("session", type=Path)
    recorded.add_argument("--output", type=Path, default=Path("lab-runs"))
    recorded.add_argument("--tesseract-cmd")
    recorded.add_argument("--detector", choices=("home","popup","drop","grid","wheel","startup"),
                          required=True)
    recorded.add_argument("--limit", type=int, default=12)
    recorded.add_argument("--selection", choices=("recent","actions"), default="recent")
    return p


def live(args):
    run=Run(args.output,getattr(args,"seconds",60),getattr(args,"stall",60))
    print("Lab output",run.path)
    reason="interrupted"
    code=1
    try:
        device=Emulator(args.serial,PACKAGE,adb=args.adb,execute=args.mode=="run",
                        guard=run.guard,record=run.event,observe=run.sample)
        device.connect()
        if args.mode=="probe":
            frame=device.capture()
            print("Portrait capture",frame.info["physical"],"normalized",frame.size)
            reason,code="probe succeeded",0
        else:
            from wordscaper.device import runner
            from wordscaper.vision.startup import game_screen_ready
            from wordscaper.vision.tesseract import resolve_tesseract_cmd
            from phonebotcore import wait_for_game
            args.tesseract_cmd=resolve_tesseract_cmd(args.tesseract_cmd)
            if not args.dictionary.is_file() or not args.answer_bank.is_file():
                raise ValueError("Missing dictionary or answer bank. Check the two data paths.")
            args.max_words,args.max_solutions=0,100
            device.launch()
            verified=wait_for_game(device.capture(),device.capture_fresh,
                                   lambda f:game_screen_ready(f,args.tesseract_cmd),timeout=35)
            if not verified:
                raise EndRun("unrecognized startup screen")
            run.event("verified",screen=verified)
            run.last=run.clock()
            previous=runner.DIAGNOSTICS
            runner.DIAGNOSTICS=run.path/"diagnostics"
            runner.DIAGNOSTICS.mkdir()
            try:
                with redirect_stdout(Console(run,sys.stdout)):
                    for attempt in range(2):
                        try:
                            runner.run_interactive(device,args,Event(),controls=Controls(run))
                            break
                        except EndRun as exc:
                            if str(exc)!="stalled" or attempt or not args.recover_once:
                                raise
                            run.event("stall_before_recovery")
                            if hasattr(run,"latest"):
                                run.latest.save(run.path/"first-stall.png")
                            run.recovering=True
                            run.last=run.clock()
                            frame=device.capture()
                            screen=game_screen_ready(frame,args.tesseract_cmd)
                            if not screen:
                                raise EndRun("stalled")
                            run.event("restart_solver",screen=screen)
                            args._perpetual_active=False
            finally:
                runner.DIAGNOSTICS=previous
            reason="solver stopped"
    except EndRun as exc:
        reason=str(exc)
        if reason=="duration reached":
            code=0
        if reason=="stalled" and getattr(args,"snapshot_on_stall",False):
            try:
                if device.focused():
                    device.snapshot("lab_"+run.id)
                    run.event("snapshot_saved",name="lab_"+run.id)
            except DeviceError as err:
                run.event("snapshot_failed",error=str(err))
    except KeyboardInterrupt:
        reason,code="operator stopped",130
    except Exception as exc:
        reason=f"{type(exc).__name__}: {exc}"
    finally:
        print(json.dumps(run.finish(reason),indent=2))
    return code


def main(argv=None):
    p=parser()
    args=p.parse_args(argv)
    if args.mode=="session-replay":
        if not 1 <= args.limit <= 1000:
            p.error("--limit must be between 1 and 1000")
        from .session import replay_session
        from wordscaper.vision.tesseract import resolve_tesseract_cmd
        dest=args.output/datetime.now(timezone.utc).strftime("session_replay_%Y%m%d_%H%M%S_%f")
        try:
            return replay_session(args.session,dest,args.detector,limit=args.limit,
                                  cmd=resolve_tesseract_cmd(args.tesseract_cmd),selection=args.selection)
        except (OSError, ValueError, KeyError) as exc:
            print(f"Session replay: {exc}",file=sys.stderr)
            return 2
    if args.mode=="replay":
        dest=args.output/datetime.now(timezone.utc).strftime("replay_%Y%m%d_%H%M%S_%f")
        from wordscaper.vision.tesseract import resolve_tesseract_cmd
        return replay(args.manifest,dest,resolve_tesseract_cmd(args.tesseract_cmd))
    if getattr(args,"seconds",1)<=0 or getattr(args,"stall",1)<=0:
        p.error("Both limits must be positive")
    return live(args)


if __name__=="__main__":
    raise SystemExit(main())
