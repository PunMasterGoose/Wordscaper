from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from wordscaper.vision.analyze import analyze_screenshot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wordscaper",
        description="Read a Wordscapes screenshot and solve its crossword offline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    analyze = sub.add_parser("analyze", help="detect the grid and letter wheel, then solve")
    analyze.add_argument("screenshot", type=Path)
    analyze.add_argument("--dictionary", type=Path, default=Path("data/enable1.txt"))
    analyze.add_argument("--answer-bank", type=Path, default=Path("data/wordscapes_answers.json"))
    analyze.add_argument("--max-solutions", type=int, default=25)
    analyze.add_argument("--tesseract-cmd", type=str, default=None)
    analyze.add_argument("--debug-image", type=Path, default=None, help="write an annotated screenshot")
    analyze.add_argument("--json", action="store_true", help="print machine-readable JSON")

    ios = sub.add_parser("ios", help="connect to an iPhone over USB or paired Wi-Fi and play the live puzzle")
    ios.add_argument("--no-phone-network", action="store_true",
                     help="skip the optional shared Phone Network DNS preflight")
    ios.add_argument("--autolaunch", action="store_true",
                     help="enable Phone Network filtering, open Wordscapes, then wait for F12")
    startup = ios.add_mutually_exclusive_group()
    startup.add_argument("--autostart", dest="startup_mode", action="store_const", const="auto",
                         help="AutoLaunch and begin play after Wordscapes is recognized")
    startup.add_argument("--standby", dest="startup_mode", action="store_const", const="standby",
                         help="AutoLaunch and wait for F12 (default with --autolaunch)")
    ios.add_argument("--dictionary", type=Path, default=Path("data/enable1.txt"))
    ios.add_argument("--answer-bank", type=Path, default=Path("data/wordscapes_answers.json"))
    ios.add_argument("--max-solutions", type=int, default=100)
    ios.add_argument("--max-words", type=int, default=1,
                     help="stop after this many confirmed words per F12 run; 0 enables perpetual recovery and play")
    ios.add_argument("--level", type=int, help="initial answer key for an already open puzzle, verified against the wheel")
    ios.add_argument("--answer-list", action="store_true", help="repeat the numbered answer key five seconds after each pass until the level clears")
    ios.add_argument("--legacy-play", action="store_true",
                     help="use the original Lab perpetual controller without local history")
    ios.add_argument("--geometry-first", action="store_true",
                     help="disable catalog-first fast play and use the crossword solver")
    ios.add_argument("--tesseract-cmd", type=str, default=None)
    ios.add_argument("--udid", dest="ios_udid", type=str, default=None,
                     help="paired iPhone UDID; omit when only one device is connected")
    ios.add_argument("--transport", dest="ios_transport", choices=("usb", "wifi"), default="usb",
                     help="experimental paired Wi-Fi; requires --udid and prior pairing")
    ios.add_argument("--port", dest="ios_port", type=int, default=0,
                     help="native mirror port (0 = automatically assigned, default)")
    ios.add_argument("--width", dest="ios_width", type=int, default=720)
    ios.add_argument("--record-session", action="store_true",
                     help="record bounded private gameplay evidence for offline Lab replay")
    ios.add_argument("--record-frames", type=int, default=120,
                     help="max retained session screenshots (1–1000; default 120)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "ios":
        if not 1 <= args.record_frames <= 1000:
            raise SystemExit("--record-frames must be between 1 and 1000.")
        from phonebotcore import AutoLaunch, GameTarget
        from wordscaper.phone_network_bridge import preflight
        wants_launch = args.autolaunch or args.startup_mode is not None
        args.startup = (AutoLaunch(GameTarget("Wordscapes", "com.peoplefun.wordcross"),
                                   autostart=args.startup_mode == "auto") if wants_launch else None)
        if not preflight(skip=args.no_phone_network, enable_filter=wants_launch):
            return 2
        from wordscaper.device.native_ios import run_native
        run_native(args)
        return 0
    if args.command == "analyze":
        try:
            result = analyze_screenshot(
                args.screenshot,
                args.dictionary,
                max_solutions=args.max_solutions,
                tesseract_cmd=args.tesseract_cmd,
                debug_image=args.debug_image,
                answer_bank_path=args.answer_bank,
            )
        except Exception as exc:  # CLI boundary: show a useful error without traceback by default.
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(result, indent=2))
            return 0
        print(f"Level: {result['level'] if result['level'] is not None else 'not recognized'}")
        print(f"Wheel: {' '.join(result['letters'])}")
        print(
            f"Grid: {result['grid']['rows']} rows x {result['grid']['cols']} columns; "
            f"{result['grid']['occupied_cells']} occupied cells; "
            f"{len(result['grid']['slots'])} word slots"
        )
        for slot in result["grid"]["slots"]:
            candidates = result["candidates"].get(slot["id"], [])
            print(f"  {slot['id']} {slot['direction']} ({slot['length']}): {', '.join(candidates[:20]) or 'no candidates'}")
        if result["solutions"]:
            print("\nCrossword solution(s):")
            for index, solution in enumerate(result["solutions"], 1):
                print(f"  {index}. " + " | ".join(f"{key}={value}" for key, value in solution.items()))
        else:
            print("\nNo complete solution found.")
        if result["contradictions"]:
            print("\nNotes:")
            for note in result["contradictions"]:
                print(f"  - {note}")
        if result.get("debug_image"):
            print(f"Debug image: {result['debug_image']}")
        print(f"\nDictionary entries loaded: {result['dictionary_words']:,}")
        return 0 if result["solutions"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
