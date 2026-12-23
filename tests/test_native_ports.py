import socket
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phonebotcore.ports import select_loopback_port


class LoopbackPortTests(unittest.TestCase):
    def test_automatic_does_not_reuse_occupied_port(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            chosen = select_loopback_port()
            self.assertGreater(chosen, 0)
            self.assertNotEqual(chosen, occupied.getsockname()[1])
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
                server.bind(("127.0.0.1", chosen))

    def test_occupied_explicit_port_is_not_silently_changed(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            port = occupied.getsockname()[1]
            with self.assertRaisesRegex(OSError, f"requested mirror port {port}"):
                select_loopback_port(port)

    def test_explicit_port_is_preserved(self):
        free = select_loopback_port()
        self.assertEqual(select_loopback_port(free), free)

    def test_invalid_ports(self):
        for port in (-1, 65536):
            with self.subTest(port=port):
                with self.assertRaises(ValueError):
                    select_loopback_port(port)


class BackportTests(unittest.TestCase):
    def test_idempotent_and_preserves_unrelated_code(self):
        from tools.backport_native_port import prepare
        with TemporaryDirectory() as directory:
            repo = Path(directory)
            native = repo / "wordscaper/device/native_ios.py"
            native.parent.mkdir(parents=True)
            cli = repo / "wordscaper/cli.py"
            cli.write_text('def configure(ios):\n    ios.add_argument("--port", dest="ios_port", type=int, default=8765)\n    return "local custom behavior"\n')
            native.write_text('import socket\nfrom PIL import Image\nasync def run_session(args):\n    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:\n        probe.bind(("127.0.0.1", args.ios_port))\n\n    reader = VideoReader(args.ios_port, args.ios_width, latest_only=True)\n    async with Tunnel() as rsd:\n        server = ScreenStreamServer(\n            rsd, bind="127.0.0.1", http_port=args.ios_port, audio_default_on=False\n        )\n')
            changed = prepare(repo)
            self.assertIn(b"local custom behavior", changed[cli])
            self.assertIn(b"http_port=port", changed[native])
            for path, content in changed.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            self.assertEqual(prepare(repo), {})


if __name__ == "__main__":
    unittest.main()
