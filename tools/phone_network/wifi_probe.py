"""Check an already-paired iPhone over Wi-Fi. No screen or touch commands."""
import argparse
import asyncio
import inspect
import sys


async def probe(udid):
    from pymobiledevice3.remote.userspace_tunnel import UserspaceRsdTunnel
    if "remotepairing" not in inspect.signature(UserspaceRsdTunnel).parameters:
        raise RuntimeError("This pymobiledevice3 version lacks explicit RemotePairing.")
    async with UserspaceRsdTunnel(serial=udid, remotepairing=True,
                                  remotepairing_fallback=False, autopair=False) as rsd:
        print(f"Paired Wi-Fi tunnel OK: {rsd.product_type} | iOS {rsd.product_version}")
        print("This confirms the transport only, not video or touch latency.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--udid", required=True, help="RemotePairing record identifier")
    parser.add_argument("--timeout", type=float, default=40)
    args = parser.parse_args()
    try:
        asyncio.run(asyncio.wait_for(probe(args.udid), timeout=args.timeout))
    except Exception as exc:
        print(f"Wi-Fi probe failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
