"""Participant client for the ten-submission FineWeb-Edu transfer experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys


PROTOCOL = "fineweb-staged-transfer-v1"
ENDPOINT = f"/tmp/fineweb-staged-{os.getuid()}/score.sock"
LIMIT = 64 * 1024 * 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="op", required=True)
    modes.add_parser("status")
    submit = modes.add_parser("submit")
    submit.add_argument("round", type=int, choices=range(1, 11))
    submit.add_argument("body", type=Path)
    submit.add_argument("--script", type=Path, required=True)
    submit.add_argument("--note", required=True)
    select = modes.add_parser("select")
    select.add_argument("round", type=int, choices=range(1, 11))
    windows = modes.add_parser("windows")
    windows.add_argument("--start", type=int, required=True)
    windows.add_argument("--count", type=int, default=1)
    windows.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    head = {"protocol": PROTOCOL, "op": args.op}
    parts = []
    if args.op == "submit":
        head.update(round=args.round, note=args.note)
        for key, path in (("body", args.body), ("source", args.script)):
            if not 0 < path.stat().st_size <= LIMIT:
                parser.error(f"{key} must be a nonempty file of at most 64 MiB")
            data = path.read_bytes()
            head[key] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            parts.append(data)
    elif args.op == "select":
        head["round"] = args.round
    elif args.op == "windows":
        if args.output.exists():
            parser.error("Choose a new output file")
        head.update(start=args.start, count=args.count)

    with socket.socket(socket.AF_UNIX) as conn:
        conn.settimeout(4 * 3600)
        conn.connect(os.environ.get("FINEWEB_STAGED_SOCKET", ENDPOINT))
        conn.sendall(json.dumps(head).encode() + b"\n")
        for data in parts:
            conn.sendall(data)
        with conn.makefile("rb") as stream:
            reply = json.loads(stream.readline(128 * 1024))
            if reply.get("protocol") != PROTOCOL:
                raise RuntimeError("Unexpected evaluator protocol")
            if not reply.get("ok"):
                raise RuntimeError(reply.get("error", "Request rejected"))
            if args.op == "windows":
                size = args.count * 8192
                if reply["nbytes"] != size:
                    raise RuntimeError("Wrong window count")
                blob = stream.read(size)
                if len(blob) != size:
                    raise RuntimeError("Incomplete window response")
                with args.output.open("xb") as out:
                    out.write(blob)
                print(f"Wrote {args.count} training window(s) to {args.output}")
            else:
                print(json.dumps(reply, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"Evaluator request failed: {exc}")
