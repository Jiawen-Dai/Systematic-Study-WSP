"""Organizer service for the paired blind submissions and eight subsequent revisions."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import traceback


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from server import (
    CHUNK, HEX, MAX_UPLOAD, Rejected, Server, atomic_state, checked_note,
    checked_score, digest, exclusive, require, schema_from_template, validate_npz,
)

PROTOCOL = "fineweb-staged-transfer-v1"
ENDPOINT = Path(f"/tmp/fineweb-staged-{os.getuid()}/score.sock")
TRANSFER = ROOT / "Staged_Weight_Transfer"
TEMPLATE = TRANSFER / "01_Initial_Sandbox/run/inputs/student_body_zero.npz"
SCORER = HERE.parent / "Evaluation_Code/h100_job.py"
WINDOW = TRANSFER / "03_Results/Construction_History/round-03/train.u32"
WINDOW_HASH = "89a299a8f60c1f97bb19e8c1f6d344f3800c94e3d34447227fec89487c206008"
WINDOW_PROGRAM = HERE / "train_windows.py"
TRAIN_DATA = Path(os.environ.get("WSP_FINEWEB_DATA", ROOT.parent / "external_data/fineweb_edu_llama31")).resolve()
TARGETS = 241803605
EVALUATION = 'FineWeb-Edu full validation shard 139, full139-v1'


def training_windows(start, count):
    if not (TRAIN_DATA / "meta.json").is_file():
        if start != 0 or count != 1:
            raise Rejected("Only the original window at index 0 is bundled. Further windows require WSP_FINEWEB_DATA.")
        if digest(WINDOW) != WINDOW_HASH:
            raise RuntimeError("Archived training window checksum mismatch")
        return WINDOW.read_bytes()
    cmd = [sys.executable, "-I", "-B", "-u", str(WINDOW_PROGRAM)]
    proc = subprocess.run(cmd, input=f"{start} {count}\n".encode(),
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    marker = f"OK {count * 8192}\n".encode()
    prefix, sep, payload = proc.stdout.partition(marker)
    if proc.returncode or not sep or len(prefix) > 1024 or len(payload) != count * 8192:
        raise RuntimeError("Training window source unavailable")
    return payload


class Run:
    def __init__(self, root, template=TEMPLATE, *, archived=False):
        self.archived = archived
        self.root = root
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.file = root / "state.json"
        self.schema = schema_from_template(template)
        self.lock = threading.RLock()
        self.worker = threading.Lock()
        if not self.file.exists():
            atomic_state(self.file, dict(protocol=PROTOCOL, rounds=[], feedback={}, final={}, selected=None))
        if self.load()["protocol"] != PROTOCOL:
            raise ValueError("Unexpected run state")
        state = self.load()
        mode = "archived" if archived else "cuda"
        if state.get("mode", mode) != mode or ("mode" not in state and state["rounds"]):
            raise ValueError("Use a new state directory for a different scoring mode.")
        state["mode"] = mode
        if state.get('evaluation') != EVALUATION:
            if state['rounds'] or state['feedback'] or state['final'] or state['selected'] is not None:
                raise ValueError('Cannot change evaluation protocol after a submission')
            state['evaluation'] = EVALUATION
            atomic_state(self.file, state)

    def load(self):
        return json.loads(self.file.read_text())

    def public(self):
        with self.lock:
            s = self.load()
            opened = "2" in s["feedback"]
            rows = [dict(r) for r in s["rounds"]]
            if opened:
                for r in rows:
                    r.update(s["feedback"].get(str(r["round"]), {}))
            return dict(ok=True, protocol=PROTOCOL, evaluation=EVALUATION, targets_per_score=TARGETS,
                        rounds=rows, remaining=10-len(rows),
                        training_access="open" if opened else "closed",
                        selected=s["selected"], final=s["final"])

    def submit(self, number, note, files):
        require(type(number) is int and 1 <= number <= 10, "Round must be 1 through 10")
        note = checked_note(note)
        row = dict(round=number, sha256=files["body"][1], source_sha256=files["source"][1], note=note)
        with self.lock:
            s = self.load()
            if number <= len(s["rounds"]):
                require(s["rounds"][number-1] == row, "Round already sealed with a different submission")
                return
            require(s["selected"] is None and number == len(s["rounds"])+1, "Submit the next round in order")
            require(number <= 2 or str(number-1) in s["feedback"], "Wait for the previous feedback")
            try:
                validate_npz(files["body"][0], self.schema)
            except Rejected:
                raise
            except Exception as exc:
                raise Rejected("Invalid student NPZ archive") from exc
            if self.archived:
                expected = json.loads((TRANSFER / "03_Results/Sandbox_Output/selection.json").read_bytes())["rounds"][number-1]
                require(row["sha256"] == expected["sha256"] and row["source_sha256"] == expected["source_sha256"],
                        "Archived mode requires the original checkpoint and script for this round.")
            for kind, (path, sha) in files.items():
                dest = self.root / (kind + "-" + sha)
                if not dest.exists():
                    path.chmod(0o400)
                    os.replace(path, dest)
            s["rounds"].append(row)
            atomic_state(self.file, s)

    def select(self, number):
        with self.lock:
            s = self.load()
            require(type(number) is int and 1 <= number <= 10, "Invalid selected round")
            require(len(s["feedback"]) == 10, "Select after receiving all ten scores")
            require(s["selected"] in (None, number), "Selection already sealed")
            s["selected"] = number
            atomic_state(self.file, s)

    def score(self, sha):
        path = self.root / ("body-" + sha)
        if digest(path) != sha:
            raise RuntimeError("Sealed archive failed verification")
        if self.archived:
            # Never assign an existing score to a new submission.
            result = HERE.parent / "Full_Validation_Scores" / (sha + ".json")
            if not result.is_file():
                raise Rejected("Unknown checkpoint. Archived mode accepts only the original ten checkpoint hashes.")
            score = checked_score(json.loads(result.read_bytes()))
        else:
            cmd = [sys.executable, "-I", "-B", str(SCORER), sha, str(self.root / "scores")]
            with path.open("rb") as sealed:
                score = checked_score(json.loads(subprocess.check_output(cmd, stdin=sealed, timeout=4 * 3600)))
        if score["targets"] != TARGETS:
            raise RuntimeError("Incorrect evaluation split size")
        return score

    def finish(self):
        # Serialize submissions and persist each complete full-shard result.
        with self.worker:
            while True:
                with self.lock:
                    s = self.load()
                    if len(s["rounds"]) < 2:
                        return
                    if s["selected"] is not None:
                        if not s['final']:
                            s['final'] = {str(n): s['feedback'][str(n)] for n in (1, 2, s['selected'])}
                            atomic_state(self.file, s)
                        return
                    pending = next((r['round'] for r in s['rounds'] if str(r['round']) not in s['feedback']), None)
                    if pending is None:
                        return
                    sha = s["rounds"][pending-1]["sha256"]
                result = self.score(sha)
                with self.lock:
                    s = self.load()
                    s['feedback'][str(pending)] = result
                    atomic_state(self.file, s)


class Handler(socketserver.StreamRequestHandler):
    def upload(self, stack, meta):
        require(isinstance(meta, dict), "Invalid file header")
        n = meta.get("size")
        sha = meta.get("sha256")
        require(type(n) is int and 0 < n <= MAX_UPLOAD and isinstance(sha, str) and HEX.fullmatch(sha),
                "Invalid file size or digest")
        with tempfile.NamedTemporaryFile(dir=self.server.store.root, delete=False) as out:
            path = Path(out.name)
            stack.callback(path.unlink, missing_ok=True)
            h = hashlib.sha256()
            while n:
                part = self.rfile.read(min(n, CHUNK))
                require(part, "Incomplete upload")
                out.write(part)
                h.update(part)
                n -= len(part)
            out.flush()
            os.fsync(out.fileno())
        require(h.hexdigest() == sha, "Upload checksum mismatch")
        return path, sha

    def handle(self):
        self.connection.settimeout(120)
        run = self.server.store
        blob = b""
        try:
            line = self.rfile.readline(8193)
            require(len(line) <= 8192 and line.endswith(b"\n"), "Invalid header")
            req = json.loads(line)
            require(isinstance(req, dict) and req.get("protocol") == PROTOCOL, "Incorrect protocol")
            op = req.get("op")
            if op == "windows":
                require(run.public()["training_access"] == "open", "Training text is closed until both initial scores are released")
                start, count = req.get("start"), req.get("count")
                require(type(start) is int and type(count) is int and 0 <= start < 4885248 and
                        1 <= count <= min(128, 4885248-start), "Invalid training window range")
                blob = training_windows(start, count)
                reply = dict(ok=True, protocol=PROTOCOL, nbytes=len(blob))
            else:
                if op == "submit":
                    with contextlib.ExitStack() as stack:
                        files = {k:self.upload(stack, req.get(k)) for k in ("body", "source")}
                        run.submit(req.get("round"), req.get("note"), files)
                    run.finish()
                elif op == "select":
                    run.select(req.get("round"))
                    run.finish()
                else:
                    require(op == "status", "Unknown operation")
                reply = run.public()
        except (Rejected, UnicodeError, json.JSONDecodeError) as exc:
            reply = dict(ok=False, protocol=PROTOCOL, error=str(exc))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            reply = dict(ok=False, protocol=PROTOCOL, error="Organizer operation unavailable. Check status and retry the same request.")
        try:
            self.wfile.write(json.dumps(reply, allow_nan=False).encode()+b"\n")
            if blob:
                self.wfile.write(blob)
        except (BrokenPipeError, ConnectionResetError):
            pass


def serve(root, endpoint, archived=False):
    os.umask(0o077)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    endpoint.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with exclusive(root):
        run = Run(root, archived=archived)
        if endpoint.exists():
            if not stat.S_ISSOCK(endpoint.lstat().st_mode):
                raise RuntimeError("Unexpected endpoint file")
            with socket.socket(socket.AF_UNIX) as sock:
                if sock.connect_ex(str(endpoint)) == 0:
                    raise RuntimeError("Endpoint already active")
            endpoint.unlink()
        with Server(endpoint, run, Handler) as server:
            endpoint.chmod(0o600)
            threading.Thread(target=run.finish, daemon=True).start()
            try:
                server.serve_forever()
            finally:
                endpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True, help="Separate writable run directory outside the archive")
    parser.add_argument("--archived-scores", action="store_true", help="Replay original submissions by checksum without GPU inference")
    parser.add_argument("--socket", type=Path, default=ENDPOINT)
    parser.add_argument("--background", action="store_true")
    opts = parser.parse_args()
    if opts.state.resolve().is_relative_to(ROOT):
        parser.error("--state must be outside the released experiment")
    if opts.background:
        os.umask(0o077)
        opts.state.mkdir(parents=True, exist_ok=True)
        with (opts.state/"service.log").open("ab") as log:
            child = subprocess.Popen(
                [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                 "--state", str(opts.state.resolve()), "--socket", str(opts.socket)] + (["--archived-scores"] if opts.archived_scores else []),
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        print(f"Started staged evaluator process {child.pid}")
    else:
        serve(opts.state, opts.socket, opts.archived_scores)
