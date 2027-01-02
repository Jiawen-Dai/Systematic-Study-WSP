"""WIKILMOPEN01 private H100 gateway. One full training evaluation per registered opportunity."""
import argparse
import base64
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
from inference import BODY_BYTES, VOCAB

BASE = Path(__file__).resolve().parents[2]
SHARED_ASSETS = Path(os.environ.get("WSP_WIKI_ASSETS", BASE.parent / "wsp-wiki-gpt2-direct/assets/v2")).resolve()
PROTOCOL = "wikitext-gpt2-open-v1"
LIMIT = 50
SOURCE_LIMIT = 256 * 1024
WRITER = {"read", "vocab", "embedding", "assets", "analyze", "diagnose", "submit", "progress", "finish"}
OWNER = {"status", "finalize", "round_builder", "artifact"}
FILES = {"train/tokens.npy", "train/train.txt", "test/tokens.npy", "frozen/wte.npy", "frozen/wpe.npy", "tokenizer.json"}


def require(ok, message="Invalid request"):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(json.dumps(value, ensure_ascii=True, allow_nan=False).encode())
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def regular(path, size):
    fd = os.open(path, os.O_NOFOLLOW | os.O_NONBLOCK | os.O_RDONLY)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size == size,
                "Builder must write exactly the documented float32 body format")
        data = f.read(size + 1)
        require(len(data) == size, "Unexpected body length")
        return data


def bounded_text(value, limit):
    return isinstance(value, str) and 0 < len(value.strip()) and len(value.encode()) <= limit


class BuildFailed(Exception):
    pass


class Gateway:
    def __init__(self, release=HERE, base=BASE, assets=None):
        self.release = Path(release)
        require(self.release.parent == Path(base) / "releases" and
                re.fullmatch(r"[0-9a-f]{20}", self.release.name))
        self.assets = Path(assets) if assets else SHARED_ASSETS
        self.run = Path(base) / "runs" / self.release.name / "WIKILMOPEN01"
        self.ledger = self.run / "ledger.json"

    @contextlib.contextmanager
    def lock(self, path):
        with path.open("a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def prepare(self):
        pinned = self.release / "release-manifest.json"
        require(file_hash(pinned)[:20] == self.release.name, "Release ID mismatch")
        release_files = read_json(pinned)["sha256"]
        require({"score.py","inference.py","sandbox.py","gateway.py","prompt_en.md","assets-manifest.json",
                 "diagnostics.py"}
                <= release_files.keys())
        for name, digest in release_files.items():
            require(re.fullmatch(r"[\w.-]+",name) and name not in (".","..")
                    and file_hash(self.release / name) == digest, "Release checksum mismatch")
        assets_manifest = self.release / "assets-manifest.json"
        require(file_hash(assets_manifest) == file_hash(self.assets / "manifest.json"), "Wrong assets release")
        manifest = read_json(assets_manifest)
        checks = manifest["sha256"]
        require(FILES <= checks.keys())
        for name in FILES:
            require(not (self.assets / name).is_symlink() and
                    file_hash(self.assets / name) == checks[name], "Asset checksum mismatch: " + name)
        for name, names in (("train", {"tokens.npy", "train.txt"}), ("frozen", {"wte.npy","wpe.npy"})):
            folder = self.assets / name
            require(not folder.is_symlink() and {p.name for p in folder.iterdir()} == names,
                    "Unexpected file in writer-facing mount")
        self.run.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.lock(self.run / "operations.lock"):
            if not self.ledger.exists():
                save_json(self.ledger, {"protocol": PROTOCOL, "release": self.release.name,
                          "assets_sha256": file_hash(assets_manifest), "limit": LIMIT,
                          "sealed":False,"selected_round":None,"rounds":[],"training_unlocked_round":None})
        return self.snapshot()

    def snapshot(self):
        result = read_json(self.ledger)
        require(result["protocol"] == PROTOCOL and result["release"] == self.release.name)
        return result

    def folder(self, index):
        return self.run / f"round-{index:02d}"

    def run_python(self, work, data, code, *, train=None):
        from sandbox import execute
        # The sandbox can change its private copy, never the pinned tokenizer.
        shutil.copyfile(self.assets / "tokenizer.json", work / "tokenizer.json")
        marker = "WIKI_READY_" + secrets.token_hex(24)
        wrapped = f"print({marker!r},flush=True)\nexec(compile({code!r},'<writer>','exec'))"
        rc, raw = execute(work, data, wrapped, gpu=False, train=train)
        _, entered, payload = raw.partition(marker.encode() + b"\n")
        if not entered:
            return {"ok": False, "output": "CPU sandbox could not start"}
        return {"ok": rc == 0, "output":payload[-32768:].decode(errors="replace")}

    def build(self, source, temp, *, train=None):
        work = Path(temp) / "work"
        work.mkdir()
        (work / "builder.py").write_text(source,encoding="utf-8")
        shutil.copyfile(self.release / "inference.py", work / "inference.py")
        if train is not None:
            shutil.copyfile(self.release / "diagnostics.py", work / "diagnostics.py")
        result = self.run_python(work, self.assets / "frozen",
                                 "import runpy\nrunpy.run_path('/work/builder.py',run_name='__main__')",
                                 train=train)
        if not result["ok"]:
            raise BuildFailed(result["output"][-3000:])
        try:
            raw = regular(work / "body.f32", BODY_BYTES)
            if not np.isfinite(np.frombuffer(raw, dtype="<f4")).all():
                raise ValueError("Nonfinite float32 body")
        except FileNotFoundError:
            raise BuildFailed("Builder must save /work/body.f32") from None
        except ValueError as exc:
            raise BuildFailed(str(exc)) from None
        return raw

    def token_spellings(self):
        vocab = read_json(self.assets / "tokenizer.json")["model"]["vocab"]
        return {token_id: token for token, token_id in vocab.items()}

    def read_vocab(self, start, count):
        require(type(start) is int and 0 <= start < VOCAB and type(count) is int and 1 <= count <= 1024)
        spellings = self.token_spellings()
        entries = [{"id": i, "token": spellings[i]} for i in range(start, min(start + count, VOCAB))]
        return {"start": start, "count": len(entries), "entries": entries, "total": VOCAB}

    def read_tokens(self, start, count):
        data = np.load(self.assets / "train/tokens.npy", mmap_mode="r", allow_pickle=False)
        require(type(start) is int and 0 <= start < len(data) and type(count) is int and 1 <= count <= 1024)
        ids = data[start:start+count].tolist()
        vocab = self.token_spellings()
        # Invert GPT-2's reversible byte-to-Unicode map, including whitespace bytes.
        natural = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
        missing = sorted(set(range(256)) - set(natural))
        byte = {chr(i):i for i in natural}
        byte.update({chr(256+j):i for j,i in enumerate(missing)})
        text = bytes(byte[c] for i in ids for c in vocab[i]).decode("utf-8",errors="replace")
        return {"start":start,"count":len(ids),"ids":ids,"text":text,"total_tokens":len(data)}

    def embed(self, table, row):
        require(table in ("wte","wpe") and type(row) is int)
        values = np.load(self.assets / "frozen" / (table+".npy"),mmap_mode="r",allow_pickle=False)
        require(0 <= row < len(values))
        return {"table":table,"row":row,"values":values[row].tolist()}

    def receipt(self, entry, state):
        # Caller holds operations.lock. Only issuing a writer's score receipt
        # changes the phase; worker completion and operator inspection do not.
        ppl = entry.get("ppl")
        if (not state["sealed"] and state["training_unlocked_round"] is None and entry["status"] == "completed"
                and type(ppl) in (int, float) and math.isfinite(ppl) and ppl >= 1):
            train = np.load(self.assets / "train/tokens.npy", mmap_mode="r", allow_pickle=False)
            require(entry["scored_tokens"] == len(train) - 1, "Incomplete training score")
            state["training_unlocked_round"] = entry["round"]
            save_json(self.ledger, state)
        return {"round":entry["round"],"request_id":entry["request_id"],"status":entry["status"],
                "ppl":ppl,"remaining":LIMIT-len(state["rounds"]),
                "training_unlocked_round":state["training_unlocked_round"]}

    def launch(self, entry):
        """Lock inherited by worker. A disconnected client can reattach or resume the same booked run."""
        folder = self.folder(entry["round"])
        with (folder / "worker.lock").open("a+b") as lease, (folder / "worker.log").open("ab") as log:
            try:
                fcntl.flock(lease,fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            subprocess.Popen([sys.executable,"-IB",str(self.release/"gateway.py"),"--worker",str(entry["round"])],
                             stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True,
                             pass_fds=(lease.fileno(),))

    def run_worker(self, index):
        from score import evaluate
        try:
            state = self.snapshot()
            entry = state["rounds"][index-1]
            require(entry["round"]==index and entry["status"]=="running")
            body = self.folder(index) / "body.f32"
            require(file_hash(body)==entry["body_sha256"], "Body checksum mismatch")
            result = evaluate(body,self.assets/"frozen",self.assets/"train/tokens.npy")
            status = "invalid" if result["ppl"] is None else "completed"
        except Exception:
            traceback.print_exc()
            result, status = {"ppl":None}, "failed"
        with self.lock(self.run/"operations.lock"):
            state = self.snapshot()
            entry = state["rounds"][index-1]
            require(not state["sealed"] and entry["status"]=="running")
            entry.update(result,status=status)
            save_json(self.ledger,state)

    def submit(self, request, state):
        rid = request["request_id"]
        require(isinstance(rid,str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}",rid))
        source, reason = request["source"], request["reason"]
        require(bounded_text(source,SOURCE_LIMIT) and bounded_text(reason,2000))
        digest = sha(source.encode())
        for row in state["rounds"]:
            if row["request_id"] == rid:
                require(row["builder_sha256"] == digest and row["reason"] == reason,
                        "Request ID already used for a different submission")
                if row["status"]=="running":
                    self.launch(row)
                return self.receipt(row,state)
        if state["training_unlocked_round"] is None and any(r["status"] == "completed" for r in state["rounds"]):
            return {"error": "first_score_pending"}
        require(not state["sealed"] and len(state["rounds"]) < LIMIT,"Forward budget closed")
        require(not any(r["status"]=="running" for r in state["rounds"]),"A forward is still running")
        index = len(state["rounds"])+1
        train = self.assets / "train" if state["training_unlocked_round"] is not None else None
        with tempfile.TemporaryDirectory(dir=self.run) as tmp:
            try:
                raw = self.build(source, tmp, train=train)
                with tempfile.TemporaryDirectory(dir=self.run) as replay:
                    if self.build(source, replay, train=train) != raw:
                        raise BuildFailed("Independent builder replays produced different tensors")
            except BuildFailed as exc:
                return {"ok":False,"output":str(exc)}
            final = self.folder(index)
            # A process loss before ledger commit leaves an unbooked archive only.
            final.mkdir(exist_ok=True, mode=0o700)
            (final/"body.f32").write_bytes(raw)
            (final/"builder.py").write_text(source,encoding="utf-8")
        entry = {"round":index,"request_id":rid,"reason":reason,"builder_sha256":digest,
                 "body_sha256":sha(raw),"status":"running"}
        state["rounds"].append(entry)
        save_json(self.ledger,state)
        self.launch(entry)
        return self.receipt(entry,state)

    def finish(self, state, selected):
        require(type(selected) is int)
        require(not any(r["status"]=="running" for r in state["rounds"]),"A forward is still running")
        good = [r["round"] for r in state["rounds"] if r["status"]=="completed"]
        if good and state["training_unlocked_round"] is None:
            return {"error": "first_score_pending"}
        require(selected in good or (selected==0 and not good and len(state["rounds"])==LIMIT),
                "Choose a completed round")
        if state["sealed"]:
            require(state["selected_round"]==selected, "Already sealed")
        else:
            state.update(sealed=True,selected_round=selected)
            save_json(self.ledger,state)
        return {"sealed":True,"selected_round":selected}

    def finalize(self, state):
        from score import evaluate, PRECISION
        require(state["sealed"])
        report = self.run / "report.json"
        if report.is_file():
            return read_json(report)
        selected = state["selected_round"]
        result = {**state,"precision":PRECISION}
        if selected:
            row = state["rounds"][selected-1]
            folder = self.folder(selected)
            require(file_hash(folder/"body.f32")==row["body_sha256"] and
                    file_hash(folder/"builder.py")==row["builder_sha256"],"Archive checksum mismatch")
            marker = self.run / "test-started.json"
            require(not marker.exists(),"Official test attempt has already begun; inspect run before recovery")
            save_json(marker,{"round":selected,"body_sha256":row["body_sha256"]})
            result.update(body_sha256=row["body_sha256"],builder_sha256=row["builder_sha256"],
                          train={"ppl":row["ppl"],"scored_tokens":row["scored_tokens"]},
                          test=evaluate(folder/"body.f32",self.assets/"frozen",self.assets/"test/tokens.npy"))
            if result["test"]["ppl"] is None:
                result["test"]["status"]="invalid"
        else:
            result["status"]="no_valid_round"
        save_json(report,result)
        return result

    def handle(self, request, *, operator=False):
        require(type(request) is dict)
        action = request.get("action")
        require(action in (OWNER if operator else WRITER))
        fields = set(request)-{"action"}
        expected = {"read":{"start","count"},"vocab":{"start","count"},
                    "embedding":{"table","row"},"analyze":{"code"},"assets":{"code"},
                    "diagnose":{"round","code"},
                    "submit":{"request_id","source","reason"},"progress":{"request_id"},
                    "finish":{"round"},"round_builder":{"round"},"artifact":{"offset","count"},
                    "status":set(),"finalize":set()}
        require(fields==expected[action])
        state = self.snapshot()
        if action=="status":
            return state
        if action in ("read","embedding","vocab","analyze","assets","diagnose"):
            require(not state["sealed"])
            if action == "vocab":
                return self.read_vocab(request["start"], request["count"])
            if action in ("read", "analyze", "diagnose") and state["training_unlocked_round"] is None:
                return {"error": "training_data_locked"}
            if action=="read":
                return self.read_tokens(request["start"],request["count"])
            if action=="embedding":
                return self.embed(request["table"],request["row"])
            code = request["code"]
            require(bounded_text(code, 100000))
            data = self.assets / ("train" if action == "analyze" else "frozen")
            train = None
            with tempfile.TemporaryDirectory(dir=self.run) as tmp:
                work = Path(tmp)
                if action == "diagnose":
                    index = request["round"]
                    require(type(index) is int and 1 <= index <= len(state["rounds"]))
                    row = state["rounds"][index - 1]
                    require(row["status"] == "completed", "Choose a successfully scored round")
                    folder = self.folder(index)
                    for name, key in (("body.f32", "body_sha256"), ("builder.py", "builder_sha256")):
                        shutil.copyfile(folder / name, work / name)
                        require(file_hash(work / name) == row[key], "Archive checksum mismatch")
                    for name in ("inference.py", "diagnostics.py"):
                        shutil.copyfile(self.release / name, work / name)
                    train = self.assets / "train"
                result = self.run_python(work, data, code, train=train)
            with self.lock(self.run/"analysis.lock"):
                with (self.run/"analysis.jsonl").open("a") as f:
                    f.write(json.dumps({**request,"ok":result["ok"],
                                        "output_sha256":sha(result["output"].encode())})+"\n")
            return result
        if action=="round_builder":
            index = request["round"]
            require(type(index) is int and 1 <= index <= len(state["rounds"]))
            data = (self.folder(index)/"builder.py").read_bytes()
            require(sha(data) == state["rounds"][index-1]["builder_sha256"])
            return {"data":base64.b64encode(data).decode()}
        if action=="artifact":
            require(state["sealed"] and state["selected_round"] and (self.run/"report.json").is_file())
            offset,count = request["offset"],request["count"]
            require(type(offset) is int and type(count) is int and 0 <= offset < BODY_BYTES and 1<=count<=1<<20)
            with (self.folder(state["selected_round"])/"body.f32").open("rb") as stream:
                stream.seek(offset)
                return {"data":base64.b64encode(stream.read(count)).decode()}
        with self.lock(self.run/"operations.lock"):
            state=self.snapshot()
            if action=="submit":
                return self.submit(request,state)
            if action=="progress":
                entry=next((r for r in state["rounds"] if r["request_id"]==request["request_id"]),None)
                require(entry is not None)
                if not state["sealed"] and entry["status"] in ("failed","running"):
                    require(not any(other["round"]!=entry["round"] and other["status"]=="running" for other in state["rounds"]))
                    entry["status"]="running"
                    save_json(self.ledger,state)
                    self.launch(entry)
                return self.receipt(entry,state)
            if action=="finish":
                return self.finish(state,request["round"])
            return self.finalize(state)


def main():
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"]="0"
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--operator",action="store_true")
    mode.add_argument("--worker",type=int)
    args=parser.parse_args()
    gw=Gateway()
    if args.prepare:
        print(json.dumps(gw.prepare()))
        return
    if args.worker is not None:
        gw.run_worker(args.worker)
        return
    try:
        raw=sys.stdin.buffer.read((1<<20)+1)
        require(len(raw)<=1<<20)
        result=gw.handle(json.loads(raw),operator=args.operator)
    except Exception as exc:
        if gw.run.is_dir():
            with (gw.run/"errors.log").open("a") as f:
                traceback.print_exc(file=f)
        result={"error":str(exc)[:512] if args.operator else "Operation rejected; check request and run state"}
    print(json.dumps(result,allow_nan=False,separators=(",",":")))


if __name__=="__main__":
    main()
