"""Run at most one frozen checkpoint per selected physical H100."""
import csv
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone


CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parents[1] / "02_Data_Preparation/Eleven_Tasks"))
from prepare import MODELS, RUN, digest, read, save


def main():
    lock = (RUN / "launch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = read(RUN / "protocol.json")
    assert list(protocol["models"]) == MODELS
    cmd = ["nvidia-smi", "--query-gpu=index,uuid,name,memory.free,utilization.gpu",
           "--format=csv,noheader,nounits"]
    rows = csv.reader(subprocess.check_output(cmd, text=True).splitlines(), skipinitialspace=True)
    suitable = [dict(index=int(i), uuid=uid, name=name, free_mib=int(free), utilization=int(util))
                for i, uid, name, free, util in rows if "H100" in name and int(free) >= 6144]
    cards = sorted(suitable, key=lambda x: (x["utilization"], -x["free_mib"], x["index"]))[:6]
    if not cards:
        raise RuntimeError("No H100 currently has enough headroom for the four-GiB cap")
    assignments = [(c, MODELS[i::len(cards)]) for i, c in enumerate(cards)]
    save(RUN / "allocation.json", dict(started_utc=datetime.now(timezone.utc).isoformat(),
         limit=6, pytorch_memory_cap_gib=4, scorer_sha256=digest(CODE / "evaluate.py"),
         protocol_sha256=digest(RUN/"protocol.json"), assignments=assignments))
    def worker(assignment):
        card, names = assignment
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=card["uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
        exits = {}
        for name in names:
            with (RUN / f"{name}.log").open("a", buffering=1) as out:
                print("Start", name, "on physical GPU", card["index"], flush=True)
                result = subprocess.run([sys.executable, "-B", "-u", str(CODE / "evaluate.py"), name],
                                        cwd=RUN, env=env, stdout=out, stderr=subprocess.STDOUT)
                exits[name] = result.returncode
                print("Exit", name, result.returncode, flush=True)
        return exits
    codes = {}
    with ThreadPoolExecutor(max_workers=len(cards)) as executor:
        for result in executor.map(worker, assignments):
            codes.update(result)
    save(RUN / "exits.json", codes)
    return int(any(codes.values()))


if __name__ == "__main__":
    sys.exit(main())
