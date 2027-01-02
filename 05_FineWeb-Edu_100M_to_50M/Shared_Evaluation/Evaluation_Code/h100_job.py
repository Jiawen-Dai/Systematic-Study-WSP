"""Receive a sealed student backbone and return its full validation score."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
SCORES = Path(sys.argv[2]).resolve() if __name__ == '__main__' else None
_EXPERIMENT = HERE.parents[1]
TOKENS = Path(os.environ.get("WSP_FINEWEB_SHARD", _EXPERIMENT / "Validation_Data/shards/fineweb_edu_100bt_139_text_document.bin"))
ASSETS = Path(os.environ.get("WSP_FINEWEB_ASSETS", HERE / "assets" if (HERE / "assets").is_dir() else _EXPERIMENT / "Staged_Weight_Transfer/01_Initial_Sandbox/run/inputs"))


def idle_gpus():
    inventory = subprocess.check_output([
        'nvidia-smi', '--query-gpu=uuid,name,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    active = set(subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'],
        text=True).splitlines())
    devices = []
    for row in inventory.splitlines():
        uuid, name, memory, utilization = (item.strip() for item in row.split(','))
        if 'H100' in name and uuid not in active and int(memory) < 1024 and int(utilization) < 10:
            devices.append(uuid)
    return devices


def score(sha):
    if not re.fullmatch('[0-9a-f]{64}', sha):
        raise ValueError('Invalid archive fingerprint')
    os.umask(0o077)
    SCORES.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SCORES) as scratch:
        body = Path(scratch) / 'body.npz'
        h = hashlib.sha256()
        with body.open('wb') as out:
            for chunk in iter(lambda: sys.stdin.buffer.read(1024 * 1024), b''):
                if out.tell() + len(chunk) > 64 * 1024 * 1024:
                    raise ValueError('Submission exceeds the maximum archive size')
                h.update(chunk)
                out.write(chunk)
        if h.hexdigest() != sha:
            raise ValueError('Sealed archive checksum mismatch')

        result = SCORES / (sha + '.json')
        with (SCORES / 'scorer.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not result.exists():
                # Use the GPUs allocated by the caller. Only opt into the original
                # idle H100 selection on a dedicated machine.
                env = dict(os.environ, OMP_NUM_THREADS="1")
                if os.environ.get("WSP_IDLE_H100") == "1" and "CUDA_VISIBLE_DEVICES" not in env:
                    devices = idle_gpus()
                    if not devices:
                        raise RuntimeError("No idle H100 available")
                    env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
                cmd = [sys.executable, '-I', '-B', str(HERE / 'h100_score.py'),
                       '--body', str(body), '--assets', str(ASSETS), '--tokens', str(TOKENS)]
                metrics = json.loads(subprocess.check_output(cmd, env=env, text=True))
                if metrics['targets'] != 241_803_605:
                    raise RuntimeError('Incomplete validation score')
                tmp = Path(scratch) / 'score.json'
                tmp.write_text(json.dumps(metrics, allow_nan=False))
                os.replace(tmp, result)
            return result.read_text()


if __name__ == '__main__':
    print(score(sys.argv[1]), flush=True)
