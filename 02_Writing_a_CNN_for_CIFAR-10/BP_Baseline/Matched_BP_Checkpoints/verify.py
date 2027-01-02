"""Verify the downloaded state dicts and report metric differences against H100."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUN = HERE / 'checkpoints'
REF = HERE / 'reference'


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verify():
    config = read_json(RUN / 'config.json')
    reference_config = read_json(REF / 'h100_config.json')
    original = read_rows(REF / 'h100_epochs.jsonl')
    rows = read_rows(RUN / 'epochs.jsonl')
    results = read_json(RUN / 'results.json')
    assert config['epochs'] == 2 and config['seed'] == 3407
    assert rows == results['epochs'] and results['reload_verified'] is True
    assert [row['epoch'] for row in rows] == [1, 2]
    excluded = {'gpu_name','device','cuda_visible_devices','epochs','checkpoint_selection',
                'torch_version','cuda_version'}
    for k in reference_config.keys() - excluded:
        if config[k] != reference_config[k]:
            raise ValueError(f'Configuration mismatch at {k}')
    dimensions = {'conv1.weight':(16,3,3,3), 'conv1.bias':(16,),
                  'conv2.weight':(32,16,3,3), 'conv2.bias':(32,),
                  'conv3.weight':(64,32,3,3), 'conv3.bias':(64,),
                  'fc.weight':(10,256), 'fc.bias':(10,)}
    cpu_init = read_json(REF / 'epoch_zero.json')['reconstructed_tensor_sha256']
    comparison = dict(reference_gpu=reference_config['gpu_name'], replay_gpu=config['gpu_name'],
                      reference_torch=reference_config['torch_version'],replay_torch=config['torch_version'],
                      reference_cuda=reference_config['cuda_version'],replay_cuda=config['cuda_version'],
                      seed=config['seed'],matched_reconstructed_initialization=(config['initial_tensor_sha256']==cpu_init),
                      remote_reload_verified=True, local_file_and_tensor_hashes_verified=True,
                      reference_weights_available=False, epochs=[])
    for row,ref in zip(rows,original,strict=True):
        ep = row['epoch']
        assert row['checkpoint'] == f'epoch_{ep:03d}.pt'
        assert ep == ref['epoch'] and row['step'] == 391 * ep
        path = RUN / row['checkpoint']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['checkpoint_sha256']
        state = torch.load(path, map_location='cpu', weights_only=True)
        assert {name:tuple(t.shape) for name,t in state.items()} == dimensions
        assert all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in state.values())
        assert sum(t.numel() for t in state.values()) == 26154
        payload = b''.join(state[k].contiguous().numpy().astype('<f4',copy=False).tobytes() for k in dimensions)
        assert hashlib.sha256(payload).hexdigest() == row['tensor_sha256']
        result = dict(epoch=ep,step=row['step'],checkpoint=row['checkpoint'],
                      checkpoint_sha256=row['checkpoint_sha256'],tensor_sha256=row['tensor_sha256'])
        for split,n in [('train',50000),('test',10000)]:
            a,h = row[split],ref[split]
            assert a['samples'] == h['samples'] == n
            assert a['top1'] == a['correct']/n and np.isfinite(a['mean_cross_entropy'])
            result[split] = dict(replay=a,reference=h,
                correct_delta=a['correct']-h['correct'],
                top1_delta_percentage_points=100*(a['correct']-h['correct'])/n,
                ce_delta=a['mean_cross_entropy']-h['mean_cross_entropy'])
        comparison['epochs'].append(result)
    assert rows[0]['tensor_sha256'] != rows[1]['tensor_sha256']
    comparison['all_reference_metrics_exact'] = all(
        r[s] == ref[s] for r,ref in zip(rows,original,strict=True) for s in ['train','test'])
    out = json.dumps(comparison, indent=2, allow_nan=False) + '\n'
    (HERE/'comparison.json').write_text(out)
    print(out, end='')


if __name__ == '__main__':
    verify()
