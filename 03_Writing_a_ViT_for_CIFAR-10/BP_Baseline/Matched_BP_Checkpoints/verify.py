"""Check a local copy of the ViT replay and export the exact matrix for plotting."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'code'))
import train_cifar10_vit as trainer


def verify():
    torch.set_num_threads(4)
    folder = HERE/'checkpoints'
    saved = json.loads((folder/'selection.json').read_text())
    cfg = json.loads((folder/'config.json').read_text())
    ref = json.loads((HERE/'code/original_config.json').read_text())
    for field in ('torch_version','inference_sha256','initial_state_sha256','training_batch_md5',
                  'batch_size','seed','lr','epochs','weight_decay','crop_flip','updates_per_epoch'):
        assert cfg[field] == ref[field], field
    chosen = saved['selected']
    assert saved['target_correct'] == 5628 and saved['test_size'] == 10000
    checks = saved['measurements']
    assert [v['epoch'] for v in checks] == list(range(1, 17))
    assert min(checks, key=lambda d: abs(d['test']['correct']-5628)) == chosen
    for d in checks:
        name = 'epoch_%03d.pt' % d['epoch']
        assert name == d['file']
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == d['sha256']
    data = Path(os.environ["VIT_ARCHIVE"]) / "data/cifar-10-batches-py" if "VIT_ARCHIVE" in os.environ else (Path(__file__).resolve().parent / '../../../Shared_Data/cifar-10-batches-py').resolve()
    api = trainer.read_network(trainer.RELEASE/'vit_weights/inference.py')
    model = api.load_model(folder/chosen['file'])
    assert sum(t.numel() for t in model.parameters()) == 26034
    test = trainer.read_test_batch(data/'test_batch')
    score = trainer.measure(model, test, api.normalize_rgb8, ref['batch_size'])
    assert score['correct'] == chosen['test']['correct']
    assert abs(score['mean_cross_entropy']-chosen['test']['mean_cross_entropy']) < 1.e-5
    x = model.blocks[1].fc1.weight.detach().numpy()
    assert x.shape == (56,32) and np.isfinite(x).all()
    np.save(HERE/'block2_mlp_input.npy', x, allow_pickle=False)
    output = dict(epoch=chosen['epoch'], model_sha256=chosen['sha256'],
                  matrix='blocks.1.fc1.weight', matrix_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                  test=score, torch=str(torch.__version__), hardware='CPU')
    (HERE/'verification.json').write_text(json.dumps(output, indent=2)+chr(10))
    print(output)


if __name__ == '__main__':
    verify()
