"""Save a short prefix of the archived CIFAR-10 ViT BP trajectory.

The original training function, including its 200-epoch schedule, runs
unchanged. Save after evaluation and stop at the end of epoch 16. Selection
uses only the difference from Level V's 5,628 correct test predictions.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import train_cifar10_vit as trainer

HERE = Path(__file__).resolve().parent
STOP = 16
V_CORRECT = 5628


class EndOfPrefix(Exception):
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    params = parser.parse_args()
    cfg = json.loads((HERE/'original_config.json').read_text())
    assert hashlib.sha256((HERE/'train_cifar10_vit.py').read_bytes()).hexdigest() == (
        '73ad39a3a3f065453fca86122a451e5d710511ab38da0964eebc48dc2edf512d')
    assert cfg['torch_version'] == str(torch.__version__)
    assert cfg['epochs'] == 200 and cfg['crop_flip'] and cfg['seed'] == 3407
    args = argparse.Namespace(**{k: cfg[k] for k in (
        'seed','epochs','batch_size','lr','weight_decay','crop_flip','device')})
    args.data, args.output = params.data, params.output
    original = trainer.measure
    observed = []

    def record(model, split, normalize, batch):
        score = original(model, split, normalize, batch)
        epoch = len(observed) + 1
        assert score['samples'] == cfg['validation_samples'] == 10000
        if epoch == 1:
            actual = json.loads((args.output/'config.json').read_text())
            for k in ('initial_state_sha256','training_batch_md5','inference_sha256',
                      'updates_per_epoch','parameters','augmentation','optimizer','torch_version'):
                assert actual[k] == cfg[k], k
            print('Validated inputs and initialization on', actual['hardware'], flush=True)
        p = args.output / f'epoch_{epoch:03d}.pt'
        trainer.save_weights(model, p)
        observed.append(dict(epoch=epoch, file=p.name, test=score,
                             sha256=trainer.digest(p), gap=abs(score['correct']-V_CORRECT)))
        if epoch == STOP:
            raise EndOfPrefix
        return score

    trainer.measure = record
    try:
        trainer.train(args)
    except EndOfPrefix:
        assert len(observed) == STOP
    finally:
        trainer.measure = original
    chosen = min(observed, key=lambda item: (item['gap'], item['epoch']))
    api = trainer.read_network(trainer.RELEASE/'vit_weights/inference.py')
    net = api.load_model(args.output/chosen['file']).to(args.device)
    test = tuple(x.to(args.device) for x in trainer.read_test_batch(args.data/'test_batch'))
    assert original(net, test, api.normalize_rgb8, args.batch_size) == chosen['test']
    train = tuple(torch.from_numpy(x).to(args.device) for x in trainer.official_train(args.data))
    train_score = original(net, train, api.normalize_rgb8, args.batch_size)
    trainer.write_json(args.output/'selection.json',
                       dict(target_correct=V_CORRECT, test_size=10000, selected=chosen,
                            selected_train=train_score, measurements=observed))
    print('SELECTED', chosen, 'train', train_score, flush=True)


if __name__ == '__main__':
    main()
