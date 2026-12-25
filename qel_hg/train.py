"""Train final V4, select on validation only, then evaluate frozen checkpoints."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
import time

import numpy as np
from scipy.special import expit
import torch
from torch.nn import functional as F

from .config import QELConfig
from .data import load_features, load_split, read_manifest
from .model import QELHG
from .retrieval import StrictRelationIndex, pack, unpack, save_json, fingerprint
from .metrics import binary_metrics, best_f1_threshold, expected_ranking

SCENARIOS = ('drug', 'microbe', 'disease', 'random')


def seed_all(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision('high')


class Runner:
    def __init__(self, settings, manifest, facts):
        self.settings = settings
        self.device = torch.device(settings['device'])
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; use --device cpu for small checks')
        self.data = load_features(settings['features'], manifest['sizes']).to(self.device)
        self.model = QELHG(self.data.dimensions, manifest['sizes'], facts,
                           QELConfig(**settings['model'])).to(self.device)
        self.index = StrictRelationIndex(facts, manifest['sizes'], settings['seed'],
                                        Path(settings['output']) / 'native')
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=settings['learning_rate'],
                                           weight_decay=settings['weight_decay'])
        self.cache = {}

    def mixed(self):
        if self.settings['amp'] and self.device.type == 'cuda':
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError('BF16 AMP requires a compatible GPU; use --no-amp otherwise.')
            return torch.autocast('cuda', dtype=torch.bfloat16)
        return nullcontext()

    def reservoir(self, queries):
        result = self.index.retrieve(queries, self.model.config.retrieval_reservoir,
                                     self.settings['cpu_threads'])
        facts = self.index.facts[np.maximum(result, 0)]
        forbidden = ((facts[:, :, :2] == queries[:, None, :2]).all(-1) |
                     (facts[:, :, 1:] == queries[:, None, 1:]).all(-1))
        if np.any((result >= 0) & forbidden):
            raise RuntimeError('Strict support masking violation')
        return torch.as_tensor(result, device=self.device)

    def step(self, queries, labels):
        self.optimizer.zero_grad(set_to_none=True)
        reservoir = self.reservoir(queries)
        with self.mixed():
            encoded = self.model.encode(self.data)
        # One attribute-encoder pass per optimizer batch, with exact accumulated VJP.
        leaves = encoded.detach().float().requires_grad_()
        total = 0.
        for start in range(0, len(queries), self.settings['microbatch']):
            stop = min(start + self.settings['microbatch'], len(queries))
            with self.mixed():
                logits = self.model(torch.as_tensor(queries[start:stop], device=self.device),
                                    reservoir[start:stop], leaves)['logits']
                target = torch.as_tensor(labels[start:stop], device=self.device)
                loss = F.binary_cross_entropy_with_logits(logits.float(), target, reduction='sum') / len(queries)
            loss.backward()
            total += float(loss.detach())
        if leaves.grad is None:
            raise RuntimeError('Missing entity encoder gradient')
        encoded.backward(leaves.grad.to(encoded.dtype))
        grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        return total, float(grad)

    @torch.inference_mode()
    def predict(self, queries, cache_key=None):
        self.model.eval()
        with self.mixed():
            encoded = self.model.encode(self.data)
        reservoir = self.cache.get(cache_key) if cache_key is not None else None
        if reservoir is None:
            # Cache on CPU, so large fixed evaluation pools do not occupy GPU memory.
            ids = self.index.retrieve(queries, self.model.config.retrieval_reservoir,
                                     self.settings['cpu_threads'])
            reservoir = torch.from_numpy(ids)
            if cache_key is not None:
                self.cache[cache_key] = reservoir
        scores = []
        for start in range(0, len(queries), self.settings['evaluation_batch_size']):
            stop = min(start + self.settings['evaluation_batch_size'], len(queries))
            with self.mixed():
                logits = self.model(torch.as_tensor(queries[start:stop], device=self.device),
                                    reservoir[start:stop].to(self.device), encoded)['logits']
            scores.append(logits.float().cpu().numpy())
        output = np.concatenate(scores)
        if not np.isfinite(output).all():
            raise FloatingPointError('Nonfinite predictions')
        return output


def evaluate(runner, folder, split, manifest, threshold=None):
    started = time.perf_counter()
    if manifest['mode'] == 'binary':
        queries, labels = load_split(folder, split)
        logits = runner.predict(queries, split)
        probabilities = expit(logits)
        metrics = binary_metrics(labels, probabilities, .5 if threshold is None else threshold)
        predictions = dict(queries=queries, labels=labels, logits=logits, probabilities=probabilities)
    else:
        with np.load(Path(folder) / (split + '_candidates.npz'), allow_pickle=False) as z:
            candidates = {k: z[k] for k in SCENARIOS}
        count = len(candidates['drug'])
        keys = np.concatenate([pack(candidates[k].reshape(-1, 3), manifest['sizes']) for k in SCENARIOS])
        unique, inverse = np.unique(keys, return_inverse=True)
        scores = runner.predict(unpack(unique, manifest['sizes']), split)
        mapped = scores[inverse].reshape(4, count, 30)
        ranking = {k: expected_ranking(mapped[i], (1, 2, 3)) for i, k in enumerate(SCENARIOS)}
        metrics = dict(ranking=ranking, macro_NDCG3=float(np.mean([v['NDCG@3'] for v in ranking.values()])))
        predictions = {k: mapped[i] for i, k in enumerate(SCENARIOS)}
    metrics['inference_seconds'] = time.perf_counter() - started
    return metrics, predictions


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def checkpoint(path, value):
    tmp = Path(path).with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def run(settings, smoke=False, evaluate_only=False):
    output = Path(settings['output'])
    manifest = read_manifest(settings['protocol'])
    seed_all(settings['seed'], settings['cpu_threads'])
    facts = np.load(Path(settings['protocol']) / 'train_facts.npy', allow_pickle=False)
    if not evaluate_only and (output / 'config.json').exists():
        raise FileExistsError('Use a new output directory; existing runs are never overwritten')
    output.mkdir(parents=True, exist_ok=True)
    if not evaluate_only:
        save_json(output / 'config.json', settings)
    runner = Runner(settings, manifest, facts)
    selection_key = 'AUC' if manifest['mode'] == 'binary' else 'macro_NDCG3'
    queries, labels = load_split(settings['protocol'], 'train')
    if smoke:
        ids = np.r_[np.flatnonzero(labels == 1)[:2], np.flatnonzero(labels == 0)[:2]]
        runner.model.train()
        loss, grad = runner.step(queries[ids], labels[ids])
        logits = runner.predict(queries[ids])
        result = dict(passed=True, loss=loss, gradient_norm=grad, logits=logits.tolist(), records=len(ids))
        save_json(output / 'smoke.json', result)
        print(json.dumps(result), flush=True)
        runner.index.close()
        return
    if not evaluate_only:
        save_json(output / 'environment.json', dict(torch=torch.__version__, numpy=np.__version__,
                  device=str(runner.device), parameters=sum(p.numel() for p in runner.model.parameters()),
                  gpu=torch.cuda.get_device_name(runner.device) if runner.device.type == 'cuda' else None,
                  protocol_sha256=fingerprint(Path(settings['protocol']) / 'manifest.json')))
        history, best, stale = [], -float('inf'), 0
        for epoch in range(1, settings['max_epochs'] + 1):
            runner.model.train()
            if runner.device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(runner.device)
            synchronize(runner.device)
            started = time.perf_counter()
            order = np.random.default_rng(np.random.SeedSequence([settings['seed'], epoch])).permutation(len(queries))
            total_loss, grad_sum, updates = 0., 0., 0
            for start in range(0, len(order), settings['batch_size']):
                ids = order[start:start + settings['batch_size']]
                loss, grad = runner.step(queries[ids], labels[ids])
                total_loss += loss * len(ids)
                grad_sum += grad
                updates += 1
            synchronize(runner.device)
            train_seconds = time.perf_counter() - started
            valid, _ = evaluate(runner, settings['protocol'], 'valid', manifest)
            if valid[selection_key] > best + settings['min_delta']:
                best, stale = valid[selection_key], 0
                checkpoint(output / 'best.pt', dict(model=runner.model.state_dict(), epoch=epoch,
                           settings=settings, validation=valid))
            else:
                stale += 1
            row = dict(epoch=epoch, loss=total_loss/len(queries), gradient_norm=grad_sum/updates,
                       updates=updates, training_seconds=train_seconds, validation=valid,
                       peak_gpu_bytes=torch.cuda.max_memory_allocated(runner.device) if runner.device.type=='cuda' else 0,
                       patience_used=stale)
            history.append(row)
            save_json(output / 'history.json', history)
            checkpoint(output / 'last.pt', dict(model=runner.model.state_dict(), optimizer=runner.optimizer.state_dict(),
                       settings=settings, epoch=epoch, best=best, stale=stale))
            save_json(output / 'status.json', dict(phase='training', **row))
            print(json.dumps(row), flush=True)
            if stale >= settings['patience']:
                break
        selected = torch.load(output / 'best.pt', map_location=runner.device, weights_only=False)
        runner.model.load_state_dict(selected['model'])
        valid, predictions = evaluate(runner, settings['protocol'], 'valid', manifest)
        threshold = best_f1_threshold(predictions['labels'], predictions['probabilities']) if manifest['mode']=='binary' else None
        freeze = dict(selected_epoch=selected['epoch'], selection='validation '+selection_key,
                      best_validation=best, threshold=threshold, test_used_for_selection=False)
        save_json(output / 'frozen_selection.json', freeze)
    else:
        selected = torch.load(output / 'best.pt', map_location=runner.device, weights_only=False)
        runner.model.load_state_dict(selected['model'])
        freeze = json.loads((output / 'frozen_selection.json').read_text())
        threshold = freeze['threshold']
    # No test candidate labels are evaluated until the checkpoint and threshold are frozen.
    result = dict(selection=freeze)
    for split in ['valid', 'test', 'independent']:
        metrics, predictions = evaluate(runner, settings['protocol'], split, manifest, threshold)
        result['validation' if split == 'valid' else split] = metrics
        np.savez_compressed(output / (split + '_predictions.npz'), **predictions)
    save_json(output / 'result.json', result)
    save_json(output / 'status.json', dict(phase='complete', **freeze))
    runner.index.close()
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output')
    parser.add_argument('--device')
    parser.add_argument('--max-epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--microbatch', type=int)
    parser.add_argument('--evaluation-batch-size', type=int)
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Only four training records, forward/backward check')
    parser.add_argument('--evaluate-only', action='store_true', help='Evaluate saved best.pt using frozen threshold')
    args = parser.parse_args()
    settings = json.loads(Path(args.config).read_text())
    for key in ['seed','output','device','max_epochs','batch_size','microbatch','evaluation_batch_size']:
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    if args.no_amp:
        settings['amp'] = False
    for key in ['batch_size','microbatch','evaluation_batch_size','max_epochs','patience','cpu_threads']:
        if settings[key] < 1:
            raise ValueError('Expected positive setting: ' + key)
    if args.evaluate_only:
        saved = json.loads((Path(settings['output']) / 'config.json').read_text())
        if args.device:
            saved['device'] = args.device
        settings = saved
    run(settings, args.smoke, args.evaluate_only)

if __name__ == '__main__':
    main()
