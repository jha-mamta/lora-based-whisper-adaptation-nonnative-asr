"""Task 4 zero-shot Whisper-small baseline on V4's seven-class splits.

No training, LoRA adapters, V3/V4 checkpoint loading, or augmentation.
Default decoding matches V4 test evaluation (English, transcribe, five beams).
Use --num-beams 1 for a separate greedy baseline; the original notebook used
model-default decoding. Metrics use V4's shared text normalization.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from jiwer import wer, cer, wil

MODEL_NAME = 'openai/whisper-small'
CLASS_NAMES = ['arabic', 'mandarin', 'hindi', 'korean', 'spanish', 'vietnamese', 'native']
EXPECTED = {
    'train': [2103, 2261, 2263, 2262, 2264, 2264, 2260],
    'val': [1130, 1131, 1130, 1131, 1007, 1132, 1100],
    'test': [1132, 1132, 1131, 1131, 1131, 1132, 1135],
}


def project_root():
    start = Path(__file__).resolve().parent
    for candidate in (start, start.parent, start.parent.parent):
        if (candidate / 'data/l2arctic_splits/config.json').is_file():
            return candidate
    raise FileNotFoundError('Cannot locate data/l2arctic_splits/config.json')


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def load_splits(root):
    """Validate all split counts, speaker isolation, and local audio paths."""
    l2_audio_root = Path(os.environ.get(
        'MIRRORSPEECH_L2_AUDIO_DIR', root / 'data/l2arctic_extracted'
    )).expanduser().resolve()
    libri_root = Path(os.environ.get(
        'MIRRORSPEECH_LIBRI_ROOT', root / 'data/LibriSpeech'
    )).expanduser().resolve()
    indices = {}
    for native, folder, extension in (
        (False, l2_audio_root, '*.wav'),
        (True, libri_root, '*.flac'),
    ):
        index = defaultdict(list)
        for path in folder.rglob(extension):
            index[path.name].append(path)
        indices[native] = index
    splits, manifest_hashes = {}, {}
    for split in EXPECTED:
        records = []
        for native, manifest in (
            (False, root / f'data/l2arctic_splits/l2arctic_{split}.json'),
            (True, root / f'data/librispeech_splits/librispeech_{split}.json'),
        ):
            raw = manifest.read_bytes()
            manifest_hashes[str(manifest.relative_to(root))] = hashlib.sha256(raw).hexdigest()
            for original in json.loads(raw):
                record = dict(original)
                name = str(record['wav_path']).replace('\\', '/').split('/')[-1]
                candidates = indices[native][name]
                if not native:
                    candidates = [p for p in candidates if record['speaker'] in p.parts]
                if len(candidates) != 1:
                    raise FileNotFoundError(f'Expected exactly one local audio match: {record["wav_path"]}, found {candidates}')
                record['wav_path'] = str(candidates[0])
                record['transcript'] = str(record['transcript']).strip().lower()
                record['class_name'] = 'native' if native else str(record['language']).lower()
                if record['class_name'] not in CLASS_NAMES:
                    raise ValueError(f'Unknown class: {record["class_name"]}')
                record['accent_id'] = CLASS_NAMES.index(record['class_name'])
                records.append(record)
        counts = Counter(r['class_name'] for r in records)
        expected = dict(zip(CLASS_NAMES, EXPECTED[split]))
        if dict(counts) != expected:
            raise ValueError(f'{split} counts mismatch: {dict(counts)} != {expected}')
        splits[split] = records
        print(f'{split}: {len(records):,} samples | {dict(counts)}')
    for native in (False, True):
        speakers = {
            split: {r['speaker'] for r in records if (r['class_name'] == 'native') == native}
            for split, records in splits.items()
        }
        for left, right in (('train', 'val'), ('train', 'test'), ('val', 'test')):
            overlap = speakers[left] & speakers[right]
            if overlap:
                raise ValueError(f'Speaker leakage {left}/{right}: {overlap}')
    print('All local audio paths, per-class counts, and speaker-disjoint splits verified.')
    return splits, manifest_hashes


class BaselineDataset(Dataset):
    def __init__(self, records, processor, cache_path, target_sr=16000, use_cache=True):
        self.records, self.processor = records, processor
        self.cache_path, self.target_sr = str(cache_path), target_sr
        self.cache = None
        manifest_path = cache_path.with_name('test_features_manifest.json')
        signature = {
            'count': len(records), 'first_wav': records[0]['wav_path'],
            'last_wav': records[-1]['wav_path'], 'first_transcript': records[0]['transcript'],
        }
        if use_cache and cache_path.is_file() and manifest_path.is_file():
            if json.loads(manifest_path.read_text()) == signature:
                cached = np.load(cache_path, mmap_mode='r')
                if cached.shape == (len(records), 80, 3000) and cached.dtype == np.float16:
                    self.cache, self.processor = cached, None
        print('Features:', self.cache_path if self.cache is not None else 'computed from local audio (no augmentation)')

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_reopen_cache'] = self.cache is not None
        state['cache'] = None
        return state

    def __setstate__(self, state):
        reopen = state.pop('_reopen_cache', False)
        self.__dict__.update(state)
        if reopen:
            self.cache = np.load(self.cache_path, mmap_mode='r')

    def __getitem__(self, idx):
        record = self.records[idx]
        if self.cache is not None:
            features = torch.from_numpy(np.array(self.cache[idx], dtype=np.float32, copy=True))
        else:
            audio, sr = sf.read(record['wav_path'], dtype='float32')
            waveform = torch.from_numpy(audio)
            if waveform.ndim > 1:
                waveform = waveform.mean(dim=1)
            if sr != self.target_sr:
                waveform = torchaudio.functional.resample(waveform, sr, self.target_sr)
            features = self.processor(waveform.numpy(), sampling_rate=self.target_sr,
                                      return_tensors='pt').input_features[0]
        return features, idx


def normalize_text(text):
    text = re.sub(r"[^\w\s']", ' ', text.lower().strip())
    return re.sub(r'\s+', ' ', text).strip()


def metrics(refs, hyps, device, skip_bertscore=False):
    refs, hyps = [normalize_text(x) for x in refs], [normalize_text(x) for x in hyps]
    result = {'wer': float(wer(refs, hyps)), 'cer': float(cer(refs, hyps)),
              'ser': sum(r != h for r, h in zip(refs, hyps)) / len(refs),
              'wil': float(wil(refs, hyps)), 'per': None, 'bertscore_f1': None}
    try:
        from g2p_en import G2p
        g2p = G2p()
        def phones(text):
            return ' '.join(str(p) for p in g2p(text) if str(p).strip() and p != ' ')
        result['per'] = float(wer([phones(x) for x in refs], [phones(x) for x in hyps]))
    except Exception as exc:
        print(f'PER unavailable (no character fallback): {exc}')
    if not skip_bertscore:
        try:
            from bert_score import score
            _, _, f1 = score(hyps, refs, lang='en', verbose=False, device=str(device))
            result['bertscore_f1'] = float(f1.mean().item())
        except Exception as exc:
            print(f'BERTScore unavailable: {exc}')
    return {**{k: round(v, 4) if v is not None else None for k, v in result.items()},
            'num_samples': len(refs)}


def run(args, root, run_name):
    splits, hashes = load_splits(root)
    if args.check_data:
        return
    device = torch.device(args.device)
    print('Device:', device, '| beams:', args.num_beams, '| batch:', args.batch_size, '| workers:', args.workers)
    processor = WhisperProcessor.from_pretrained(MODEL_NAME)
    config = json.loads((root / 'data/l2arctic_splits/config.json').read_text())
    target_sr = int(config.get('target_sample_rate', 16000))
    if target_sr != processor.feature_extractor.sampling_rate:
        raise ValueError('Dataset sample rate does not match Whisper processor')
    records = splits['test']
    dataset = BaselineDataset(records, processor, root / 'feature_cache/test_features_float16.npy',
                              target_sr, use_cache=not args.no_cache)
    if args.smoke_test:
        # Keep original cache indices while selecting one sample from every class.
        indices = [next(i for i, r in enumerate(records) if r['class_name'] == name) for name in CLASS_NAMES]
        dataset = torch.utils.data.Subset(dataset, indices)
    loader_kwargs = {'batch_size': args.batch_size, 'num_workers': args.workers,
                     'shuffle': False, 'pin_memory': device.type == 'cuda'}
    if args.workers:
        loader_kwargs['prefetch_factor'] = 2
    loader = DataLoader(dataset, **loader_kwargs)
    # Load only the untouched pretrained model, never a MirrorSpeech checkpoint.
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME).to(device).eval()
    model.config.use_cache = True
    predictions_path = root / 'checkpoints' / f'{run_name}_predictions.jsonl'
    grouped = defaultdict(lambda: ([], []))
    start = time.perf_counter()
    with predictions_path.open('w', encoding='utf-8') as handle, torch.inference_mode():
        for batch_idx, (features, indices) in enumerate(loader):
            features = features.to(device, non_blocking=True)
            # Match V4's four-sample beam-search chunks and float32 generation.
            chunk_size = min(4, len(features)) if args.num_beams > 1 else len(features)
            hyps = []
            for offset in range(0, len(features), chunk_size):
                tokens = model.generate(input_features=features[offset:offset + chunk_size],
                                        language='en', task='transcribe', num_beams=args.num_beams)
                hyps.extend(processor.batch_decode(tokens, skip_special_tokens=True))
            for index, hyp in zip(indices.tolist(), hyps):
                record = records[index]
                refs, predictions = grouped[record['class_name']]
                refs.append(record['transcript'])
                predictions.append(hyp)
                handle.write(json.dumps({'index': index, 'source_id': record.get('source_id'),
                    'wav_path': record['wav_path'], 'class_name': record['class_name'],
                    'reference': record['transcript'], 'prediction': hyp}, ensure_ascii=False) + '\n')
            handle.flush()
            if batch_idx % 10 == 0 or batch_idx + 1 == len(loader):
                elapsed = time.perf_counter() - start
                remaining = elapsed / (batch_idx + 1) * (len(loader) - batch_idx - 1)
                print(f'Batch {batch_idx + 1}/{len(loader)} | elapsed {elapsed/60:.1f} min | ETA {remaining/60:.1f} min')
    # Release Whisper before optional BERTScore uses the same GPU.
    del model, loader
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    results, all_refs, all_hyps = {}, [], []
    for name in CLASS_NAMES:
        refs, hyps = grouped[name]
        results[name.capitalize()] = metrics(refs, hyps, device, args.skip_bertscore)
        all_refs.extend(refs)
        all_hyps.extend(hyps)
    results['overall'] = metrics(all_refs, all_hyps, device, args.skip_bertscore)
    expected_total = 7 if args.smoke_test else 7924
    if results['overall']['num_samples'] != expected_total:
        raise RuntimeError('Evaluation did not cover every selected sample')
    output = root / 'checkpoints' / f'{run_name}_metrics.json'
    output.write_text(json.dumps(results, indent=2), encoding='utf-8')
    metadata = {'model': MODEL_NAME, 'mode': 'zero-shot', 'smoke_test': args.smoke_test,
        'num_beams': args.num_beams, 'language': 'en', 'task': 'transcribe',
        'batch_size': args.batch_size, 'workers': args.workers, 'device': str(device),
        'split_counts': EXPECTED, 'manifest_sha256': hashes, 'seconds': time.perf_counter() - start,
        'normalization': "lowercase; replace non-word/non-space/non-apostrophe with space; collapse whitespace",
        'predictions_path': str(predictions_path), 'metrics_path': str(output)}
    output.with_name(f'{run_name}_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    for name, values in results.items():
        print(name, json.dumps(values))
    print('Metrics:', output)
    print('Predictions:', predictions_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-data', action='store_true', help='Validate splits and audio without loading models')
    parser.add_argument('--smoke-test', action='store_true', help='Evaluate one sample per class; separate outputs')
    parser.add_argument('--no-cache', action='store_true', help='Compute features directly from audio')
    parser.add_argument('--skip-bertscore', action='store_true')
    parser.add_argument('--num-beams', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=int(os.environ.get('MIRRORSPEECH_BATCH_SIZE', '32')))
    parser.add_argument('--workers', type=int, default=int(os.environ.get('MIRRORSPEECH_NUM_WORKERS', '8')))
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or args.num_beams < 1:
        parser.error('batch-size and num-beams must be positive; workers must be nonnegative')
    root = project_root()
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    mode = 'check' if args.check_data else 'smoke' if args.smoke_test else 'full'
    run_name = f'task4_baseline_7class_{mode}_b{args.num_beams}_{stamp}'
    (root / 'logs').mkdir(exist_ok=True)
    (root / 'checkpoints').mkdir(exist_ok=True)
    stdout, stderr = sys.stdout, sys.stderr
    with (root / 'logs' / f'{run_name}.log').open('w', encoding='utf-8') as handle:
        sys.stdout, sys.stderr = Tee(stdout, handle), Tee(stderr, handle)
        try:
            print('MirrorSpeech Task 4 zero-shot baseline | root:', root)
            run(args, root, run_name)
        except Exception:
            import traceback
            traceback.print_exc()
            raise
        finally:
            sys.stdout, sys.stderr = stdout, stderr


if __name__ == '__main__':
    mp.freeze_support()
    main()
