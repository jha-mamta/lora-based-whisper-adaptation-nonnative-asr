import os
import gc
import re
import json
import math
import random
import zipfile
import sys
import time
import multiprocessing as mp
from functools import partial
from datetime import datetime
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T

from jiwer import wer, cer, wil
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import Dataset, DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor, WhisperTokenizer
from bert_score import score as bertscore_score

from torch.cuda.amp import GradScaler, autocast

import warnings
warnings.filterwarnings("ignore")

# Reproducibility script for the paper's LoRA + auxiliary content-accent/LCMA model.
# Training starts from openai/whisper-small and selects the checkpoint with the
# lowest speaker-disjoint validation WER before five-beam test evaluation.

# =========================================================
# Config (revised seven-class experiment)
# =========================================================
SEED = 42

PER_ACCENT_TRAIN = None        # use every available training record
VAL_LIMIT = None
TEST_LIMIT = None

BATCH_SIZE = int(os.environ.get("MIRRORSPEECH_BATCH_SIZE", "32"))
NUM_WORKERS = int(os.environ.get("MIRRORSPEECH_NUM_WORKERS", "2"))
NUM_EPOCHS = 50
SCHEDULE_EPOCHS = 3            # cosine reaches its floor on this horizon
MODEL_NAME = "openai/whisper-small"
PATIENCE = 5                   # stop after five consecutive epochs without WER improvement
# 2e-5 was stable at batch 16. The collapsed run used batch 32 at the same rate.
REFERENCE_BATCH_SIZE = 16
REFERENCE_LR = 2e-5
LR = REFERENCE_LR * (REFERENCE_BATCH_SIZE / BATCH_SIZE)
LOG_EVERY = 50
MAX_VAL_WER_BATCHES = None     # full validation
SAVE_EVERY_N_BATCHES = 100
VAL_NUM_BEAMS = 1              # greedy decoding while selecting checkpoints
TEST_NUM_BEAMS = 5             # beam search for the reported test numbers

RUN_NAME = os.environ.get("MIRRORSPEECH_RUN_NAME", "lora_lcma_50ep")
FEATURE_CACHE_DIR_NAME = "feature_cache"

# Windows DataLoader workers import this file as ``__mp_main__``. They must
# not repeat the parent process's extraction and manifest/DataLoader setup.
_IS_DATALOADER_WORKER = mp.current_process().name != "MainProcess"

# Fill this only after running the revised Task 4 baseline on the same test set.
TASK4_BASELINE = None

ACCENT_LOSS_ALPHA = 0.5
LCMA_BETA = 0.5

# =========================================================
# Reproducibility
# =========================================================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

if not _IS_DATALOADER_WORKER and not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is required. In Colab, select Runtime > Change runtime type > GPU "
        "before running this script."
    )
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def resolve_project_root():
    """Resolve an explicit root, the local project, or a mounted Drive shortcut."""
    override = os.environ.get("MIRRORSPEECH_PROJECT_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    start = Path(__file__).resolve().parent
    candidates = [
        start, start.parent, start.parent.parent,
        Path("/content/drive/MyDrive/ASR_AAIML"),
    ]
    for candidate in candidates:
        if (candidate / "data" / "l2arctic_splits" / "config.json").is_file():
            return candidate
    return start


def env_path(name, default):
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else Path(default).resolve()


PROJECT_ROOT = resolve_project_root()
DATA_ROOT = env_path("MIRRORSPEECH_DATA_ROOT", PROJECT_ROOT / "data")
SPLITS_DIR = env_path("MIRRORSPEECH_L2_SPLITS_DIR", DATA_ROOT / "l2arctic_splits")
LIBRI_SPLITS_DIR = env_path("MIRRORSPEECH_LIBRI_SPLITS_DIR", DATA_ROOT / "librispeech_splits")
LIBRI_ROOT = env_path("MIRRORSPEECH_LIBRI_ROOT", DATA_ROOT / "LibriSpeech")
LIBRI_LOCAL = LIBRI_ROOT
DRIVE_ZIP_DIR = env_path("MIRRORSPEECH_L2_ZIP_DIR", PROJECT_ROOT / "L2 Arctic Data")
IS_COLAB = Path("/content").is_dir()
WORK_ROOT = env_path(
    "MIRRORSPEECH_WORK_ROOT",
    Path("/content/mirrorspeech_v4") if IS_COLAB else PROJECT_ROOT / "colab_work",
)
EXTRACT_PATH = env_path("MIRRORSPEECH_L2_AUDIO_DIR", WORK_ROOT / "l2arctic_extracted")
FEATURE_CACHE_DIR = env_path("MIRRORSPEECH_FEATURE_CACHE_DIR", WORK_ROOT / FEATURE_CACHE_DIR_NAME)
OUTPUT_ROOT = env_path("MIRRORSPEECH_OUTPUT_ROOT", PROJECT_ROOT / "outputs" / RUN_NAME)
CKPT_DIR = env_path("MIRRORSPEECH_CKPT_DIR", OUTPUT_ROOT / "checkpoints")
LOG_DIR = env_path("MIRRORSPEECH_LOG_DIR", OUTPUT_ROOT / "logs")
for output_directory in (EXTRACT_PATH, CKPT_DIR, FEATURE_CACHE_DIR, LOG_DIR):
    output_directory.mkdir(parents=True, exist_ok=True)


class _Tee:
    """Write console output to both the terminal and a persistent run log."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


if not _IS_DATALOADER_WORKER:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    LOG_PATH = LOG_DIR / f"{RUN_NAME}_{datetime.now():%Y%m%d_%H%M%S}.log"
    _log_handle = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.__stdout__, _log_handle)
    sys.stderr = _Tee(sys.__stderr__, _log_handle)

    print("=" * 70)
    print("MirrorSpeech LoRA + Auxiliary Content-Accent/LCMA Training")
    print("=" * 70)
    print("Device:", DEVICE)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("=" * 70)
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("SPLITS_DIR :", SPLITS_DIR)
    print("LIBRI_ROOT :", LIBRI_ROOT)
    print("CKPT_DIR   :", CKPT_DIR)
    print("LOG_PATH   :", LOG_PATH)
    print("Batch size :", BATCH_SIZE)
    print("Workers    :", NUM_WORKERS)
    print(f"Epochs     : {NUM_EPOCHS} | schedule epochs: {SCHEDULE_EPOCHS} | patience: {PATIENCE}")
    print(f"LR         : {LR:.2e} = {REFERENCE_LR:.0e} * ({REFERENCE_BATCH_SIZE} / {BATCH_SIZE})")
    print("Val beams  :", VAL_NUM_BEAMS, "| test beams:", TEST_NUM_BEAMS)

assert os.path.exists(os.path.join(SPLITS_DIR, "config.json")), f"Missing {SPLITS_DIR}/config.json"
assert os.path.exists(os.path.join(LIBRI_SPLITS_DIR, "config.json")), f"Missing {LIBRI_SPLITS_DIR}/config.json"
assert LIBRI_ROOT.is_dir(), f"Missing LibriSpeech audio directory: {LIBRI_ROOT}"

with open(os.path.join(SPLITS_DIR, "config.json")) as f:
    config = json.load(f)

CLASS_NAMES = ["arabic", "mandarin", "hindi", "korean", "spanish", "vietnamese", "native"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
ACCENT_MAP = {i: name.capitalize() for i, name in enumerate(CLASS_NAMES)}
NUM_ACCENT_CLASSES = len(CLASS_NAMES)
TARGET_SR = int(config.get("target_sample_rate", 16000))

print("Class map:", ACCENT_MAP)
print("Num accent classes:", NUM_ACCENT_CLASSES)
print("Target sample rate:", TARGET_SR)

# =========================================================
# Extract data
# =========================================================
SPEAKERS = [
    "RRBI", "SVBI", "TNI", "NJS",
    "HQTV", "MBMPS", "NCC", "TXHC",
    "HJK", "HKK", "YDCK", "YKWK",
    "ABA", "YBAA", "SKA", "ZHAA",
    "ASI", "BWC", "EBVS", "ERMS",
    "LXC", "PNV", "THV", "TLV"
]

for spk in (SPEAKERS if not _IS_DATALOADER_WORKER else ()):
    spk_wav_dir = os.path.join(EXTRACT_PATH, spk, "wav")
    zip_path = os.path.join(DRIVE_ZIP_DIR, f"{spk}.zip")

    already_extracted = any(
        p.is_dir() and any(p.rglob("*.wav"))
        for p in Path(EXTRACT_PATH).rglob(spk)
        if p.name == spk
    )
    if already_extracted:
        print(f"Already extracted: {spk}")
        continue

    if not os.path.exists(zip_path):
        print(f"Missing zip for {spk}: {zip_path}")
        continue

    print(f"Extracting {spk}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(EXTRACT_PATH)

_l2_audio_index = defaultdict(list)
for _audio_path in (Path(EXTRACT_PATH).rglob("*.wav") if not _IS_DATALOADER_WORKER else ()):
    _l2_audio_index[_audio_path.name].append(_audio_path)
_libri_audio_index = defaultdict(list)
for _audio_path in (Path(LIBRI_ROOT).rglob("*.flac") if not _IS_DATALOADER_WORKER else ()):
    _libri_audio_index[_audio_path.name].append(_audio_path)

def resolve_l2_path(record):
    original = Path(str(record["wav_path"]).replace("\\", "/"))
    if original.is_file():
        return str(original)
    matches = [
        p for p in _l2_audio_index[original.name]
        if p.is_file() and record["speaker"] in p.parts
    ]
    if len(matches) != 1:
        raise FileNotFoundError((record.get("source_id"), str(original), [str(x) for x in matches[:3]]))
    return str(matches[0])

def resolve_librispeech_path(orig_path):
    original = Path(str(orig_path).replace("\\", "/"))
    if original.is_file():
        return str(original)
    normalized = str(original).replace("\\", "/")
    candidates = []
    if "librispeech/" in normalized.lower():
        start = normalized.lower().find("librispeech/") + len("librispeech/")
        tail = normalized[start:]
        candidates.extend([
            Path(LIBRI_ROOT) / tail,
            Path(LIBRI_LOCAL) / tail,
        ])
    candidates.extend(_libri_audio_index[original.name])
    flat = []
    for group in candidates:
        if isinstance(group, Path):
            flat.append(group)
        else:
            flat.extend(group)
    flat = list(dict.fromkeys(p for p in flat if p.is_file()))
    if not flat:
        raise FileNotFoundError(f"Could not locate LibriSpeech audio: {orig_path}")
    if len(flat) != 1:
        raise FileNotFoundError(f"Ambiguous LibriSpeech audio: {orig_path}: {flat[:3]}")
    return str(flat[0])

def load_l2(split_name):
    with open(os.path.join(SPLITS_DIR, f"l2arctic_{split_name}.json")) as f:
        records = json.load(f)
    for r in records:
        r["wav_path"] = resolve_l2_path(r)
        r["transcript"] = str(r["transcript"]).strip().lower()
        r["class_name"] = str(r["language"]).lower()
        r["accent_id"] = CLASS_TO_ID[r["class_name"]]
    return records

def load_native(split_name):
    with open(os.path.join(LIBRI_SPLITS_DIR, f"librispeech_{split_name}.json")) as f:
        records = json.load(f)
    output = []
    for r in records:
        x = dict(r)
        x["wav_path"] = resolve_librispeech_path(x["wav_path"])
        x["transcript"] = str(x["transcript"]).strip().lower()
        x["class_name"] = "native"
        x["accent_id"] = CLASS_TO_ID["native"]
        x["speaker"] = x.get("speaker", "librispeech")
        output.append(x)
    return output

def maybe_limit(records, limit=None, seed=SEED):
    if limit is None:
        return records
    records = records.copy()
    rng = random.Random(seed)
    rng.shuffle(records)
    return records[:limit]

train_records = [] if _IS_DATALOADER_WORKER else load_l2("train") + load_native("train")
val_records = [] if _IS_DATALOADER_WORKER else load_l2("val") + load_native("val")
test_records = [] if _IS_DATALOADER_WORKER else load_l2("test") + load_native("test")
val_records = maybe_limit(val_records, VAL_LIMIT)
test_records = maybe_limit(test_records, TEST_LIMIT)

print("Dataset sizes:")
print("  Train:", len(train_records))
print("  Val  :", len(val_records))
print("  Test :", len(test_records))
print("Classes:", CLASS_NAMES)
for split_name, split_records in (
    ("Train", train_records),
    ("Val", val_records),
    ("Test", test_records),
):
    split_counts = Counter(r["class_name"] for r in split_records)
    print("  ", split_name, "by class:", dict(sorted(split_counts.items())))
assert _IS_DATALOADER_WORKER or len(train_records) == 15677, len(train_records)
assert _IS_DATALOADER_WORKER or len(val_records) == 7761, len(val_records)
assert _IS_DATALOADER_WORKER or len(test_records) == 7924, len(test_records)
assert _IS_DATALOADER_WORKER or set(r["accent_id"] for r in train_records) == set(range(7))

# Re-check the critical speaker-disjoint property before training.
def _l2_only(records):
    return [r for r in records if r["class_name"] != "native"]

for left_name, left, right_name, right in (
    ("train", _l2_only(train_records), "val", _l2_only(val_records)),
    ("train", _l2_only(train_records), "test", _l2_only(test_records)),
    ("val", _l2_only(val_records), "test", _l2_only(test_records)),
):
    overlap = set(r["speaker"] for r in left) & set(r["speaker"] for r in right)
    assert not overlap, f"Speaker leakage between {left_name} and {right_name}: {sorted(overlap)}"

# The selected LibriSpeech manifests are also speaker-disjoint.
for left_name, left, right_name, right in (
    ("train", train_records, "val", val_records),
    ("train", train_records, "test", test_records),
    ("val", val_records, "test", test_records),
):
    left_native = {r["speaker"] for r in left if r["class_name"] == "native"}
    right_native = {r["speaker"] for r in right if r["class_name"] == "native"}
    overlap = left_native & right_native
    assert not overlap, f"LibriSpeech speaker leakage between {left_name} and {right_name}: {sorted(overlap)}"

l2_speakers = {r["speaker"] for r in _l2_only(train_records + val_records + test_records)}
assert _IS_DATALOADER_WORKER or len(l2_speakers) == 24, f"Expected 24 L2 speakers, found {len(l2_speakers)}"
print("Speaker-disjoint check passed for all 24 L2-ARCTIC speakers.")

for aid, cnt in sorted(Counter(r["accent_id"] for r in train_records).items()):
    print(f"  {ACCENT_MAP[aid]:10s}: {cnt}")

# =========================================================
# Processor + Augmentation + Dataset
# =========================================================
if _IS_DATALOADER_WORKER:
    # The Dataset object carries the parent processor. Workers only need a
    # tokenizer for collate_fn and should not load the full processor here.
    processor = None
    forced_decoder_ids = None
else:
    processor = WhisperProcessor.from_pretrained(MODEL_NAME)
    forced_decoder_ids = processor.get_decoder_prompt_ids(language="en", task="transcribe")
    print("Whisper processor ready.")

_collate_tokenizer = None

def speed_perturb_augment(waveform, sample_rate, speed_range=(0.95, 1.05)):
    speed_factor = random.uniform(*speed_range)
    waveform_out, _ = T.Speed(orig_freq=sample_rate, factor=speed_factor)(waveform)
    new_sr = int(sample_rate * speed_factor)
    if new_sr != sample_rate:
        waveform_out = T.Resample(new_sr, sample_rate)(waveform_out)
    return waveform_out

def spec_augment(features, freq_mask_param=15, time_mask_param=40, num_masks=2):
    features = features.clone()
    for _ in range(num_masks):
        features = T.FrequencyMasking(freq_mask_param)(features)
        features = T.TimeMasking(time_mask_param)(features)
    return features


def load_waveform(record, target_sr):
    waveform, sr = sf.read(record["wav_path"])
    waveform = torch.tensor(waveform, dtype=torch.float32)

    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    else:
        waveform = waveform.T

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr != target_sr:
        waveform = T.Resample(sr, target_sr)(waveform)
    return waveform


class MirrorSpeechDataset(Dataset):
    def __init__(self, records, processor, augment=False, target_sr=16000, cache_path=None):
        self.records = records
        self.augment = augment
        self.target_sr = target_sr
        self.cache_path = cache_path
        self.feature_cache = None
        self.processor = processor
        if cache_path is not None and os.path.isfile(cache_path):
            self._try_load_feature_cache(cache_path)

    def _try_load_feature_cache(self, cache_path):
        manifest_path = feature_cache_manifest_path(cache_path)
        expected = feature_cache_signature(self.records)
        if not manifest_path.is_file():
            print(f"Ignoring feature cache without a manifest: {cache_path}")
            return
        with open(manifest_path) as handle:
            manifest = json.load(handle)
        if manifest != expected:
            print(f"Ignoring feature cache; manifest does not match this split: {cache_path}")
            return
        cached = np.load(cache_path, mmap_mode="r")
        if cached.shape[0] != len(self.records) or cached.shape[1:] != (80, 3000):
            print(f"Ignoring feature cache; shape is {cached.shape}: {cache_path}")
            return
        self.feature_cache = cached
        self.processor = None
        print(f"Using feature cache: {cache_path} ({cached.shape[0]} clips)")

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_reopen_cache"] = state["feature_cache"] is not None
        state["feature_cache"] = None
        return state

    def __setstate__(self, state):
        reopen = state.pop("_reopen_cache", False)
        self.__dict__.update(state)
        if reopen:
            self.feature_cache = np.load(self.cache_path, mmap_mode="r")

    def __getitem__(self, idx):
        r = self.records[idx]
        if self.feature_cache is not None:
            input_features = torch.from_numpy(
                np.array(self.feature_cache[idx], dtype=np.float32, copy=True)
            )
        else:
            waveform = load_waveform(r, self.target_sr)
            if self.augment and random.random() < 0.5:
                waveform = speed_perturb_augment(waveform, self.target_sr)

            audio = waveform.squeeze(0).cpu().numpy().astype(np.float32, copy=False)
            input_features = self.processor(
                audio,
                sampling_rate=self.target_sr,
                return_tensors="pt",
            ).input_features.squeeze(0)

        if self.augment:
            input_features = spec_augment(input_features)

        return {
            "input_features": input_features,
            "transcript": r["transcript"],
            "accent_id": torch.tensor(r["accent_id"], dtype=torch.long),
        }

def collate_fn(batch, tokenizer=None):
    global _collate_tokenizer
    if tokenizer is None and _collate_tokenizer is None:
        _collate_tokenizer = (
            processor.tokenizer
            if processor is not None
            else WhisperTokenizer.from_pretrained(MODEL_NAME)
        )
    tokenizer = tokenizer or _collate_tokenizer
    input_features = torch.stack([x["input_features"] for x in batch])
    transcripts = [x["transcript"] for x in batch]
    accent_ids = torch.stack([x["accent_id"] for x in batch])

    tokenized = tokenizer(
        transcripts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=448,
    )
    labels = tokenized.input_ids
    labels[labels == tokenizer.pad_token_id] = -100

    return {
        "input_features": input_features,
        "labels": labels,
        "transcripts": transcripts,
        "accent_ids": accent_ids,
    }


def feature_cache_path(split_name):
    return str(FEATURE_CACHE_DIR / f"{split_name}_features_float16.npy")

def feature_cache_manifest_path(cache_path):
    name = Path(cache_path).name.replace("_features_float16.npy", "_features_manifest.json")
    return Path(cache_path).with_name(name)

def feature_cache_signature(records):
    if not records:
        return {"count": 0, "first_wav": "", "last_wav": "", "first_transcript": ""}
    return {
        "count": len(records),
        "first_wav": records[0]["wav_path"],
        "last_wav": records[-1]["wav_path"],
        "first_transcript": records[0]["transcript"],
    }


train_dataset = None if _IS_DATALOADER_WORKER else MirrorSpeechDataset(
    train_records, processor, augment=True, target_sr=TARGET_SR,
    cache_path=feature_cache_path("train"),
)
val_dataset = None if _IS_DATALOADER_WORKER else MirrorSpeechDataset(
    val_records, processor, augment=False, target_sr=TARGET_SR,
    cache_path=feature_cache_path("val"),
)
test_dataset = None if _IS_DATALOADER_WORKER else MirrorSpeechDataset(
    test_records, processor, augment=False, target_sr=TARGET_SR,
    cache_path=feature_cache_path("test"),
)

print("Datasets ready.")

def _make_loader(dataset, shuffle=False, drop_last=False):
    if _IS_DATALOADER_WORKER:
        return None
    pin_memory = torch.cuda.is_available()
    persistent_workers = NUM_WORKERS > 0
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": BATCH_SIZE,
        "shuffle": shuffle,
        "num_workers": NUM_WORKERS,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
        "collate_fn": partial(collate_fn, tokenizer=processor.tokenizer),
        "drop_last": drop_last,
    }
    if persistent_workers:
        loader_kwargs["prefetch_factor"] = 2
    return DataLoader(**loader_kwargs)


train_loader = _make_loader(train_dataset, shuffle=True, drop_last=True)
val_loader = _make_loader(val_dataset)
test_loader = _make_loader(test_dataset)

print("Dataloaders ready:")
print("  Train batches:", len(train_loader) if train_loader is not None else "deferred")
print("  Val batches  :", len(val_loader) if val_loader is not None else "deferred")
print("  Test batches :", len(test_loader) if test_loader is not None else "deferred")

# =========================================================
# Model
# =========================================================
class ContentHead(nn.Module):
    def __init__(self, input_dim=768, output_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)

class AccentHead(nn.Module):
    def __init__(self, input_dim=768, accent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, accent_dim),
            nn.LayerNorm(accent_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x).mean(dim=1)

def accent_swap(content_vec, accent_vec):
    accent_expanded = accent_vec.unsqueeze(1).expand(-1, content_vec.size(1), -1)
    return torch.cat([content_vec, accent_expanded], dim=-1)

class AccentClassifier(nn.Module):
    def __init__(self, accent_dim=128, num_accents=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(accent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_accents),
        )

    def forward(self, x):
        return self.net(x)

class ReEncoder(nn.Module):
    def __init__(self, swap_dim=384, whisper_input_dim=80):
        super().__init__()
        self.projector = nn.Linear(swap_dim, whisper_input_dim)

    def forward(self, whisper_encoder, content_head, swapped):
        projected = self.projector(swapped).transpose(1, 2)
        whisper_input = F.interpolate(projected, size=3000, mode="linear", align_corners=False)
        # Keep this auxiliary path from updating ASR LoRA weights while
        # retaining differentiation with respect to the projected sequence.
        was_training = whisper_encoder.training
        whisper_encoder.eval()
        try:
            # Detached weights preserve gradients to the input/projector,
            # while LCMA cannot update Whisper's parameters (including LoRA).
            frozen_state = {
                name: value.detach()
                for name, value in whisper_encoder.named_parameters()
            }
            frozen_state.update(dict(whisper_encoder.named_buffers()))
            reencoded = torch.func.functional_call(
                whisper_encoder, frozen_state, (whisper_input,)
            ).last_hidden_state
        finally:
            whisper_encoder.train(was_training)
        return content_head(reencoded)

class LCMALoss(nn.Module):
    def __init__(self, beta=0.5):
        super().__init__()
        self.beta = beta
        self.mse = nn.MSELoss()

    def forward(self, original_content, reencoded_content):
        return self.beta * self.mse(original_content, reencoded_content)

class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.5):
        super().__init__()
        self.alpha = alpha
        self.accent_ce = nn.CrossEntropyLoss()
        self.lcma = LCMALoss(beta=beta)

    def forward(
        self,
        asr_loss,
        accent_logits,
        accent_labels,
        original_content=None,
        reencoded_content=None,
        use_lcma=True,
    ):
        accent_loss = self.accent_ce(accent_logits, accent_labels)
        if use_lcma and original_content is not None and reencoded_content is not None:
            lcma_loss = self.lcma(original_content, reencoded_content)
        else:
            lcma_loss = torch.tensor(0.0, device=asr_loss.device)

        total_loss = asr_loss + self.alpha * accent_loss + lcma_loss
        return {
            "total_loss": total_loss,
            "asr_loss": asr_loss,
            "accent_loss": accent_loss,
            "lcma_loss": lcma_loss,
        }

def build_model(device, num_accent_classes=NUM_ACCENT_CLASSES):
    whisper = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
    whisper.config.use_cache = False
    whisper.generation_config.language = "en"
    whisper.generation_config.task = "transcribe"
    whisper.generation_config.forced_decoder_ids = forced_decoder_ids

    for p in whisper.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM,
    )
    whisper = get_peft_model(whisper, lora_cfg).to(device)

    return {
        "whisper": whisper,
        "content_head": ContentHead().to(device),
        "accent_head": AccentHead().to(device),
        "accent_classifier": AccentClassifier(num_accents=num_accent_classes).to(device),
        "reencoder": ReEncoder().to(device),
        "criterion": CombinedLoss(alpha=ACCENT_LOSS_ALPHA, beta=LCMA_BETA),
    }

def build_optimizer(components, lr=LR):
    params = []
    for name, module in components.items():
        if name == "criterion":
            continue
        params.extend([p for p in module.parameters() if p.requires_grad])
    return torch.optim.AdamW(params, lr=lr)

def get_whisper_encoder(whisper):
    if hasattr(whisper, "get_encoder"):
        return whisper.get_encoder()
    if hasattr(whisper, "model") and hasattr(whisper.model, "encoder"):
        return whisper.model.encoder
    if hasattr(whisper, "base_model"):
        base = whisper.base_model
        if hasattr(base, "model") and hasattr(base.model, "encoder"):
            return base.model.encoder
        if hasattr(base, "model") and hasattr(base.model, "model") and hasattr(base.model.model, "encoder"):
            return base.model.model.encoder
    raise AttributeError("Could not find Whisper encoder")

def shift_tokens_right(labels, pad_token_id, decoder_start_token_id):
    shifted = labels.new_zeros(labels.shape)
    shifted[:, 1:] = labels[:, :-1].clone()
    shifted[:, 0] = decoder_start_token_id
    shifted[shifted == -100] = pad_token_id
    return shifted

def get_whisper_seq2seq_model(whisper):
    if hasattr(whisper, "get_base_model"):
        return whisper.get_base_model()
    if hasattr(whisper, "base_model") and hasattr(whisper.base_model, "model"):
        return whisper.base_model.model
    return whisper

def forward_pass(components, input_features, labels, accent_labels, use_accent_swap=True, use_lcma=True):
    whisper = components["whisper"]
    content_head = components["content_head"]
    accent_head = components["accent_head"]
    accent_classifier = components["accent_classifier"]
    reencoder = components["reencoder"]
    criterion = components["criterion"]

    seq2seq_model = get_whisper_seq2seq_model(whisper)
    model_cfg = seq2seq_model.config

    decoder_input_ids = shift_tokens_right(
        labels,
        pad_token_id=model_cfg.pad_token_id,
        decoder_start_token_id=model_cfg.decoder_start_token_id,
    )

    seq2seq_out = seq2seq_model(
        input_features=input_features,
        decoder_input_ids=decoder_input_ids,
        use_cache=False,
        return_dict=True,
    )

    logits = seq2seq_out.logits
    vocab_size = logits.size(-1)

    asr_loss = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        labels.reshape(-1),
        ignore_index=-100,
    )

    # Reuse the encoder output from the ASR forward pass whenever available.
    # This avoids running Whisper's encoder a second time for every batch.
    encoder_hidden = getattr(seq2seq_out, "encoder_last_hidden_state", None)
    if encoder_hidden is None:
        whisper_encoder = get_whisper_encoder(whisper)
        encoder_hidden = whisper_encoder(input_features).last_hidden_state
    whisper_encoder = get_whisper_encoder(whisper)
    # Accent and LCMA train the auxiliary heads only. On the previous run
    # their gradients kept moving Whisper after transcription had peaked,
    # so teacher-forced loss fell while validation WER rose every epoch.
    aux_hidden = encoder_hidden.detach()
    content_vec = content_head(aux_hidden)
    accent_vec = accent_head(aux_hidden)
    accent_logits = accent_classifier(accent_vec)

    reencoded_content = None
    if use_accent_swap:
        neutral_accent = torch.zeros_like(accent_vec)
        swapped = accent_swap(content_vec, neutral_accent)
        reencoded_content = reencoder(whisper_encoder, content_head, swapped)

    return criterion(
        asr_loss=asr_loss,
        accent_logits=accent_logits,
        accent_labels=accent_labels,
        original_content=content_vec,
        reencoded_content=reencoded_content,
        use_lcma=use_lcma,
    )

# =========================================================
# Metrics
# =========================================================
def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def sentence_error_rate(refs, hyps) -> float:
    if len(refs) == 0:
        return 0.0
    wrong = sum(1 for r, h in zip(refs, hyps) if normalize_text(r) != normalize_text(h))
    return wrong / len(refs)

_g2p_singleton = None

def _get_g2p():
    global _g2p_singleton
    if _g2p_singleton is None:
        from g2p_en import G2p
        _g2p_singleton = G2p()
    return _g2p_singleton

def text_to_phones(text: str) -> str:
    g2p = _get_g2p()
    phones = [p for p in g2p(normalize_text(text)) if str(p).strip() and p != " "]
    return " ".join(map(str, phones))

def phoneme_error_rate(refs, hyps) -> float:
    if len(refs) == 0:
        return 0.0
    ref_phones = [text_to_phones(x) for x in refs]
    hyp_phones = [text_to_phones(x) for x in hyps]
    return wer(ref_phones, hyp_phones)

def optional_round(value):
    return round(value, 4) if value is not None else None


def metric_text(value):
    return f"{value:.4f}" if value is not None else "N/A"


def compute_all_metrics(refs, hyps):
    refs = [normalize_text(x) for x in refs]
    hyps = [normalize_text(x) for x in hyps]

    metrics = {
        "wer": wer(refs, hyps) if refs else 0.0,
        "cer": cer(refs, hyps) if refs else 0.0,
        "ser": sentence_error_rate(refs, hyps),
        "per": None,
        "wil": wil(refs, hyps) if refs else 0.0,
        "bertscore_f1": None,
    }

    try:
        metrics["per"] = phoneme_error_rate(refs, hyps)
    except Exception as exc:
        print(f"PER unavailable: {exc}")

    if refs:
        try:
            _, _, f1 = bertscore_score(hyps, refs, lang="en", verbose=False, device=str(DEVICE))
            metrics["bertscore_f1"] = float(f1.mean().item())
        except Exception as exc:
            print(f"BERTScore skipped ({exc}). WER, CER, SER, PER, and WIL are still reported.")

    return metrics

def _model_configs(model):
    configs = []
    seen = set()
    pending = [model]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        config = getattr(current, "config", None)
        if config is not None and id(config) not in seen:
            configs.append(config)
            seen.add(id(config))
        for attr in ("base_model", "model"):
            child = getattr(current, attr, None)
            if child is not None and child is not current:
                pending.append(child)
    return configs

def generate_transcripts(whisper_model, input_features, num_beams=1):
    # Beam search at the training batch size exhausted memory on the previous
    # GPU. Greedy validation stays one batch; beam search is split into 4s.
    chunk_size = input_features.size(0) if num_beams <= 1 else min(4, input_features.size(0))
    configs = _model_configs(whisper_model)
    previous_cache = [(cfg, cfg.use_cache) for cfg in configs]
    for cfg in configs:
        cfg.use_cache = True
    try:
        pieces = []
        for start in range(0, input_features.size(0), chunk_size):
            # Greedy validation uses the same generate() call as the run that
            # reached 0.1076. Beam search is added only for the test report.
            gen_kwargs = {
                "input_features": input_features[start:start + chunk_size],
                "language": "en",
                "task": "transcribe",
            }
            if num_beams > 1:
                gen_kwargs["num_beams"] = num_beams
            pieces.append(whisper_model.generate(**gen_kwargs))
        if len(pieces) == 1:
            return pieces[0]
        pad_id = whisper_model.generation_config.pad_token_id
        if pad_id is None:
            pad_id = whisper_model.generation_config.eos_token_id
        width = max(piece.size(1) for piece in pieces)
        padded = []
        for piece in pieces:
            if piece.size(1) < width:
                fill = piece.new_full((piece.size(0), width - piece.size(1)), pad_id)
                piece = torch.cat([piece, fill], dim=1)
            padded.append(piece)
        return torch.cat(padded, dim=0)
    finally:
        for cfg, value in previous_cache:
            cfg.use_cache = value

@torch.no_grad()
def evaluate_wer(whisper_model, processor, loader, device, accent_map, max_batches=None, num_beams=1):
    whisper_model.eval()
    refs_by_accent = defaultdict(list)
    hyps_by_accent = defaultdict(list)

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        feats = batch["input_features"].to(device, non_blocking=True)
        transcripts = batch["transcripts"]
        accent_ids = batch["accent_ids"]

        pred_ids = generate_transcripts(whisper_model, feats, num_beams=num_beams)
        predictions = processor.batch_decode(pred_ids, skip_special_tokens=True)
        if batch_idx == 0:
            print("Sample validation transcripts:")
            for ref, hyp in list(zip(transcripts, predictions))[:3]:
                print(f"  REF: {ref}")
                print(f"  HYP: {hyp}")

        for ref, hyp, aid in zip(transcripts, predictions, accent_ids.tolist()):
            accent_name = accent_map[aid]
            refs_by_accent[accent_name].append(ref.lower().strip())
            hyps_by_accent[accent_name].append(hyp.lower().strip())

    results = {}
    all_refs = []
    all_hyps = []

    for accent_name in sorted(refs_by_accent.keys()):
        refs = refs_by_accent[accent_name]
        hyps = hyps_by_accent[accent_name]
        results[accent_name] = {
            "wer": round(float(wer(refs, hyps)), 4),
            "cer": round(float(cer(refs, hyps)), 4),
            "num_samples": len(refs),
        }
        all_refs.extend(refs)
        all_hyps.extend(hyps)

    results["overall"] = {
        "wer": round(float(wer(all_refs, all_hyps)), 4),
        "cer": round(float(cer(all_refs, all_hyps)), 4),
        "num_samples": len(all_refs),
    }
    return results

@torch.no_grad()
def evaluate_all_metrics(whisper_model, processor, loader, device, accent_map, num_beams=1):
    whisper_model.eval()
    refs_by_accent = defaultdict(list)
    hyps_by_accent = defaultdict(list)

    for batch_idx, batch in enumerate(loader):
        feats = batch["input_features"].to(device, non_blocking=True)
        transcripts = batch["transcripts"]
        accent_ids = batch["accent_ids"]

        pred_ids = generate_transcripts(whisper_model, feats, num_beams=num_beams)
        predictions = processor.batch_decode(pred_ids, skip_special_tokens=True)

        for ref, hyp, aid in zip(transcripts, predictions, accent_ids.tolist()):
            accent_name = accent_map[aid]
            refs_by_accent[accent_name].append(ref)
            hyps_by_accent[accent_name].append(hyp)

    results = {}
    all_refs = []
    all_hyps = []

    for accent_name in sorted(refs_by_accent.keys()):
        refs = refs_by_accent[accent_name]
        hyps = hyps_by_accent[accent_name]
        metrics = compute_all_metrics(refs, hyps)
        results[accent_name] = {
            "wer": round(metrics["wer"], 4),
            "cer": round(metrics["cer"], 4),
            "ser": round(metrics["ser"], 4),
            "per": optional_round(metrics["per"]),
            "wil": round(metrics["wil"], 4),
            "bertscore_f1": optional_round(metrics["bertscore_f1"]),
            "num_samples": len(refs),
        }
        all_refs.extend(refs)
        all_hyps.extend(hyps)

    overall = compute_all_metrics(all_refs, all_hyps)
    results["overall"] = {
        "wer": round(overall["wer"], 4),
        "cer": round(overall["cer"], 4),
        "ser": round(overall["ser"], 4),
        "per": optional_round(overall["per"]),
        "wil": round(overall["wil"], 4),
        "bertscore_f1": optional_round(overall["bertscore_f1"]),
        "num_samples": len(all_refs),
    }

    return results

def print_full_eval_results(title, results):
    print("=" * 100)
    print(title)
    print("=" * 100)
    for name, metrics in results.items():
        print(
            f"{name:10s}  "
            f"WER={metrics['wer']:.4f}  CER={metrics['cer']:.4f}  "
            f"SER={metrics['ser']:.4f}  PER={metric_text(metrics['per'])}  "
            f"WIL={metrics['wil']:.4f}  BERT={metric_text(metrics['bertscore_f1'])}  "
            f"(n={metrics['num_samples']})"
        )

# =========================================================
# Checkpointing
# =========================================================
def save_checkpoint(components, optimizer, epoch, history, path, extra=None, scheduler=None):
    ckpt = {
        "epoch": epoch,
        "whisper_lora_state": components["whisper"].state_dict(),
        "content_head_state": components["content_head"].state_dict(),
        "accent_head_state": components["accent_head"].state_dict(),
        "accent_classifier_state": components["accent_classifier"].state_dict(),
        "reencoder_state": components["reencoder"].state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "history": history,
        "num_accent_classes": NUM_ACCENT_CLASSES,
        "accent_map": ACCENT_MAP,
        "run_name": RUN_NAME,
    }
    if extra:
        ckpt.update(extra)
    torch.save(ckpt, path)
    print(f"Saved checkpoint -> {path}")

def load_checkpoint(path, device):
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    components = build_model(device, ckpt.get("num_accent_classes", NUM_ACCENT_CLASSES))
    incompatible = components["whisper"].load_state_dict(ckpt["whisper_lora_state"], strict=False)
    missing_keys = [] if incompatible is None else getattr(incompatible, "missing_keys", [])
    missing_lora = [key for key in missing_keys if "lora_" in key]
    if missing_lora:
        raise RuntimeError(
            f"Checkpoint is missing {len(missing_lora)} LoRA tensors, including {missing_lora[:4]}"
        )
    components["content_head"].load_state_dict(ckpt["content_head_state"])
    components["accent_head"].load_state_dict(ckpt["accent_head_state"])
    components["accent_classifier"].load_state_dict(ckpt["accent_classifier_state"])
    components["reencoder"].load_state_dict(ckpt["reencoder_state"])

    optimizer = build_optimizer(components, lr=LR)
    optimizer.load_state_dict(ckpt["optimizer_state"])

    epoch = ckpt.get("epoch", 0)
    history = ckpt.get("history", {})
    return components, optimizer, epoch, history, ckpt.get("scheduler_state")

# =========================================================
# Training
# =========================================================
def format_duration(seconds):
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def train_epoch(
    components,
    optimizer,
    scaler,
    scheduler,
    loader,
    device,
    epoch,
    use_accent_swap=True,
    use_lcma=True,
    log_every=25,
):
    for module in components.values():
        if isinstance(module, nn.Module):
            module.train()

    totals = defaultdict(float)
    n_batches = 0

    trainable_params = [
        p for group in components.values()
        if isinstance(group, nn.Module)
        for p in group.parameters()
        if p.requires_grad
    ]

    for batch_idx, batch in enumerate(loader):
        input_features = batch["input_features"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        accent_ids = batch["accent_ids"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=torch.cuda.is_available()):
            loss_dict = forward_pass(
                components=components,
                input_features=input_features,
                labels=labels,
                accent_labels=accent_ids,
                use_accent_swap=use_accent_swap,
                use_lcma=use_lcma,
            )

        scaler.scale(loss_dict["total_loss"]).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        for k, v in loss_dict.items():
            totals[k] += float(v.item())
        n_batches += 1

        if (batch_idx + 1) % SAVE_EVERY_N_BATCHES == 0:
            safety_path = os.path.join(
                CKPT_DIR, f"{RUN_NAME}_epoch{epoch}_batch{batch_idx+1}_safety.pt"
            )
            save_checkpoint(
                components,
                optimizer,
                epoch,
                {},
                safety_path,
                scheduler=scheduler,
                extra={
                    "experiment": "full",
                    "batch_idx": batch_idx + 1,
                    "checkpoint_type": "mid_epoch_safety",
                },
            )

        if (batch_idx + 1) % log_every == 0 or (batch_idx + 1) == len(loader):
            print(
                f"Epoch {epoch} | Batch {batch_idx + 1}/{len(loader)} | "
                f"total={totals['total_loss']/n_batches:.4f} | "
                f"asr={totals['asr_loss']/n_batches:.4f} | "
                f"accent={totals['accent_loss']/n_batches:.4f} | "
                f"lcma={totals['lcma_loss']/n_batches:.4f}"
            )

        del loss_dict

    return {k: v / max(n_batches, 1) for k, v in totals.items()}

@torch.no_grad()
def validate_epoch(components, loader, device, use_accent_swap=True, use_lcma=True):
    for module in components.values():
        if isinstance(module, nn.Module):
            module.eval()

    totals = defaultdict(float)
    n_batches = 0

    for batch in loader:
        input_features = batch["input_features"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        accent_ids = batch["accent_ids"].to(device, non_blocking=True)

        with autocast(enabled=torch.cuda.is_available()):
            loss_dict = forward_pass(
                components=components,
                input_features=input_features,
                labels=labels,
                accent_labels=accent_ids,
                use_accent_swap=use_accent_swap,
                use_lcma=use_lcma,
            )

        for k, v in loss_dict.items():
            totals[k] += float(v.item())
        n_batches += 1
        del loss_dict

    return {k: v / max(n_batches, 1) for k, v in totals.items()}

def run_training(
    experiment_name,
    train_loader,
    val_loader,
    use_accent_swap=True,
    use_lcma=True,
    num_epochs=NUM_EPOCHS,
    lr=LR,
    patience=PATIENCE,
    resume_path=None,
    device=DEVICE,
):
    training_start = time.perf_counter()
    print("\n" + "=" * 80)
    print(f"EXPERIMENT: {experiment_name.upper()}")
    print(
        f"use_accent_swap={use_accent_swap} | use_lcma={use_lcma} | "
        f"epochs={num_epochs} | schedule_epochs={SCHEDULE_EPOCHS} | "
        f"lr={lr:.2e} | batch={BATCH_SIZE} | patience={patience}"
    )
    print("Whisper is updated by the ASR loss only. Accent and LCMA train the auxiliary heads.")
    print(f"Validation decoding beams={VAL_NUM_BEAMS} | test decoding beams={TEST_NUM_BEAMS}")
    print("=" * 80)

    scaler = GradScaler(enabled=True, init_scale=1024.0)

    scheduler_state = None
    if resume_path and not os.path.isfile(resume_path):
        raise FileNotFoundError(f"Required resume checkpoint not found: {resume_path}")
    if resume_path and os.path.exists(resume_path):
        components, optimizer, start_epoch, history, scheduler_state = load_checkpoint(resume_path, device)
        print(f"Resumed from: {resume_path}")
        best_val_wer = min(history["val_wer"]) if history.get("val_wer") else math.inf
        if start_epoch < 1 or not history.get("val_wer"):
            raise ValueError("Resume checkpoint must include a positive epoch and validation history.")
        if scheduler_state is None:
            raise ValueError("Resume checkpoint must include scheduler state.")
    else:
        components = build_model(device)
        optimizer = build_optimizer(components, lr=lr)
        start_epoch = 0
        best_val_wer = math.inf
        history = {
            "train_total": [],
            "train_asr": [],
            "train_accent": [],
            "train_lcma": [],
            "val_total": [],
            "val_asr": [],
            "val_accent": [],
            "val_lcma": [],
            "val_wer": [],
            "val_cer": [],
            "epoch_seconds": [],
        }

    history.setdefault("epoch_seconds", [])

    end_epoch = num_epochs
    # Decay over SCHEDULE_EPOCHS, matching the 3-epoch run whose WER stayed stable.
    # A 5-epoch horizon left the learning rate near 1e-5 at epoch 2, and WER rose.
    schedule_steps = len(train_loader) * SCHEDULE_EPOCHS
    warmup_steps = min(100, max(10, schedule_steps // 20))

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, schedule_steps - warmup_steps))
        progress = min(progress, 1.0)
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    # LambdaLR initialization changes optimizer LR; preserve the resumed values.
    resumed_lrs = [group["lr"] for group in optimizer.param_groups]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    if scheduler_state is not None:
        scheduler.load_state_dict(scheduler_state)
        for group, restored_lr in zip(optimizer.param_groups, resumed_lrs):
            group["lr"] = restored_lr
        print(f"Restored learning rates: {resumed_lrs} | scheduler step: {scheduler.last_epoch}")

    patience_counter = 0
    best_ckpt_path = os.path.join(CKPT_DIR, f"{RUN_NAME}_{experiment_name}_best.pt")
    if resume_path:
        # Preserve the loaded state until a lower validation WER is observed.
        save_checkpoint(
            components, optimizer, start_epoch, history, best_ckpt_path,
            scheduler=scheduler,
            extra={"experiment": experiment_name, "best_monitor": "val_wer",
                   "resumed_from": str(resume_path)},
        )

    for epoch in range(start_epoch + 1, end_epoch + 1):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        epoch_start = time.perf_counter()
        print(f"\n--- Epoch {epoch}/{end_epoch} ---")

        train_losses = train_epoch(
            components=components,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            loader=train_loader,
            device=device,
            epoch=epoch,
            use_accent_swap=use_accent_swap,
            use_lcma=use_lcma,
            log_every=LOG_EVERY,
        )

        val_losses = validate_epoch(
            components=components,
            loader=val_loader,
            device=device,
            use_accent_swap=use_accent_swap,
            use_lcma=use_lcma,
        )

        val_metrics = evaluate_wer(
            components["whisper"],
            processor,
            val_loader,
            device,
            ACCENT_MAP,
            max_batches=MAX_VAL_WER_BATCHES,
            num_beams=VAL_NUM_BEAMS,
        )

        val_wer_overall = val_metrics["overall"]["wer"]
        val_cer_overall = val_metrics["overall"]["cer"]

        history["train_total"].append(train_losses["total_loss"])
        history["train_asr"].append(train_losses["asr_loss"])
        history["train_accent"].append(train_losses["accent_loss"])
        history["train_lcma"].append(train_losses["lcma_loss"])
        history["val_total"].append(val_losses["total_loss"])
        history["val_asr"].append(val_losses["asr_loss"])
        history["val_accent"].append(val_losses["accent_loss"])
        history["val_lcma"].append(val_losses["lcma_loss"])
        history["val_wer"].append(val_wer_overall)
        history["val_cer"].append(val_cer_overall)
        epoch_seconds = time.perf_counter() - epoch_start
        history["epoch_seconds"].append(epoch_seconds)
        completed = len(history["epoch_seconds"])
        remaining = max(0, end_epoch - epoch)
        eta_seconds = remaining * (sum(history["epoch_seconds"]) / completed)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Train total={train_losses['total_loss']:.4f} | "
            f"asr={train_losses['asr_loss']:.4f} | "
            f"accent={train_losses['accent_loss']:.4f} | "
            f"lcma={train_losses['lcma_loss']:.4f} | "
            f"lr={current_lr:.2e}"
        )
        print(
            f"Val   total={val_losses['total_loss']:.4f} | "
            f"asr={val_losses['asr_loss']:.4f} | "
            f"accent={val_losses['accent_loss']:.4f} | "
            f"lcma={val_losses['lcma_loss']:.4f} | "
            f"WER={val_wer_overall:.4f} | CER={val_cer_overall:.4f}"
        )
        for accent_name, accent_metrics in val_metrics.items():
            if accent_name == "overall":
                continue
            print(
                f"  {accent_name:12s} WER={accent_metrics['wer']:.4f} "
                f"CER={accent_metrics['cer']:.4f} n={accent_metrics['num_samples']}"
            )
        print(
            f"Epoch time={format_duration(epoch_seconds)} | "
            f"elapsed={format_duration(time.perf_counter() - training_start)} | "
            f"estimated remaining={format_duration(eta_seconds)}"
        )
        if torch.cuda.is_available():
            peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3
            reserved_gib = torch.cuda.max_memory_reserved(device) / 1024**3
            print(f"GPU peak memory={peak_gib:.2f} GiB | reserved peak={reserved_gib:.2f} GiB")

        epoch_ckpt_path = os.path.join(CKPT_DIR, f"{RUN_NAME}_{experiment_name}_epoch{epoch}.pt")
        save_checkpoint(
            components,
            optimizer,
            epoch,
            history,
            epoch_ckpt_path,
            scheduler=scheduler,
            extra={
                "experiment": experiment_name,
                "use_accent_swap": use_accent_swap,
                "use_lcma": use_lcma,
                "best_monitor": "val_wer",
            },
        )

        if val_wer_overall < best_val_wer:
            best_val_wer = val_wer_overall
            patience_counter = 0
            save_checkpoint(
                components,
                optimizer,
                epoch,
                history,
                best_ckpt_path,
                scheduler=scheduler,
                extra={
                    "experiment": experiment_name,
                    "use_accent_swap": use_accent_swap,
                    "use_lcma": use_lcma,
                    "best_monitor": "val_wer",
                },
            )
            print(f"New best validation WER: {best_val_wer:.4f}")
        else:
            patience_counter += 1
            print(f"No WER improvement. Patience: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    if not os.path.exists(best_ckpt_path):
        raise FileNotFoundError(f"No best checkpoint was saved: {best_ckpt_path}")
    del components, optimizer, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Reloading best validation-WER checkpoint: {best_ckpt_path}")
    best_components, _, _, _, _ = load_checkpoint(best_ckpt_path, device)
    print(f"Training finished in {format_duration(time.perf_counter() - training_start)}")
    return best_components, history, best_ckpt_path


def build_feature_cache():
    """Precompute fixed Whisper features once for all three data splits."""
    split_records = {
        "train": train_records,
        "val": val_records,
        "test": test_records,
    }
    for split_name, records in split_records.items():
        cache_path = Path(feature_cache_path(split_name))
        temp_path = cache_path.with_suffix(".building.npy")
        existing_dataset = {"train": train_dataset, "val": val_dataset, "test": test_dataset}[split_name]
        if existing_dataset.feature_cache is not None:
            print(f"Feature cache already valid: {split_name}; skipping")
            continue
        print(f"Building feature cache: {split_name} ({len(records)} samples)")
        if temp_path.exists():
            temp_path.unlink()
        mmap = np.lib.format.open_memmap(
            str(temp_path), mode="w+", dtype=np.float16,
            shape=(len(records), 80, 3000),
        )
        for idx, record in enumerate(records):
            waveform = load_waveform(record, TARGET_SR)
            audio = waveform.squeeze(0).cpu().numpy().astype(np.float32, copy=False)
            features = processor(
                audio,
                sampling_rate=TARGET_SR,
                return_tensors="np",
            ).input_features[0]
            if features.shape != (80, 3000):
                raise ValueError(f"Unexpected Whisper feature shape: {features.shape}")
            mmap[idx] = features.astype(np.float16, copy=False)
            if (idx + 1) % 100 == 0 or idx + 1 == len(records):
                print(f"  {split_name}: {idx + 1}/{len(records)}")
        mmap.flush()
        del mmap
        os.replace(temp_path, cache_path)
        manifest_path = feature_cache_manifest_path(cache_path)
        with open(manifest_path, "w") as handle:
            json.dump(feature_cache_signature(records), handle, indent=2)
        print(f"Saved feature cache -> {cache_path}")

def gpu_smoke_test():
    """Verify real audio, model placement, and one complete CUDA optimizer step."""
    components = build_model(DEVICE)
    for name, module in components.items():
        if isinstance(module, nn.Module):
            assert all(p.is_cuda for p in module.parameters()), name
    batch = collate_fn([train_dataset[i] for i in range(BATCH_SIZE)])
    optimizer = build_optimizer(components, lr=LR)
    scaler = GradScaler(enabled=True, init_scale=1024.0)
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    for attempt in range(12):
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=True):
            losses = forward_pass(
                components,
                batch["input_features"].to(DEVICE),
                batch["labels"].to(DEVICE),
                batch["accent_ids"].to(DEVICE),
            )
        assert losses["total_loss"].is_cuda
        assert torch.isfinite(losses["total_loss"]), losses
        scaler.scale(losses["total_loss"]).backward()
        scaler.unscale_(optimizer)
        gradients = [p.grad for p in parameters if p.grad is not None]
        finite = gradients and all(g.is_cuda and torch.isfinite(g).all() for g in gradients)
        if finite:
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        scaler.step(optimizer)
        scaler.update()
        if finite:
            assert optimizer.state, "Optimizer did not perform an update"
            break
        print("AMP gradient overflow; retrying with loss scale", scaler.get_scale(), flush=True)
        del losses
    else:
        raise RuntimeError("GPU smoke test did not produce finite gradients after AMP loss-scale adjustment")
    torch.cuda.synchronize()
    print("Verified training batch size:", BATCH_SIZE)
    print("GPU SMOKE TEST PASSED:", torch.cuda.get_device_name(DEVICE))
    print("Losses:", {k: float(v.detach()) for k, v in losses.items()})
    print("Peak GPU memory (GiB):", round(torch.cuda.max_memory_allocated() / 1024**3, 2))


def timed_gpu_smoke_test(minutes=10):
    """Run real training batches for a fixed time without saving checkpoints."""
    components = build_model(DEVICE)
    optimizer = build_optimizer(components, lr=LR)
    scaler = GradScaler(enabled=True, init_scale=1024.0)
    trainable_params = [
        p for module in components.values()
        if isinstance(module, nn.Module)
        for p in module.parameters()
        if p.requires_grad
    ]
    deadline = time.perf_counter() + (minutes * 60)
    started = time.perf_counter()
    batches = 0
    data_iter = iter(train_loader)

    print(f"Timed GPU smoke test started: up to {minutes} minute(s)")
    while time.perf_counter() < deadline:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        input_features = batch["input_features"].to(DEVICE, non_blocking=True)
        labels = batch["labels"].to(DEVICE, non_blocking=True)
        accent_ids = batch["accent_ids"].to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=True):
            loss_dict = forward_pass(
                components,
                input_features,
                labels,
                accent_ids,
                use_accent_swap=True,
                use_lcma=True,
            )
        scaler.scale(loss_dict["total_loss"]).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        batches += 1

        if batches == 1 or batches % LOG_EVERY == 0:
            elapsed = time.perf_counter() - started
            print(
                f"Timed smoke batch {batches} | "
                f"loss={loss_dict['total_loss'].item():.4f} | "
                f"elapsed={format_duration(elapsed)} | "
                f"batches/min={batches / max(elapsed / 60, 1e-9):.2f}"
            )

        del loss_dict

    elapsed = time.perf_counter() - started
    torch.cuda.synchronize()
    print("TIMED GPU SMOKE TEST PASSED")
    print("Batches:", batches)
    print("Elapsed:", format_duration(elapsed))
    print("Batches/min:", round(batches / max(elapsed / 60, 1e-9), 2))
    print("Peak GPU memory (GiB):", round(torch.cuda.max_memory_allocated() / 1024**3, 2))


def pipeline_smoke_test():
    """Exercise worker loading, auxiliary gradients, updates and decoding."""
    assert all(ds.feature_cache is not None for ds in (train_dataset, val_dataset, test_dataset)), "Build the feature cache first"
    components = build_model(DEVICE)
    optimizer = build_optimizer(components)
    scaler = GradScaler(init_scale=1024.0)
    updates = 0
    for index, batch in enumerate(train_loader):
        optimizer.zero_grad(set_to_none=True)
        with autocast():
            losses = forward_pass(
                components, batch["input_features"].to(DEVICE),
                batch["labels"].to(DEVICE), batch["accent_ids"].to(DEVICE),
            )
        if index == 0:
            whisper_params = [p for p in components["whisper"].parameters() if p.requires_grad]
            auxiliary_grads = torch.autograd.grad(losses["lcma_loss"], whisper_params, retain_graph=True, allow_unused=True)
            assert all(g is None or torch.count_nonzero(g) == 0 for g in auxiliary_grads), "LCMA updates Whisper"
            projector_grads = torch.autograd.grad(losses["lcma_loss"], list(components["reencoder"].projector.parameters()), retain_graph=True)
            assert all(torch.isfinite(g).all() for g in projector_grads)
            assert any(torch.count_nonzero(g) > 0 for g in projector_grads), "Projector has no gradient"
            print("PASS: LCMA reaches the projector and does not update Whisper")
        assert torch.isfinite(losses["total_loss"])
        scaler.scale(losses["total_loss"]).backward()
        scaler.unscale_(optimizer)
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        assert all(torch.isfinite(p.grad).all() for p in parameters if p.grad is not None)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        scaler.step(optimizer)
        scaler.update()
        updates += 1
        print(f"PASS: worker training batch {updates}; loss={losses['total_loss'].item():.4f}")
        if updates == 3:
            break
    assert updates == 3 and optimizer.state
    for module in components.values():
        if isinstance(module, nn.Module):
            module.eval()
    batch = next(iter(val_loader))
    with torch.no_grad():
        features = batch["input_features"][:2].to(DEVICE)
        for beams in (1, TEST_NUM_BEAMS):
            predictions = generate_transcripts(components["whisper"], features, num_beams=beams)
            decoded = processor.batch_decode(predictions, skip_special_tokens=True)
            assert len(decoded) == 2
            print(f"PASS: validation decoding, beams={beams}: {decoded}")
    metrics = compute_all_metrics(batch["transcripts"][:2], decoded)
    print_full_eval_results("Smoke-test metrics (two samples only)", {"smoke": metrics | {"num_samples": 2}})
    with open(LOG_DIR / "v2_pipeline_smoke_result.json", "w") as handle:
        json.dump({"training_updates": updates, "workers": NUM_WORKERS,
                   "batch_size": BATCH_SIZE, "metrics": metrics}, handle, indent=2)
    print("PIPELINE SMOKE TEST PASSED")


def main():
    import sys
    if "--check-data" in sys.argv:
        print("DATA CHECK PASSED: all manifest audio paths resolved and speaker splits verified")
        return
    if "--pipeline-smoke-test" in sys.argv:
        try:
            pipeline_smoke_test()
        finally:
            # A bounded test stops before draining the prefetched queues.
            # Explicitly terminate its own workers to avoid a Windows exit hang.
            for child in mp.active_children():
                child.terminate()
                child.join(timeout=5)
        return
    if "--build-feature-cache" in sys.argv:
        build_feature_cache()
        return
    if "--gpu-smoke-test" in sys.argv:
        gpu_smoke_test()
        return
    timed_arg = next((arg for arg in sys.argv if arg.startswith("--timed-smoke-test")), None)
    if timed_arg is not None:
        minutes = 10.0
        if "=" in timed_arg:
            minutes = float(timed_arg.split("=", 1)[1])
        timed_gpu_smoke_test(minutes)
        return

    eval_arg = next((arg for arg in sys.argv if arg.startswith("--evaluate-checkpoint")), None)
    if eval_arg is not None:
        if "=" not in eval_arg:
            raise SystemExit("Use --evaluate-checkpoint=PATH")
        checkpoint_path = Path(eval_arg.split("=", 1)[1]).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        print(f"Evaluation-only mode; checkpoint: {checkpoint_path}")
        components, _, checkpoint_epoch, _, _ = load_checkpoint(checkpoint_path, DEVICE)
        print(f"Loaded checkpoint epoch: {checkpoint_epoch}")
        results_full = evaluate_all_metrics(
            components["whisper"],
            processor,
            test_loader,
            DEVICE,
            ACCENT_MAP,
            num_beams=TEST_NUM_BEAMS,
        )
        print_full_eval_results("Task 7 Test Results - Evaluation Only", results_full)
        output_stem = CKPT_DIR / f"{RUN_NAME}_test_eval"
        with open(f"{output_stem}_results.json", "w") as handle:
            json.dump({"checkpoint": str(checkpoint_path), "epoch": checkpoint_epoch,
                       "full": results_full}, handle, indent=2)
        print(f"Saved: {output_stem}_results.json")
        return

    components_full, history_full, best_ckpt_path = run_training(
        experiment_name="full",
        train_loader=train_loader,
        val_loader=val_loader,
        use_accent_swap=True,
        use_lcma=True,
        num_epochs=NUM_EPOCHS,
        lr=LR,
        patience=PATIENCE,
        resume_path=None,
        device=DEVICE,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    results_full = evaluate_all_metrics(
        components_full["whisper"],
        processor,
        test_loader,
        DEVICE,
        ACCENT_MAP,
        num_beams=TEST_NUM_BEAMS,
    )

    print_full_eval_results("Task 7 Test Results - Full", results_full)

    results = {"full": results_full, "task4_baseline": TASK4_BASELINE}
    if TASK4_BASELINE is not None:
        results["overall_delta_vs_task4"] = {
            key + "_delta": round(results_full["overall"][key] - TASK4_BASELINE["overall"][key], 4)
            for key in ("wer", "cer", "ser", "per", "wil", "bertscore_f1")
            if results_full["overall"][key] is not None and TASK4_BASELINE["overall"][key] is not None
        }

    results_path = os.path.join(CKPT_DIR, f"{RUN_NAME}_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    history_path = os.path.join(CKPT_DIR, f"{RUN_NAME}_history.json")
    with open(history_path, "w") as f:
        json.dump({"full": history_full}, f, indent=2)

    print("Saved:", results_path)
    print("Saved:", history_path)
    print("Best checkpoint:", best_ckpt_path)

    try:
        epochs = range(1, len(history_full["train_total"]) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(epochs, history_full["train_total"], "o-", label="Train Total")
        axes[0].plot(epochs, history_full["val_total"], "s--", label="Val Total")
        axes[0].set_title("Revised Full - Total Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        axes[1].plot(epochs, history_full["val_wer"], "o-", label="Val WER")
        axes[1].plot(epochs, history_full["val_cer"], "s--", label="Val CER")
        if TASK4_BASELINE is not None:
            axes[1].axhline(TASK4_BASELINE["overall"]["wer"], linestyle="--", alpha=0.7, label="Task4 WER")
        axes[1].set_title("Revised Full - Validation Metrics")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Score")
        axes[1].grid(alpha=0.3)
        axes[1].legend()

        plt.tight_layout()
        plot_path = os.path.join(CKPT_DIR, f"{RUN_NAME}_curves.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Saved:", plot_path)
    except Exception as exc:
        print(f"Plot skipped ({exc})")

    print("=" * 100)
    print("MIRRORSPEECH REVISED SEVEN-CLASS FINAL SUMMARY")
    print("=" * 100)
    if TASK4_BASELINE is not None:
        print(f"Task 4 overall WER     : {TASK4_BASELINE['overall']['wer']:.4f}")
        print(f"Task 4 overall CER     : {TASK4_BASELINE['overall']['cer']:.4f}")
    print(f"Task 7 overall WER     : {results_full['overall']['wer']:.4f}")
    print(f"Task 7 overall CER     : {results_full['overall']['cer']:.4f}")
    print(f"Task 7 overall SER     : {results_full['overall']['ser']:.4f}")
    print(f"Task 7 overall PER     : {metric_text(results_full['overall']['per'])}")
    print(f"Task 7 overall WIL     : {results_full['overall']['wil']:.4f}")
    print(f"Task 7 overall BERT F1 : {metric_text(results_full['overall']['bertscore_f1'])}")
    if TASK4_BASELINE is not None:
        print(f"Delta WER              : {results_full['overall']['wer'] - TASK4_BASELINE['overall']['wer']:+.4f}")
        print(f"Delta CER              : {results_full['overall']['cer'] - TASK4_BASELINE['overall']['cer']:+.4f}")
    print("=" * 100)
    print("Files saved in :", CKPT_DIR)
    print("Best checkpoint:", best_ckpt_path)

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
