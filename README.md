# LoRA-Based Whisper Adaptation for Non-Native English Speech Recognition

Code and reproducibility files for the AAIML paper **"LoRA-Based Whisper Adaptation for Non-Native English Speech Recognition."** The proposed system adapts `openai/whisper-small` with LoRA and an auxiliary content-accent/LCMA objective.

## Repository contents

```text
data/       Fixed speaker-disjoint manifests and leakage audits
notebooks/  Data preparation, validation, training, and evaluation code
results/    Paper-reported metrics, training history, curves, and baseline log
```

The main files are:

- `notebooks/train_and_evaluate_lora_auxiliary.ipynb`: Colab training and evaluation workflow.
- `notebooks/train_lora_lcma_auxiliary.py`: standalone training and evaluation script.
- `notebooks/whisper_baseline_evaluation.py`: zero-shot Whisper-small baseline.

## Installation

Python 3.10 or later and a CUDA-capable GPU are required for training.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install the PyTorch and torchaudio builds appropriate for the local CUDA environment if needed.

## Data

Download the datasets from their official sources:

- L2-ARCTIC: all 24 speaker archives.
- LibriSpeech: the `train-clean-100` subset.

Raw audio is not included. The fixed manifests are provided under:

```text
data/l2arctic_splits/
data/librispeech_splits/
```

The manifests contain the paths used when the data were prepared. The scripts resolve each record against the configured local audio directories.

Set the audio locations when they differ from the default layout:

```bash
export MIRRORSPEECH_L2_AUDIO_DIR=/path/to/extracted/l2arctic
export MIRRORSPEECH_LIBRI_ROOT=/path/to/LibriSpeech
```

The combined fixed partitions contain 15,677 training, 7,761 validation, and 7,924 test utterances. L2-ARCTIC speakers are disjoint across the three partitions.

## Baseline evaluation

Validate the data paths:

```bash
python notebooks/whisper_baseline_evaluation.py --check-data
```

Run the five-beam Whisper-small baseline:

```bash
python notebooks/whisper_baseline_evaluation.py --num-beams 5
```

## Proposed model

For Colab, run the cells in:

```text
notebooks/train_and_evaluate_lora_auxiliary.ipynb
```

For standalone training:

```bash
python notebooks/train_lora_lcma_auxiliary.py --check-data
python notebooks/train_lora_lcma_auxiliary.py --gpu-smoke-test
python notebooks/train_lora_lcma_auxiliary.py --build-feature-cache
python notebooks/train_lora_lcma_auxiliary.py
```

Training starts from `openai/whisper-small`, runs for up to 50 epochs with early stopping, and selects the checkpoint with the lowest validation WER. Training uses shuffled mini-batches, speed perturbation, and SpecAugment. Final test evaluation uses five-beam decoding.

Checkpoints, feature caches, and raw audio are not included in the repository.

## Paper-reported results

| System | Pooled WER | Pooled CER | L2 macro WER |
|---|---:|---:|---:|
| Whisper-small | 0.0940 | 0.0457 | 0.1314 |
| LoRA + auxiliary content-accent/LCMA | **0.0771** | **0.0347** | **0.1037** |

The saved model results are in `results/lora_auxiliary_final_results.json`. Small numerical differences may occur across GPU and software environments.

## License

This repository is released under the Apache License 2.0. The datasets remain subject to their original licenses and terms of use.
