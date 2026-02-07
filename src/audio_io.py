from __future__ import annotations

from pathlib import Path
import torch
import torchaudio


def load_audio(path: str | Path) -> tuple[torch.Tensor, int]:
    """
    Returns:
      waveform: Tensor shape [channels, time]
      sr: int
    """
    path = str(path)
    waveform, sr = torchaudio.load(path)
    return waveform, sr


def save_wav(path: str | Path, waveform: torch.Tensor, sr: int) -> None:
    """
    waveform must be [channels, time]
    """
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(path, waveform, sr)


def to_mono(waveform: torch.Tensor) -> torch.Tensor:
    """
    Convert [C, T] -> [1, T] by averaging channels.
    """
    if waveform.ndim != 2:
        raise ValueError(f"Expected waveform [C,T], got shape {tuple(waveform.shape)}")
    if waveform.shape[0] == 1:
        return waveform
    return waveform.mean(dim=0, keepdim=True)


def resample(waveform: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    if orig_sr == target_sr:
        return waveform
    resampler = torchaudio.transforms.Resample(orig_freq=orig_sr, new_freq=target_sr)
    return resampler(waveform)
