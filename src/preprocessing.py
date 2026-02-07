from __future__ import annotations

from pathlib import Path
import io
import torch
import torchaudio
from pydub import AudioSegment

from .audio_io import load_audio, save_wav, to_mono, resample
from .config import TARGET_SR


def load_audio_any(path: str | Path, target_sr: int = TARGET_SR) -> tuple[torch.Tensor, int]:
    """
    Robust loader for OGG/MP3/WAV:
    - Decodes with pydub/ffmpeg
    - Forces target_sr + mono
    - Returns waveform [1, T], sr=target_sr
    """
    audio = AudioSegment.from_file(str(path)).set_frame_rate(target_sr).set_channels(1)
    buf = io.BytesIO()
    audio.export(buf, format="wav")
    buf.seek(0)
    waveform, sr = torchaudio.load(buf)
    return waveform, sr


def preprocess_waveform(
    waveform: torch.Tensor,
    sr: int,
    target_sr: int = TARGET_SR,
) -> tuple[torch.Tensor, int]:
    """
    Minimal preprocessing for ECAPA:
    - mono
    - resample to 16k
    - peak normalize
    """
    w = to_mono(waveform)
    w = resample(w, sr, target_sr)

    peak = w.abs().max().item() if w.numel() else 0.0
    if peak > 0:
        w = (0.98 / peak) * w
    return w, target_sr


def preprocess_file(
    in_path: str | Path,
    out_path: str | Path,
    target_sr: int = TARGET_SR,
) -> Path:
    """
    Preprocess any supported input to a clean 16k mono WAV on disk.
    Tries torchaudio.load (fast for WAV), falls back to pydub for OGG/MP3.
    """
    in_path = Path(in_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        waveform, sr = load_audio(in_path)
    except Exception:
        waveform, sr = load_audio_any(in_path, target_sr=target_sr)

    waveform, sr = preprocess_waveform(waveform, sr, target_sr=target_sr)
    save_wav(out_path, waveform, sr)
    return out_path
