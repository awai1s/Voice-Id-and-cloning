from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import torch
import torch.nn.functional as F

from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

from .config import SPEECHBRAIN_ECAPA_SOURCE, DEFAULT_THRESHOLD, TARGET_SR
from .audio_io import load_audio, to_mono, resample
from .preprocessing import preprocess_file
from .speaker_db import SpeakerDB


def _pick_device(device: str) -> str:
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


@lru_cache(maxsize=1)
def get_ecapa(device: str = "cpu") -> EncoderClassifier:
    device = _pick_device(device)
    classifier = EncoderClassifier.from_hparams(
        source=SPEECHBRAIN_ECAPA_SOURCE,
        run_opts={"device": device},
        savedir=None,  # keep HF cache (simplest)
        local_strategy=LocalStrategy.COPY,  # avoid Windows symlink privilege errors
    )
    return classifier


@torch.inference_mode()
def extract_embedding(wav_path: str | Path, device: str = "cpu", target_sr: int = TARGET_SR) -> torch.Tensor:
    """
    Returns a 1D embedding tensor [D].
    """
    wav_path = Path(wav_path)
    signal, sr = load_audio(wav_path)

    signal = to_mono(signal)
    signal = resample(signal, sr, target_sr)

    # Standardize to [batch=1, time]
    signal = signal.squeeze(0)     # [time]
    signal = signal.unsqueeze(0)   # [1, time]

    classifier = get_ecapa(device=device)
    emb = classifier.encode_batch(signal)  # e.g. [1, 1, 192]
    emb = emb.squeeze()
    emb = F.normalize(emb, p=2, dim=-1)
    return emb.cpu()


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.squeeze()
    b = b.squeeze()
    a = F.normalize(a, p=2, dim=-1)
    b = F.normalize(b, p=2, dim=-1)
    return float(torch.dot(a, b).item())


def identify_speaker(
    query_emb: torch.Tensor,
    enrolled: dict[str, torch.Tensor],
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[str, float]:
    best_id = "unknown"
    best_score = -1.0
    for sid, emb in enrolled.items():
        score = cosine_sim(query_emb, emb)
        if score > best_score:
            best_score = score
            best_id = sid
    if best_score < threshold:
        return "unknown", best_score
    return best_id, best_score


def identify_speaker_from_wav(
    query_audio_path: str | Path,
    db: SpeakerDB,
    processed_out_path: str | Path | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    device: str = "cpu",
) -> tuple[str, float]:
    """
    One-call helper for notebooks/UI:
      raw query audio -> preprocess -> embedding -> match vs db
    """
    query_audio_path = Path(query_audio_path)
    if processed_out_path is None:
        # default: keep next to processed queries folder name style
        processed_out_path = query_audio_path.with_suffix(".wav")

    processed_wav = preprocess_file(query_audio_path, processed_out_path)
    query_emb = extract_embedding(processed_wav, device=device)

    enrolled = db.load_all_embeddings()
    return identify_speaker(query_emb, enrolled, threshold=threshold)
