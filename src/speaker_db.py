from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import torch

from .config import EMBEDDINGS_DIR, EMBEDDINGS_INDEX_PATH
from .utils import ensure_dir, read_json, write_json
from .config import THRESHOLDS_PATH, DEFAULT_THRESHOLD


@dataclass
class SpeakerRecord:
    speaker_id: str
    embedding_path: Path
    enroll_wavs: list[str]


class SpeakerDB:
    """
    File-based DB:
      - embeddings stored as artifacts/embeddings/<speaker_id>.pt
      - index stored as artifacts/embeddings/index.json
    """

    def __init__(self, index_path: str | Path = EMBEDDINGS_INDEX_PATH):
        self.index_path = Path(index_path)
        ensure_dir(self.index_path.parent)
        if not self.index_path.exists():
            write_json(self.index_path, {"embeddings": {}})

    def load_index(self) -> dict:
        return read_json(self.index_path, {"embeddings": {}})

    def save_index(self, idx: dict) -> None:
        write_json(self.index_path, idx)

    def upsert_speaker(self, speaker_id: str, embedding_path: str | Path, enroll_wavs: list[str]) -> None:
        idx = self.load_index()
        idx.setdefault("embeddings", {})
        idx["embeddings"][speaker_id] = {
            "embedding_path": str(Path(embedding_path)),
            "enroll_wavs": list(enroll_wavs),
        }
        self.save_index(idx)

    def list_speakers(self) -> list[str]:
        idx = self.load_index()
        return sorted(list(idx.get("embeddings", {}).keys()))

    def get_embedding_path(self, speaker_id: str) -> Path:
        idx = self.load_index()
        rec = idx.get("embeddings", {}).get(speaker_id)
        if not rec:
            raise KeyError(f"Speaker not found: {speaker_id}")
        return Path(rec["embedding_path"])

    def get_enroll_wav(self, speaker_id: str, prefer_processed: bool = True) -> Path:
        idx = self.load_index()
        rec = idx.get("embeddings", {}).get(speaker_id)
        if not rec:
            raise KeyError(f"Speaker not found: {speaker_id}")

        # New schema (your current index.json)
        if prefer_processed and rec.get("enroll_wav_processed"):
            return Path(rec["enroll_wav_processed"])
        if rec.get("enroll_wav_raw"):
            return Path(rec["enroll_wav_raw"])

        # Backward compatible schema (older)
        wavs = rec.get("enroll_wavs") or []
        if wavs:
            return Path(wavs[0])

        raise ValueError(f"No enroll wav stored for speaker: {speaker_id}")


    def load_embedding(self, speaker_id: str) -> torch.Tensor:
        emb_path = self.get_embedding_path(speaker_id)
        return torch.load(emb_path, map_location="cpu")

    def load_all_embeddings(self) -> dict[str, torch.Tensor]:
        out = {}
        for sid in self.list_speakers():
            out[sid] = self.load_embedding(sid)
        return out

    def default_embedding_path(self, speaker_id: str) -> Path:
        ensure_dir(EMBEDDINGS_DIR)
        return Path(EMBEDDINGS_DIR) / f"{speaker_id}.pt"
    

    def load_threshold(self, path: str | Path = THRESHOLDS_PATH) -> float:
        obj = read_json(path, {"default_threshold": DEFAULT_THRESHOLD})
        return float(obj.get("default_threshold", DEFAULT_THRESHOLD))

