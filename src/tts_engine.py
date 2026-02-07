from __future__ import annotations

from pathlib import Path
from typing import Optional

from TTS.api import TTS

import os
from pathlib import Path


def _set_caches(project_root: Path) -> None:
    # Set only if not already set (allows user override)
    os.environ.setdefault("TTS_HOME", str(project_root / "models" / "coqui_tts"))
    os.environ.setdefault("HF_HOME", str(project_root / "models" / "hf"))
    os.environ.setdefault("HF_HUB_CACHE", str(project_root / "models" / "hf" / "hub"))

class TTSEngine:
    """
    Coqui TTS wrapper (XTTS-style voice cloning).
    """

    def __init__(
        self,
        model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2",
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.device = device
        self.tts = TTS(model_name=model_name).to(device)


    def speak_to_file(
        self,
        text: str,
        speaker_wav: str | Path,
        out_wav: str | Path,
        language: str = "en",
    ) -> Path:
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)

        self.tts.tts_to_file(
            text=text,
            speaker_wav=str(speaker_wav),
            language=language,
            file_path=str(out_wav),
        )
        return out_wav
