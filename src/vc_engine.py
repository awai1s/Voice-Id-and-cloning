from __future__ import annotations

from pathlib import Path
from TTS.api import TTS


class VCEngine:
    """
    Coqui voice conversion wrapper.
    """

    def __init__(
        self,
        model_name: str = "voice_conversion_models/multilingual/vctk/freevc24",
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.device = device
        self.tts = TTS(model_name=model_name).to(device)

    def convert_to_file(
        self,
        source_wav: str | Path,
        target_wav: str | Path,
        out_wav: str | Path,
    ) -> Path:
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)

        self.tts.voice_conversion_to_file(
            source_wav=str(source_wav),
            target_wav=str(target_wav),
            file_path=str(out_wav),
        )
        return out_wav
