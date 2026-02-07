From start, the work was to build a clean project that can (1) **identify a speaker** from audio using SpeechBrain ECAPA embeddings and cosine similarity, and (2) later **generate/convert voice** using Coqui TTS—without dependency conflicts. The result is a reproducible folder structure, two isolated Python environments, notebooks for each step, and `src/` modules that hold the real logic (so notebooks stay thin). 

## Project structure (what + why)
The project root (`work/`) is organized into five main areas: `src/` (code), `notebooks/` (experiments + demos), `data/` (raw/processed/outputs), `artifacts/` (embeddings + thresholds), and `models/` (downloaded caches). 

### 2–3 lines on what each file/folder does
**Top level**
- `README.md`: One-page description of the repo and what it contains. 
- `.env.example`: Example environment variables to control where `data/`, `artifacts/`, and `models/` live. 
- `requirements_spkid.txt`: Dependencies for Speaker-ID (SpeechBrain, torch/torchaudio, audio utils). 
- `requirements_tts.txt`: Dependencies for Coqui TTS (pinned versions). 

**artifacts/**
- `artifacts/thresholds.json`: Stores your calibrated `default_threshold` used to decide match vs unknown (you saved ~0.4814). 
- `artifacts/embeddings/index.json`: File-based “DB index” mapping `speaker_id → embedding_path + enroll wav paths`. 
- `artifacts/embeddings/speaker_001.pt`: Saved embedding tensor for enrolled speaker. 
- `artifacts/logs/`: Place to store logs later (debugging, run history). 

**data/**
- `data/raw/`: Inputs you provide (enroll audio, query audio, threshold calibration audio).
- `data/processed/`: All audio converted to consistent 16k mono WAV for model inference (enroll/query/threshold). 
- `data/outputs/recognized/`: JSON outputs like `last_result.json` for the Speaker-ID MVP. 
- `data/outputs/tts/` and `data/outputs/vc/`: Reserved outputs for later TTS and voice conversion. 

**models/**
- `models/speechbrain_spkrec_ecapa_voxceleb/`: Cached SpeechBrain ECAPA model files after first download.
- `models/coqui_tts/`: Reserved/cache folder for Coqui models. 

**notebooks/**
- `00_setup_check.ipynb`: Validates environment (imports, device, paths). 
- `01_enroll_speakers.ipynb`: Preprocess enroll audio → compute embedding → save `.pt` and update `index.json`.
- `02_recognize_speaker.ipynb`: Preprocess query audio → compute embedding → compare with enrolled embeddings → output speaker + score. 
- `05_threshold_calibration.ipynb`: Computes SAME vs DIFFERENT scores from `data/raw/threshold/*` and writes `artifacts/thresholds.json`. 
- `03_now_say_this_tts.ipynb`, `04_now_say_this_vc.ipynb`: Later stage notebooks for Coqui TTS + voice conversion. 
- `99_end_to_end_demo.ipynb`: End-to-end run (enroll → recognize → save result).

**src/** (core Python package)
- `src/__init__.py`: Marks `src` as a Python package. 
- `src/config.py`: Central paths/constants (DATA_DIR, ARTIFACTS_DIR, model name, default threshold, TARGET_SR=16000). 
- `src/audio_io.py`: Loads/saves audio with torchaudio + utilities `to_mono()` and `resample()`. 
- `src/preprocessing.py`: Converts audio to the model’s expected format (16k mono WAV), including pydub fallback for OGG/MP3. 
- `src/speaker_db.py`: Reads/writes your file-based embedding index and loads embeddings from disk. 
- `src/speaker_id.py`: Embedding extraction with SpeechBrain ECAPA + cosine scoring + identification logic. 
- `src/utils.py`: Small helpers (create dirs, read/write JSON, etc.). 
- `src/tts_engine.py`, `src/vc_engine.py`: Placeholders for later Coqui TTS / voice conversion wrappers. 

## Why two requirements files
You made **two separate requirements files** because SpeechBrain/torch and Coqui TTS have conflicting dependency constraints (notably the pinned `numpy==1.22.0` for `TTS==0.20.6`, while your Speaker-ID stack can use newer numpy). Keeping them separate prevents “pip dependency hell” and keeps Speaker-ID stable. 

## Commands: create envs + install deps
Below are Windows PowerShell commands (works with CMD too with minor edits).

### Create Speaker-ID env and install
```powershell
cd work

python -m venv .venv_spkid
.\.venv_spkid\Scripts\activate

python -m pip install -U pip
pip install -r requirements_spkid.txt
```
(Your Speaker-ID env includes torch/torchaudio + speechbrain + audio libs.) 

### Create TTS env and install
```powershell
cd work

python -m venv .venv_tts
.\.venv_tts\Scripts\activate

python -m pip install -U pip
pip install -r requirements_tts.txt
```
(Your TTS env pins `numpy==1.22.0` and installs `TTS==0.20.6`.) 

## Commands: register both envs as Jupyter kernels
Install `ipykernel` inside each env and register a named kernel.

### Register `.venv_spkid`
```powershell
cd work
.\.venv_spkid\Scripts\activate

pip install ipykernel
python -m ipykernel install --user --name voiceid-spkid --display-name "voice-id (spkid)"
```

### Register `.venv_tts`
```powershell
cd work
.\.venv_tts\Scripts\activate

pip install ipykernel
python -m ipykernel install --user --name voiceid-tts --display-name "voice-id (tts)"
```

After this, in VS Code/Jupyter you can pick kernel:
- “voice-id (spkid)” for Speaker-ID notebooks
- “voice-id (tts)” for TTS/VC notebooks 
## Speaker-ID MVP: what was implemented (by file)
Speaker-ID MVP = “enroll a speaker once, then recognize queries and decide match/unknown using a calibrated threshold”.

### `src/config.py`
- Defines all base paths (`DATA_DIR`, `ARTIFACTS_DIR`, `MODEL_CACHE_DIR`, and derived raw/processed dirs). 
- Defines constants like `TARGET_SR=16000`, model source `"speechbrain/spkrec-ecapa-voxceleb"`, and `DEFAULT_THRESHOLD`. 

### `src/audio_io.py`
- Provides `load_audio()` and `save_wav()` using torchaudio. 
- Provides `to_mono()` and `resample()` so every pipeline step can standardize audio. 

### `src/preprocessing.py` (important change)
- Added a robust loader: tries torchaudio for WAV; if it fails (like OGG), decodes via pydub+ffmpeg, then exports to WAV and loads. 
- Produces consistent 16k mono WAV output into `data/processed/...` for enroll/queries/threshold calibration.

### `src/speaker_db.py`
- Manages the “database” stored in `artifacts/embeddings/index.json`. 
- Stores per-speaker metadata: embedding path + enroll wav paths (`enroll_wav_raw`, `enroll_wav_processed`).
- (Recommended fix done during MVP): ensure DB reading supports the schema you actually store, so other code can reliably fetch enroll paths later. 

### `src/speaker_id.py`
- Loads SpeechBrain ECAPA model and computes embeddings using `encode_batch` (the method you verified works).
- Normalizes embeddings and computes cosine similarity to compare query vs enrolled speaker embeddings (higher = more similar). 
- Provides “recognize” logic used by notebooks: find best speaker_id and compare with `artifacts/thresholds.json` value.

### `notebooks/01_enroll_speakers.ipynb`
- Takes `data/raw/enroll/speaker_001/enroll.ogg`, preprocesses to 16k mono WAV, extracts embedding, saves `speaker_001.pt`, updates `index.json`. 

### `notebooks/02_recognize_speaker.ipynb`
- Takes a query (example: `data/raw/queries/query_001.ogg`), preprocesses to WAV, extracts embedding, compares against DB embeddings, prints best match + score.
### `notebooks/05_threshold_calibration.ipynb` (what you did)
- You created these folders and populated them: `data/raw/threshold/same/` and `data/raw/threshold/different/`.
- The notebook scored both groups against the enrolled speaker embedding, computed:
  - `worst_same = min(same_scores)`
  - `best_diff = max(diff_scores)`
  - `proposed = (worst_same + best_diff)/2`
- Then saved it to `artifacts/thresholds.json` (your saved value is `0.48141489923000336`). 
