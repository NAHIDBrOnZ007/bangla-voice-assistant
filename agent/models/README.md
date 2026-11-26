# Piper voice files — put them here

The agent needs these two files in this folder (`agent/models/`):

| File | Size | Source |
|---|---|---|
| `bn_BD-google-medium.onnx` | ~77 MB | Hugging Face, `rhasspy/piper-voices` |
| `bn_BD-google-medium.onnx.json` | ~7 KB | Hugging Face, `rhasspy/piper-voices` |

## Option 1 — run the download script (recommended)

Windows (PowerShell, from the project root):

```powershell
.\scripts\download_piper_voice.ps1
```

Linux / macOS:

```bash
bash scripts/download_piper_voice.sh
```

## Option 2 — download manually

Voice page: https://huggingface.co/rhasspy/piper-voices/tree/main/bn/bn_BD/google/medium

Direct links:

- https://huggingface.co/rhasspy/piper-voices/resolve/main/bn/bn_BD/google/medium/bn_BD-google-medium.onnx
- https://huggingface.co/rhasspy/piper-voices/resolve/main/bn/bn_BD/google/medium/bn_BD-google-medium.onnx.json

Download both files into this folder. Do not rename them.

## Notes

- These files are git-ignored (see `.gitignore`) because the `.onnx` file is ~77 MB.
- The voice is Bangla (Bangladesh), trained on Google Bengali speech data (OpenSLR 37), licence CC BY-SA 4.0.
- No other files are needed here. The faster-whisper STT model downloads itself automatically on first run.
