"""Compatibility entry point. Keep all model and reference selection in api/."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "AemeathVoice_Portable")]
from api.inference_api import app, init_model, main, TTSRequest, tts

if __name__ == "__main__":
    main()
