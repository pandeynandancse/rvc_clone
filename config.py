"""
Voice Cloning Studio Configuration
Settings and constants for the application
"""

import os
from pathlib import Path

# Application settings
APP_NAME = "Voice Cloning Studio"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = "AI-powered voice cloning from video uploads"

# Directories
PROJECT_ROOT = Path(__file__).parent
TEMP_DIR = PROJECT_ROOT / "temp"
MODEL_CACHE_DIR = PROJECT_ROOT / "models"
UPLOADS_DIR = PROJECT_ROOT / "uploads"

# Audio settings
DEFAULT_SAMPLE_RATE = 22050
SUPPORTED_AUDIO_FORMATS = ["wav", "mp3", "flac", "m4a"]
SUPPORTED_VIDEO_FORMATS = ["mp4", "avi", "mov", "mkv", "wmv"]

# Audio processing
MIN_AUDIO_DURATION = 5.0  # seconds
RECOMMENDED_AUDIO_DURATION = 10.0  # seconds
MAX_AUDIO_DURATION = 300.0  # seconds (5 minutes)
AUDIO_QUALITY_THRESHOLD = 0.1  # minimum amplitude level

# TTS Models
DEFAULT_TTS_MODEL = "tts_models/multilingual/multi-dataset/your_tts"
AVAILABLE_MODELS = [
    "tts_models/multilingual/multi-dataset/your_tts",
    "tts_models/en/ljspeech/tacotron2-DDC",
    "tts_models/en/ljspeech/glow-tts",
    "tts_models/en/vctk/vits"
]

# Voice cloning parameters
VOICE_CLONE_LANGUAGES = ["en", "es", "fr", "de", "it", "pt", "ru", "zh"]
EMOTIONS = ["neutral", "happy", "sad", "angry", "surprised", "excited"]
SPEED_RANGE = (0.5, 2.0)
PITCH_RANGE = (-20, 20)

# UI Configuration
STREAMLIT_CONFIG = {
    "page_title": APP_NAME,
    "page_icon": "🎤",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}

# File size limits
MAX_VIDEO_SIZE_MB = 100
MAX_AUDIO_SIZE_MB = 50

# Performance settings
USE_GPU = True  # Auto-detect if CUDA is available
BATCH_SIZE = 1
NUM_WORKERS = 2

# Quality assessment thresholds
QUALITY_THRESHOLDS = {
    "excellent": 90,
    "good": 75,
    "acceptable": 50,
    "poor": 25
}

# Visualization settings
WAVEFORM_COLOR = "#1f77b4"
SPECTROGRAM_COLORMAP = "viridis"
PLOT_HEIGHT = 300

# Error messages
ERROR_MESSAGES = {
    "no_file": "Please upload a file first.",
    "invalid_format": "Unsupported file format.",
    "file_too_large": f"File size exceeds {MAX_VIDEO_SIZE_MB}MB limit.",
    "extraction_failed": "Failed to extract audio from video.",
    "model_load_failed": "Failed to load the TTS model.",
    "processing_failed": "Audio processing failed.",
    "cloning_failed": "Voice cloning failed."
}

# Success messages
SUCCESS_MESSAGES = {
    "audio_extracted": "Audio extracted successfully!",
    "audio_processed": "Audio processed successfully!",
    "model_loaded": "Voice cloning model loaded successfully!",
    "voice_cloned": "Voice cloned successfully!"
}

def ensure_directories():
    """Create necessary directories if they don't exist"""
    directories = [TEMP_DIR, MODEL_CACHE_DIR, UPLOADS_DIR]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

def get_model_path(model_name):
    """Get the full path for a model"""
    return MODEL_CACHE_DIR / model_name.replace("/", "_")

def get_temp_file_path(filename):
    """Get a temporary file path"""
    return TEMP_DIR / filename

def validate_file_size(file_size_bytes, file_type="video"):
    """Validate file size against limits"""
    max_size_mb = MAX_VIDEO_SIZE_MB if file_type == "video" else MAX_AUDIO_SIZE_MB
    max_size_bytes = max_size_mb * 1024 * 1024
    return file_size_bytes <= max_size_bytes

def get_supported_formats(file_type="video"):
    """Get supported file formats"""
    if file_type == "video":
        return SUPPORTED_VIDEO_FORMATS
    else:
        return SUPPORTED_AUDIO_FORMATS

