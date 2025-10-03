"""
RVC Model Utilities
Additional utility functions for RVC model management and optimization
"""

import os
import json
import shutil
import librosa
import numpy as np
import soundfile as sf
from pathlib import Path
import torch
import torchaudio
from typing import List, Tuple, Dict, Optional

class RVCUtils:
    """Utility functions for RVC model operations"""
    
    @staticmethod
    def validate_audio_file(file_path: Path) -> Tuple[bool, str]:
        """Validate audio file for RVC training"""
        try:
            # Load audio
            audio, sr = librosa.load(str(file_path), sr=None)
            
            # Check duration (minimum 5 seconds)
            duration = len(audio) / sr
            if duration < 5.0:
                return False, f"Audio too short: {duration:.1f}s (minimum 5s)"
            
            # Check sample rate
            if sr < 16000:
                return False, f"Sample rate too low: {sr}Hz (minimum 16kHz)"
            
            # Check for silence
            rms = np.sqrt(np.mean(audio**2))
            if rms < 0.001:
                return False, "Audio appears to be silent or very quiet"
            
            # Check for clipping
            clipping_ratio = np.mean(np.abs(audio) > 0.99)
            if clipping_ratio > 0.01:
                return False, f"Audio has clipping: {clipping_ratio*100:.1f}%"
            
            return True, f"Valid audio: {duration:.1f}s, {sr}Hz, RMS: {rms:.3f}"
            
        except Exception as e:
            return False, f"Error loading audio: {str(e)}"
    
    @staticmethod
    def preprocess_audio_for_training(
        input_path: Path, 
        output_path: Path, 
        target_sr: int = 40000,
        normalize: bool = True,
        trim_silence: bool = True
    ) -> bool:
        """Preprocess audio file for optimal RVC training"""
        try:
            # Load audio
            audio, sr = librosa.load(str(input_path), sr=target_sr)
            
            # Trim silence
            if trim_silence:
                audio, _ = librosa.effects.trim(audio, top_db=20)
            
            # Normalize
            if normalize:
                audio = librosa.util.normalize(audio)
            
            # Remove DC offset
            audio = audio - np.mean(audio)
            
            # Apply gentle high-pass filter to remove rumble
            audio = librosa.effects.preemphasis(audio, coef=0.02)
            
            # Save processed audio
            sf.write(str(output_path), audio, target_sr)
            
            return True
            
        except Exception as e:
            print(f"Error preprocessing audio: {e}")
            return False
    
    @staticmethod
    def segment_audio(
        input_path: Path, 
        output_dir: Path, 
        segment_length: float = 30.0,
        overlap: float = 2.0,
        min_segment_length: float = 5.0
    ) -> List[Path]:
        """Segment long audio file into smaller chunks for training"""
        try:
            # Load audio
            audio, sr = librosa.load(str(input_path), sr=None)
            
            # Calculate segment parameters
            segment_samples = int(segment_length * sr)
            overlap_samples = int(overlap * sr)
            step_samples = segment_samples - overlap_samples
            min_samples = int(min_segment_length * sr)
            
            segments = []
            segment_count = 0
            
            # Create output directory
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Extract segments
            for start in range(0, len(audio) - min_samples, step_samples):
                end = min(start + segment_samples, len(audio))
                segment = audio[start:end]
                
                # Skip if segment too short
                if len(segment) < min_samples:
                    continue
                
                # Save segment
                segment_path = output_dir / f"segment_{segment_count:04d}.wav"
                sf.write(str(segment_path), segment, sr)
                segments.append(segment_path)
                segment_count += 1
            
            return segments
            
        except Exception as e:
            print(f"Error segmenting audio: {e}")
            return []
    
    @staticmethod
    def analyze_voice_characteristics(audio_path: Path) -> Dict:
        """Analyze voice characteristics for optimal training settings"""
        try:
            # Load audio
            audio, sr = librosa.load(str(audio_path), sr=None)
            
            # Basic statistics
            duration = len(audio) / sr
            rms = np.sqrt(np.mean(audio**2))
            
            # Pitch analysis
            f0, voiced_flag, _ = librosa.pyin(
                audio, fmin=50, fmax=400, frame_length=2048
            )
            f0_clean = f0[~np.isnan(f0)]
            
            if len(f0_clean) > 0:
                pitch_mean = np.mean(f0_clean)
                pitch_std = np.std(f0_clean)
                pitch_range = np.max(f0_clean) - np.min(f0_clean)
                voicing_ratio = np.mean(voiced_flag)
            else:
                pitch_mean = pitch_std = pitch_range = voicing_ratio = 0
            
            # Spectral characteristics
            spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
            
            # MFCCs for timbre analysis
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            
            # Energy characteristics
            zero_crossing_rate = librosa.feature.zero_crossing_rate(audio)[0]
            
            return {
                "duration": duration,
                "sample_rate": sr,
                "rms_level": float(rms),
                "pitch": {
                    "mean": float(pitch_mean),
                    "std": float(pitch_std),
                    "range": float(pitch_range),
                    "voicing_ratio": float(voicing_ratio)
                },
                "spectral": {
                    "centroid_mean": float(np.mean(spectral_centroids)),
                    "bandwidth_mean": float(np.mean(spectral_bandwidth)),
                    "rolloff_mean": float(np.mean(spectral_rolloff))
                },
                "timbre": {
                    "mfcc_means": [float(x) for x in np.mean(mfccs, axis=1)],
                    "mfcc_stds": [float(x) for x in np.std(mfccs, axis=1)]
                },
                "energy": {
                    "zcr_mean": float(np.mean(zero_crossing_rate))
                }
            }
            
        except Exception as e:
            print(f"Error analyzing voice: {e}")
            return {}
    
    @staticmethod
    def optimize_training_config(voice_analysis: Dict, base_config: Dict) -> Dict:
        """Optimize training configuration based on voice analysis"""
        optimized_config = base_config.copy()
        
        if not voice_analysis:
            return optimized_config
        
        # Adjust based on pitch characteristics
        pitch_info = voice_analysis.get("pitch", {})
        pitch_mean = pitch_info.get("mean", 150)
        
        if pitch_mean < 120:  # Lower voice
            optimized_config["f0_method"] = "harvest"  # More stable for low voices
            optimized_config["hop_length"] = 640  # Longer hop for stability
        elif pitch_mean > 250:  # Higher voice
            optimized_config["f0_method"] = "pm"  # Better for high voices
            optimized_config["hop_length"] = 480  # Shorter hop for detail
        
        # Adjust batch size based on available memory and voice complexity
        spectral_info = voice_analysis.get("spectral", {})
        complexity_score = spectral_info.get("bandwidth_mean", 2000) / 2000.0
        
        if complexity_score > 1.5:  # Complex voice
            optimized_config["batch_size"] = max(4, optimized_config.get("batch_size", 8) // 2)
        
        # Adjust epochs based on data duration
        duration = voice_analysis.get("duration", 600)  # Default 10 minutes
        
        if duration < 600:  # Less than 10 minutes
            optimized_config["epochs"] = max(500, optimized_config.get("epochs", 300))
        elif duration > 1800:  # More than 30 minutes
            optimized_config["epochs"] = min(200, optimized_config.get("epochs", 300))
        
        return optimized_config
    
    @staticmethod
    def cleanup_temp_files(temp_dir: Path, keep_recent_hours: int = 24):
        """Clean up temporary files older than specified hours"""
        try:
            import time
            current_time = time.time()
            cutoff_time = current_time - (keep_recent_hours * 3600)
            
            if not temp_dir.exists():
                return
            
            for file_path in temp_dir.rglob("*"):
                if file_path.is_file():
                    file_mtime = file_path.stat().st_mtime
                    if file_mtime < cutoff_time:
                        file_path.unlink()
            
            # Remove empty directories
            for dir_path in temp_dir.rglob("*"):
                if dir_path.is_dir() and not any(dir_path.iterdir()):
                    dir_path.rmdir()
                    
        except Exception as e:
            print(f"Error cleaning up temp files: {e}")
    
    @staticmethod
    def validate_model_files(model_dir: Path) -> Tuple[bool, List[str]]:
        """Validate that all required model files are present"""
        required_files = [
            "model_info.json",
            f"{model_dir.name}.pth",
            "config.json"
        ]
        
        missing_files = []
        
        for file_name in required_files:
            file_path = model_dir / file_name
            if not file_path.exists():
                missing_files.append(file_name)
        
        is_valid = len(missing_files) == 0
        return is_valid, missing_files
    
    @staticmethod
    def export_model(model_dir: Path, export_path: Path) -> bool:
        """Export trained model as a portable package"""
        try:
            import zipfile
            
            # Validate model first
            is_valid, missing_files = RVCUtils.validate_model_files(model_dir)
            if not is_valid:
                print(f"Model invalid, missing files: {missing_files}")
                return False
            
            # Create zip archive
            with zipfile.ZipFile(export_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for file_path in model_dir.rglob("*"):
                    if file_path.is_file():
                        arcname = file_path.relative_to(model_dir)
                        zipf.write(file_path, arcname)
            
            return True
            
        except Exception as e:
            print(f"Error exporting model: {e}")
            return False
    
    @staticmethod
    def import_model(zip_path: Path, models_dir: Path) -> Tuple[bool, str]:
        """Import model from exported package"""
        try:
            import zipfile
            
            # Extract zip file
            with zipfile.ZipFile(zip_path, 'r') as zipf:
                # Get model name from model_info.json
                try:
                    with zipf.open('model_info.json') as f:
                        model_info = json.load(f)
                        model_name = model_info.get('name', 'imported_model')
                except:
                    model_name = zip_path.stem
                
                # Create model directory
                model_dir = models_dir / model_name
                model_dir.mkdir(parents=True, exist_ok=True)
                
                # Extract all files
                zipf.extractall(model_dir)
            
            # Validate imported model
            is_valid, missing_files = RVCUtils.validate_model_files(model_dir)
            if not is_valid:
                # Clean up invalid import
                shutil.rmtree(model_dir)
                return False, f"Invalid model package, missing: {missing_files}"
            
            return True, model_name
            
        except Exception as e:
            return False, f"Error importing model: {str(e)}"

# Example usage functions for the Streamlit app
def get_training_recommendations(voice_samples: List[Path]) -> Dict:
    """Get training recommendations based on voice samples"""
    if not voice_samples:
        return {}
    
    # Analyze first sample (or combine multiple)
    sample_analysis = RVCUtils.analyze_voice_characteristics(voice_samples[0])
    
    # Calculate total duration
    total_duration = 0
    for sample in voice_samples:
        try:
            audio, sr = librosa.load(str(sample), sr=None)
            total_duration += len(audio) / sr
        except:
            continue
    
    sample_analysis["total_duration"] = total_duration
    
    # Generate recommendations
    recommendations = {
        "quality": "Good" if total_duration > 600 else "Needs More Data",
        "recommended_epochs": 300 if total_duration > 600 else 500,
        "recommended_batch_size": 8 if total_duration > 1200 else 4,
        "estimated_training_time": f"{total_duration * 0.1:.0f}-{total_duration * 0.2:.0f} minutes",
        "analysis": sample_analysis
    }
    
    return recommendations
