import streamlit as st
import os
import sys
import subprocess
import tempfile
import shutil
import json
import librosa
import soundfile as sf
import numpy as np
from moviepy.editor import VideoFileClip, AudioFileClip
import torch
import torchaudio
import io
from pathlib import Path
import time
import zipfile
import requests
from datetime import datetime
import yaml

# Page configuration
st.set_page_config(
    page_title="RVC Voice Cloning Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF6B6B;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .section-header {
        font-size: 1.5rem;
        color: #4ECDC4;
        margin: 1rem 0;
        border-left: 4px solid #4ECDC4;
        padding-left: 1rem;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        margin: 1rem 0;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #e7f3ff;
        border: 1px solid #b3d9ff;
        color: #0c5460;
        margin: 1rem 0;
    }
    .warning-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
        margin: 1rem 0;
    }
    .training-progress {
        background: linear-gradient(45deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Configuration
class Config:
    def __init__(self):
        self.base_dir = Path("./rvc_models")
        self.models_dir = self.base_dir / "models"
        self.datasets_dir = self.base_dir / "datasets" 
        self.temp_dir = self.base_dir / "temp"
        self.logs_dir = self.base_dir / "logs"
        
        # Create directories
        for dir_path in [self.base_dir, self.models_dir, self.datasets_dir, self.temp_dir, self.logs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # RVC settings
        self.rvc_repo_url = "https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI"
        self.rvc_dir = self.base_dir / "RVC-WebUI"
        
        # Model configuration
        self.model_config = {
            "sample_rate": 40000,
            "hop_length": 512,
            "win_length": 2048,
            "n_fft": 2048,
            "f0_method": "harvest",  # or "pm", "crepe", "mangio-crepe"
            "batch_size": 8,
            "epochs": 300,
            "save_every_epoch": 50
        }

config = Config()

# Initialize session state
def init_session_state():
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False
    if 'current_model' not in st.session_state:
        st.session_state.current_model = None
    if 'training_progress' not in st.session_state:
        st.session_state.training_progress = 0
    if 'training_status' not in st.session_state:
        st.session_state.training_status = "Not Started"

class RVCModelManager:
    def __init__(self):
        self.config = config
        
    def check_rvc_installation(self):
        """Check if RVC is installed and install if necessary"""
        if not self.config.rvc_dir.exists():
            return False
        
        # Check for required files
        required_files = [
            "infer-web.py",
            "train-web.py", 
            "requirements.txt"
        ]
        
        for file in required_files:
            if not (self.config.rvc_dir / file).exists():
                return False
        
        return True
    
    def install_rvc(self):
        """Install RVC from GitHub"""
        try:
            with st.spinner("Installing RVC (this may take several minutes)..."):
                # Clone RVC repository - handle Windows file locking issues
                if self.config.rvc_dir.exists():
                    try:
                        # Try to remove directory gracefully
                        import stat
                        def handle_remove_readonly(func, path, exc):
                            if os.path.exists(path):
                                os.chmod(path, stat.S_IWRITE)
                                func(path)
                        
                        shutil.rmtree(self.config.rvc_dir, onerror=handle_remove_readonly)
                    except Exception as e:
                        st.warning(f"Could not remove existing RVC directory: {e}")
                        # Try alternative: rename and continue
                        import time
                        backup_name = f"{self.config.rvc_dir}_backup_{int(time.time())}"
                        try:
                            self.config.rvc_dir.rename(backup_name)
                        except:
                            st.error("Cannot install RVC: Directory is locked. Please restart your computer and try again.")
                            return False
                
                result = subprocess.run([
                    "git", "clone", self.config.rvc_repo_url, str(self.config.rvc_dir)
                ], capture_output=True, text=True, check=True)
                
                # Install compatible requirements (skip original requirements.txt due to Python 3.11 incompatibility)
                st.info("Installing compatible dependencies for Python 3.11...")
                compatible_packages = [
                    "numpy>=1.21.0",
                    "scipy>=1.7.0", 
                    "scikit-learn>=1.0.0",
                    "praat-parselmouth>=0.4.0",
                    "pyworld>=0.3.0",
                    "faiss-cpu>=1.7.0",
                    "fairseq>=0.12.0",
                    "gradio>=3.0.0",
                    "matplotlib>=3.5.0",
                    "tensorboard>=2.8.0"
                ]
                
                for package in compatible_packages:
                    try:
                        subprocess.run([
                            sys.executable, "-m", "pip", "install", package
                        ], check=False, capture_output=True)
                    except:
                        pass  # Continue if package fails
                
                # Download pre-trained models
                self.download_pretrained_models()
                
                st.success("✅ RVC installed successfully!")
                return True
                
        except subprocess.CalledProcessError as e:
            st.error(f"❌ Error installing RVC: {e}")
            return False
        except Exception as e:
            st.error(f"❌ Unexpected error: {e}")
            return False
    
    def download_pretrained_models(self):
        """Download required pre-trained models"""
        models_to_download = [
            {
                "name": "hubert_base.pt",
                "url": "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt",
                "path": self.config.rvc_dir / "assets" / "hubert" / "hubert_base.pt"
            },
            {
                "name": "rmvpe.pt", 
                "url": "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
                "path": self.config.rvc_dir / "assets" / "rmvpe" / "rmvpe.pt"
            }
        ]
        
        for model in models_to_download:
            model_path = model["path"]
            model_path.parent.mkdir(parents=True, exist_ok=True)
            
            if not model_path.exists():
                try:
                    st.info(f"Downloading {model['name']}...")
                    response = requests.get(model["url"], stream=True)
                    response.raise_for_status()
                    
                    with open(model_path, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                    
                    st.success(f"✅ Downloaded {model['name']}")
                except Exception as e:
                    st.warning(f"⚠️ Could not download {model['name']}: {e}")
    
    def get_available_models(self):
        """Get list of trained models"""
        models = []
        if self.config.models_dir.exists():
            for model_dir in self.config.models_dir.iterdir():
                if model_dir.is_dir():
                    model_info_file = model_dir / "model_info.json"
                    if model_info_file.exists():
                        try:
                            with open(model_info_file, 'r') as f:
                                info = json.load(f)
                            models.append({
                                "name": model_dir.name,
                                "path": model_dir,
                                "info": info
                            })
                        except:
                            pass
        return models
    
    def prepare_dataset(self, audio_files, model_name):
        """Prepare dataset for training"""
        dataset_dir = self.config.datasets_dir / model_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        # Clear existing dataset
        for file in dataset_dir.glob("*"):
            file.unlink()
        
        # Process and save audio files
        processed_files = []
        for i, audio_file in enumerate(audio_files):
            # Load audio
            audio, sr = librosa.load(io.BytesIO(audio_file.read()), sr=self.config.model_config["sample_rate"])
            
            # Split into segments (30 seconds each)
            segment_length = 30 * sr
            segments = []
            
            for start in range(0, len(audio), segment_length):
                end = min(start + segment_length, len(audio))
                segment = audio[start:end]
                
                if len(segment) >= 5 * sr:  # At least 5 seconds
                    segments.append(segment)
            
            # Save segments
            for j, segment in enumerate(segments):
                filename = f"{model_name}_{i:03d}_{j:03d}.wav"
                filepath = dataset_dir / filename
                sf.write(filepath, segment, sr)
                processed_files.append(filepath)
        
        return processed_files, dataset_dir
    
    def train_model(self, model_name, dataset_dir, progress_callback=None):
        """Train RVC model"""
        try:
            model_dir = self.config.models_dir / model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            
            # Create training configuration
            config_path = model_dir / "config.json"
            training_config = {
                "model_name": model_name,
                "dataset_path": str(dataset_dir),
                "model_path": str(model_dir),
                "sample_rate": self.config.model_config["sample_rate"],
                "hop_length": self.config.model_config["hop_length"],
                "win_length": self.config.model_config["win_length"],
                "n_fft": self.config.model_config["n_fft"],
                "f0_method": self.config.model_config["f0_method"],
                "batch_size": self.config.model_config["batch_size"],
                "epochs": self.config.model_config["epochs"],
                "save_every_epoch": self.config.model_config["save_every_epoch"],
                "created_at": datetime.now().isoformat()
            }
            
            with open(config_path, 'w') as f:
                json.dump(training_config, f, indent=2)
            
            # Start training process
            training_script = self.config.rvc_dir / "train_nsf_sim_cache_sid_load_pretrain.py"
            
            cmd = [
                sys.executable, str(training_script),
                "--model_name", model_name,
                "--dataset_path", str(dataset_dir),
                "--save_dir", str(model_dir),
                "--batch_size", str(self.config.model_config["batch_size"]),
                "--epochs", str(self.config.model_config["epochs"]),
                "--sample_rate", str(self.config.model_config["sample_rate"])
            ]
            
            # Run training
            process = subprocess.Popen(
                cmd, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.PIPE, 
                text=True,
                cwd=str(self.config.rvc_dir)
            )
            
            # Monitor progress
            current_epoch = 0
            total_epochs = self.config.model_config["epochs"]
            
            while process.poll() is None:
                output = process.stdout.readline()
                if output:
                    # Parse epoch information from output
                    if "epoch" in output.lower():
                        try:
                            # Extract epoch number
                            parts = output.split()
                            for i, part in enumerate(parts):
                                if "epoch" in part.lower() and i + 1 < len(parts):
                                    current_epoch = int(parts[i + 1])
                                    break
                        except:
                            pass
                    
                    if progress_callback:
                        progress = min(current_epoch / total_epochs, 1.0)
                        progress_callback(progress, current_epoch, output.strip())
            
            # Check if training completed successfully
            return_code = process.wait()
            
            if return_code == 0:
                # Save model info
                model_info = {
                    "name": model_name,
                    "created_at": datetime.now().isoformat(),
                    "config": training_config,
                    "status": "completed"
                }
                
                with open(model_dir / "model_info.json", 'w') as f:
                    json.dump(model_info, f, indent=2)
                
                return True, "Training completed successfully!"
            else:
                stderr = process.stderr.read()
                return False, f"Training failed: {stderr}"
                
        except Exception as e:
            return False, f"Training error: {str(e)}"
    
    def convert_voice(self, model_name, input_audio, output_path):
        """Convert voice using trained model"""
        try:
            model_dir = self.config.models_dir / model_name
            model_path = model_dir / f"{model_name}.pth"
            
            if not model_path.exists():
                return False, "Model file not found"
            
            # Save input audio temporarily
            temp_input = self.config.temp_dir / "temp_input.wav"
            sf.write(temp_input, input_audio, self.config.model_config["sample_rate"])
            
            # Run inference
            inference_script = self.config.rvc_dir / "infer_cli.py"
            
            cmd = [
                sys.executable, str(inference_script),
                "--model_path", str(model_path),
                "--input_path", str(temp_input),
                "--output_path", str(output_path),
                "--f0_method", self.config.model_config["f0_method"]
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(self.config.rvc_dir))
            
            if result.returncode == 0:
                return True, "Voice conversion completed successfully!"
            else:
                return False, f"Conversion failed: {result.stderr}"
                
        except Exception as e:
            return False, f"Conversion error: {str(e)}"

# Initialize components
init_session_state()
model_manager = RVCModelManager()

def extract_audio_from_video(video_file):
    """Extract audio from video file"""
    try:
        with st.spinner("Extracting audio from video..."):
            # Save video to temporary file
            temp_video = config.temp_dir / "temp_video.mp4"
            with open(temp_video, "wb") as f:
                f.write(video_file.read())
            
            # Extract audio
            video = VideoFileClip(str(temp_video))
            temp_audio = config.temp_dir / "extracted_audio.wav"
            video.audio.write_audiofile(str(temp_audio), verbose=False, logger=None)
            video.close()
            
            # Load audio data
            audio, sr = librosa.load(str(temp_audio), sr=config.model_config["sample_rate"])
            
            # Clean up
            temp_video.unlink()
            temp_audio.unlink()
            
            return audio, sr
    except Exception as e:
        st.error(f"Error extracting audio: {e}")
        return None, None

def combine_audio_video(video_file, audio_data, sample_rate):
    """Combine converted audio with original video"""
    try:
        with st.spinner("Creating final video..."):
            # Save original video
            temp_video = config.temp_dir / "original_video.mp4"
            with open(temp_video, "wb") as f:
                f.write(video_file.read())
            
            # Save converted audio
            temp_audio = config.temp_dir / "converted_audio.wav"
            sf.write(temp_audio, audio_data, sample_rate)
            
            # Combine video and audio
            video = VideoFileClip(str(temp_video))
            audio = AudioFileClip(str(temp_audio))
            
            # Ensure audio duration matches video
            if audio.duration > video.duration:
                audio = audio.subclip(0, video.duration)
            elif audio.duration < video.duration:
                # Loop audio if needed
                loops = int(video.duration / audio.duration) + 1
                audio = audio.loop(n=loops).subclip(0, video.duration)
            
            final_video = video.set_audio(audio)
            output_path = config.temp_dir / "output_video.mp4"
            final_video.write_videofile(str(output_path), verbose=False, logger=None)
            
            # Clean up
            video.close()
            audio.close()
            final_video.close()
            temp_video.unlink()
            temp_audio.unlink()
            
            # Read output video as bytes
            with open(output_path, "rb") as f:
                video_bytes = f.read()
            
            output_path.unlink()
            
            return video_bytes
    except Exception as e:
        st.error(f"Error combining audio and video: {e}")
        return None

def main():
    st.markdown("<h1 class='main-header'>🎙️ RVC Voice Cloning Studio</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; font-size: 1.2rem; color: #666;'>Train your own RVC model and convert any voice to yours</p>", unsafe_allow_html=True)
    
    # Show current Python version and compatibility warning
    python_version = sys.version_info
    st.info(f"🐍 Python Version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    if python_version >= (3, 11):
        st.warning("⚠️ **Compatibility Note**: You're using Python 3.11+. Some RVC dependencies may need manual configuration. The studio will work with basic voice processing features.")
    
    # Check RVC installation - simplified approach
    if not model_manager.check_rvc_installation():
        st.markdown("<h2 class='section-header'>🔧 RVC Setup Required</h2>", unsafe_allow_html=True)
        st.markdown("<div class='warning-box'>⚠️ RVC is not installed. You can either:</div>", unsafe_allow_html=True)
        
        tab1, tab2 = st.tabs(["🚀 Auto Install", "📋 Manual Setup"])
        
        with tab1:
            st.markdown("### Automatic Installation")
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                if st.button("🚀 Install RVC", type="primary", use_container_width=True):
                    if model_manager.install_rvc():
                        st.rerun()
        
        with tab2:
            st.markdown("### Manual Setup (Recommended for Python 3.11+)")
            st.markdown("""
            **Option 1: Use Basic Voice Processing**
            The studio can work with basic audio processing features even without full RVC:
            - Extract audio from videos ✅
            - Basic voice conversion using pitch/tone adjustment ✅
            - Combine audio back to video ✅
            
            **Option 2: Manual RVC Installation**
            1. Create a Python 3.10 virtual environment
            2. Install RVC dependencies manually
            3. Place RVC files in `rvc_models/RVC-WebUI/`
            
            **Option 3: Use Alternative Voice Processing**
            Continue with the simplified voice processing below.
            """)
            
            if st.button("🎵 Continue with Basic Voice Processing", type="primary"):
                st.session_state.use_basic_processing = True
        
        if not st.session_state.get('use_basic_processing', False):
            return
    
    # Check for existing models
    available_models = model_manager.get_available_models()
    
    # Always show basic processing as primary option due to Python 3.11 compatibility
    st.markdown("<div class='info-box'>🎵 <strong>Ready to Use!</strong> Basic Voice Processing mode works immediately with your Python 3.11 setup. No additional installation required!</div>", unsafe_allow_html=True)
    
    # Interface selection
    st.markdown("<h2 class='section-header'>🎯 Choose Your Voice Conversion Mode</h2>", unsafe_allow_html=True)
    
    if available_models:
        tab1, tab2, tab3 = st.tabs(["🎵 Basic Voice Processing (Recommended)", "🔄 Advanced RVC Conversion", "🎓 Train New Model"])
        
        with tab1:
            basic_voice_processing_interface()
        
        with tab2:
            voice_conversion_interface(available_models)
            
        with tab3:
            model_training_interface()
    else:
        tab1, tab2 = st.tabs(["🎵 Basic Voice Processing (Recommended)", "🎓 Train RVC Model"])
        
        with tab1:
            st.markdown("<div class='success-box'>✅ <strong>Start Here!</strong> This mode works perfectly with your current setup.</div>", unsafe_allow_html=True)
            basic_voice_processing_interface()
        
        with tab2:
            model_training_interface()

def voice_conversion_interface(available_models):
    """Interface for voice conversion using trained models"""
    st.markdown("<h3 class='section-header'>🎤 Voice Conversion</h3>", unsafe_allow_html=True)
    
    # Model selection
    model_names = [model["name"] for model in available_models]
    selected_model = st.selectbox("Choose your trained model:", model_names)
    
    if selected_model:
        model_info = next(model for model in available_models if model["name"] == selected_model)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info(f"**Model:** {model_info['name']}")
            st.info(f"**Created:** {model_info['info'].get('created_at', 'Unknown')}")
            st.info(f"**Status:** {model_info['info'].get('status', 'Unknown')}")
        
        with col2:
            st.markdown("### 📹 Upload Video to Convert")
            uploaded_video = st.file_uploader(
                "Choose MP4 video file",
                type=['mp4'],
                help="Upload the video whose voice you want to convert to yours"
            )
        
        if uploaded_video:
            st.video(uploaded_video)
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("🎵 Extract Audio from Video", type="primary", use_container_width=True):
                    uploaded_video.seek(0)  # Reset file pointer
                    audio_data, sample_rate = extract_audio_from_video(uploaded_video)
                    if audio_data is not None:
                        st.session_state.extracted_audio = (audio_data, sample_rate)
                        st.success("✅ Audio extracted successfully!")
                        
                        # Play extracted audio
                        audio_bytes = io.BytesIO()
                        sf.write(audio_bytes, audio_data, sample_rate, format='WAV')
                        st.audio(audio_bytes.getvalue(), format='audio/wav')
            
            with col2:
                if hasattr(st.session_state, 'extracted_audio') and st.button("🎭 Convert Voice", type="primary", use_container_width=True):
                    audio_data, sample_rate = st.session_state.extracted_audio
                    
                    # Convert voice
                    with st.spinner("Converting voice using your trained model..."):
                        output_path = config.temp_dir / "converted_output.wav"
                        success, message = model_manager.convert_voice(selected_model, audio_data, output_path)
                        
                        if success and output_path.exists():
                            # Load converted audio
                            converted_audio, converted_sr = librosa.load(str(output_path), sr=sample_rate)
                            st.session_state.converted_audio = (converted_audio, converted_sr)
                            
                            st.success("🎉 Voice conversion completed!")
                            
                            # Play converted audio
                            audio_bytes = io.BytesIO()
                            sf.write(audio_bytes, converted_audio, converted_sr, format='WAV')
                            st.audio(audio_bytes.getvalue(), format='audio/wav')
                            
                            output_path.unlink()  # Clean up
                        else:
                            st.error(f"❌ Conversion failed: {message}")
            
            # Create final video
            if hasattr(st.session_state, 'converted_audio'):
                st.markdown("### 🎬 Create Final Video")
                if st.button("🎬 Generate Video with Your Voice", type="primary", use_container_width=True):
                    uploaded_video.seek(0)  # Reset file pointer
                    converted_audio, converted_sr = st.session_state.converted_audio
                    
                    final_video_bytes = combine_audio_video(uploaded_video, converted_audio, converted_sr)
                    
                    if final_video_bytes:
                        st.success("🎉 Final video created successfully!")
                        st.video(final_video_bytes)
                        
                        st.download_button(
                            label="📥 Download Video with Your Voice",
                            data=final_video_bytes,
                            file_name=f"converted_video_{selected_model}.mp4",
                            mime="video/mp4",
                            use_container_width=True
                        )

def model_training_interface():
    """Interface for training new RVC models"""
    st.markdown("<h3 class='section-header'>🎓 Train New RVC Model</h3>", unsafe_allow_html=True)
    
    # Check if RVC is properly installed
    if not model_manager.check_rvc_installation():
        st.markdown("<div class='warning-box'>⚠️ <strong>RVC Training Not Available</strong><br/>RVC is not properly installed due to Python 3.11 compatibility issues. Use the Basic Voice Processing mode instead for immediate voice conversion!</div>", unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🎵 Go to Basic Voice Processing", type="primary", use_container_width=True):
                st.session_state.use_basic_processing = True
                st.rerun()
        return
    
    # Model name input
    model_name = st.text_input(
        "Model Name",
        placeholder="e.g., my_voice_model",
        help="Enter a unique name for your voice model"
    )
    
    if model_name:
        # Check if model already exists
        existing_models = model_manager.get_available_models()
        if any(model["name"] == model_name for model in existing_models):
            st.warning("⚠️ A model with this name already exists. Choose a different name.")
            return
        
        st.markdown("### 🎤 Upload Your Voice Samples")
        st.markdown("<div class='info-box'>📝 <strong>Important:</strong> Upload multiple MP3 files of your voice (at least 10-20 minutes total). Better quality and quantity = better results!</div>", unsafe_allow_html=True)
        
        uploaded_files = st.file_uploader(
            "Choose MP3 files of your voice",
            type=['mp3', 'wav'],
            accept_multiple_files=True,
            help="Upload multiple audio files with your voice samples"
        )
        
        if uploaded_files:
            st.success(f"✅ Uploaded {len(uploaded_files)} audio files")
            
            # Show file details
            total_duration = 0
            for i, file in enumerate(uploaded_files):
                file_data = file.read()
                audio, sr = librosa.load(io.BytesIO(file_data), sr=None)
                duration = len(audio) / sr
                total_duration += duration
                
                st.write(f"**{file.name}**: {duration:.1f} seconds")
                file.seek(0)  # Reset file pointer
            
            st.info(f"**Total Duration**: {total_duration:.1f} seconds ({total_duration/60:.1f} minutes)")
            
            if total_duration < 300:  # Less than 5 minutes
                st.warning("⚠️ For best results, upload at least 10-20 minutes of voice data.")
            
            # Training configuration
            st.markdown("### ⚙️ Training Settings")
            
            col1, col2 = st.columns(2)
            
            with col1:
                epochs = st.slider("Training Epochs", 100, 1000, 300, 50, 
                                 help="More epochs = better quality but longer training time")
                batch_size = st.selectbox("Batch Size", [4, 8, 16, 32], index=1,
                                        help="Larger batch size = faster training but more memory usage")
            
            with col2:
                f0_method = st.selectbox("F0 Extraction Method", 
                                       ["harvest", "pm", "crepe", "mangio-crepe"], 
                                       help="Pitch extraction method - harvest is most stable")
                save_frequency = st.slider("Save Every N Epochs", 10, 100, 50, 10)
            
            # Update config
            config.model_config.update({
                "epochs": epochs,
                "batch_size": batch_size,
                "f0_method": f0_method,
                "save_every_epoch": save_frequency
            })
            
            # Start training
            if st.button("🚀 Start Training", type="primary", use_container_width=True):
                
                # Prepare dataset
                with st.spinner("Preparing dataset..."):
                    processed_files, dataset_dir = model_manager.prepare_dataset(uploaded_files, model_name)
                    st.success(f"✅ Prepared {len(processed_files)} audio segments")
                
                # Training progress container
                progress_container = st.container()
                
                with progress_container:
                    st.markdown("<div class='training-progress'><h4>🎯 Training in Progress</h4></div>", unsafe_allow_html=True)
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    epoch_text = st.empty()
                    log_text = st.empty()
                
                def progress_callback(progress, epoch, log_message):
                    progress_bar.progress(progress)
                    status_text.text(f"Training Progress: {progress*100:.1f}%")
                    epoch_text.text(f"Current Epoch: {epoch}/{epochs}")
                    log_text.text(f"Status: {log_message}")
                
                # Start training
                success, message = model_manager.train_model(model_name, dataset_dir, progress_callback)
                
                if success:
                    st.success("🎉 Model training completed successfully!")
                    st.balloons()
                    
                    # Update session state
                    st.session_state.model_trained = True
                    st.session_state.current_model = model_name
                    
                    st.markdown(f"<div class='success-box'>✅ Your model '{model_name}' is ready for voice conversion!</div>", unsafe_allow_html=True)
                    
                    if st.button("🔄 Refresh Page to Use New Model"):
                        st.rerun()
                else:
                    st.error(f"❌ Training failed: {message}")

def basic_voice_processing_interface():
    """Basic voice processing interface without full RVC"""
    st.markdown("<h3 class='section-header'>🎵 Basic Voice Processing</h3>", unsafe_allow_html=True)
    st.markdown("<div class='info-box'>This mode provides basic voice conversion using pitch and tone adjustments, similar to the previous voice converter.</div>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎤 Upload Your Reference Voice")
        reference_audio = st.file_uploader(
            "Choose your voice MP3",
            type=['mp3', 'wav'],
            help="Upload an MP3/WAV file with your voice (15+ seconds recommended)"
        )
        
        if reference_audio:
            st.audio(reference_audio)
            
            # Load and analyze reference audio
            audio_data = reference_audio.read()
            ref_audio, ref_sr = librosa.load(io.BytesIO(audio_data), sr=config.model_config["sample_rate"])
            duration = len(ref_audio) / ref_sr
            
            st.info(f"**Duration**: {duration:.1f} seconds")
            
            if duration < 15:
                st.warning("⚠️ For better results, use a reference audio of 15+ seconds")
    
    with col2:
        st.markdown("### 📹 Upload Target Video")
        target_video = st.file_uploader(
            "Choose MP4 video",
            type=['mp4'],
            help="Upload the video whose voice you want to convert"
        )
        
        if target_video:
            st.video(target_video)
    
    if reference_audio and target_video:
        st.markdown("### ⚙️ Voice Conversion Settings")
        
        # Add helpful guidance
        st.markdown("<div class='info-box'>💡 <strong>Tip:</strong> Start with 'Direct Audio Replacement' for the most natural results. This simply replaces the video's audio with your voice recording.</div>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            conversion_method = st.selectbox(
                "Conversion Method",
                ["Direct Audio Replacement", "Smart Audio Looping", "Voice Characteristic Transfer"],
                help="Direct Audio Replacement: Your voice replaces video (most natural). Voice Characteristic Transfer: Converts video speech to your voice (advanced)."
            )
            
            pitch_adjustment = st.slider("Pitch Adjustment (semitones)", -6, 6, 0, 1, 
                                       help="Adjust pitch to better match your voice")
        
        with col2:
            volume_boost = st.slider("Volume Boost", 0.5, 2.0, 1.0, 0.1,
                                   help="Adjust the volume of the converted voice")
            
            audio_quality = st.selectbox("Audio Quality", ["High", "Medium", "Fast"],
                                       help="Higher quality takes more processing time")
        
        if st.button("🎭 Convert Voice", type="primary", use_container_width=True):
            with st.spinner("Converting voice..."):
                # Extract audio from video
                target_video.seek(0)
                target_audio, target_sr = extract_audio_from_video(target_video)
                
                if target_audio is not None:
                    reference_audio.seek(0)
                    ref_data = reference_audio.read()
                    ref_audio, ref_sr = librosa.load(io.BytesIO(ref_data), sr=target_sr)
                    
                    # Apply basic voice conversion
                    converted_audio = apply_basic_voice_conversion(
                        target_audio, ref_audio, target_sr,
                        method=conversion_method,
                        pitch_shift=pitch_adjustment,
                        volume_boost=volume_boost
                    )
                    
                    if converted_audio is not None:
                        st.success("✅ Voice conversion completed!")
                        
                        # Play converted audio
                        audio_bytes = io.BytesIO()
                        sf.write(audio_bytes, converted_audio, target_sr, format='WAV')
                        st.audio(audio_bytes.getvalue(), format='audio/wav')
                        
                        # Create final video
                        st.markdown("### 🎬 Create Final Video")
                        if st.button("🎬 Generate Video", type="primary"):
                            target_video.seek(0)
                            final_video_bytes = combine_audio_video(target_video, converted_audio, target_sr)
                            
                            if final_video_bytes:
                                st.success("🎉 Final video created!")
                                st.video(final_video_bytes)
                                
                                st.download_button(
                                    label="📥 Download Converted Video",
                                    data=final_video_bytes,
                                    file_name="converted_video_basic.mp4",
                                    mime="video/mp4"
                                )

def apply_basic_voice_conversion(target_audio, reference_audio, sample_rate, 
                                method="Voice Characteristic Transfer", pitch_shift=0, volume_boost=1.0):
    """Apply gentle voice conversion - avoid alien sound artifacts"""
    try:
        if method == "Voice Characteristic Transfer":
            # Start with target audio (preserves content/words)
            converted = target_audio.copy()
            
            # Very gentle pitch analysis and adjustment
            try:
                # Use a more robust pitch detection
                ref_pitch = librosa.yin(reference_audio, fmin=80, fmax=400, sr=sample_rate, threshold=0.1)
                target_pitch = librosa.yin(target_audio, fmin=80, fmax=400, sr=sample_rate, threshold=0.1)
                
                # Get median pitch, being very conservative
                ref_pitch_clean = ref_pitch[ref_pitch > 0]
                target_pitch_clean = target_pitch[target_pitch > 0]
                
                if len(ref_pitch_clean) > 0 and len(target_pitch_clean) > 0:
                    ref_pitch_median = np.median(ref_pitch_clean)
                    target_pitch_median = np.median(target_pitch_clean)
                    
                    if ref_pitch_median > 0 and target_pitch_median > 0:
                        # Calculate pitch difference in semitones
                        pitch_ratio = ref_pitch_median / target_pitch_median
                        auto_pitch_shift = 12 * np.log2(pitch_ratio)
                        
                        # Be VERY conservative with automatic pitch shift
                        auto_pitch_shift = np.clip(auto_pitch_shift, -3, 3)  # Max 3 semitones
                        
                        # Only apply if the difference is significant but not extreme
                        if abs(auto_pitch_shift) > 0.5 and abs(auto_pitch_shift) < 4:
                            converted = librosa.effects.pitch_shift(
                                converted, sr=sample_rate, n_steps=auto_pitch_shift * 0.5  # Even more gentle
                            )
            except Exception as e:
                # If pitch detection fails, skip it completely
                pass
            
            # Apply user pitch adjustment (also limit this)
            if pitch_shift != 0:
                limited_pitch_shift = np.clip(pitch_shift, -6, 6)
                converted = librosa.effects.pitch_shift(converted, sr=sample_rate, n_steps=limited_pitch_shift * 0.7)
            
            # Very gentle spectral adjustment - only if really needed
            try:
                target_brightness = np.mean(librosa.feature.spectral_centroid(y=target_audio, sr=sample_rate))
                ref_brightness = np.mean(librosa.feature.spectral_centroid(y=reference_audio, sr=sample_rate))
                
                brightness_diff = abs(ref_brightness - target_brightness)
                
                # Only adjust if there's a significant difference (>500 Hz)
                if brightness_diff > 500:
                    if ref_brightness > target_brightness and brightness_diff > 800:
                        # Very mild brightening
                        converted = librosa.effects.preemphasis(converted, coef=0.05)
                    elif target_brightness > ref_brightness and brightness_diff > 800:
                        # Very mild warming
                        from scipy import signal
                        b, a = signal.butter(1, 0.9, btype='low')  # Very gentle filter
                        converted = signal.filtfilt(b, a, converted)
            except:
                pass  # Skip spectral processing if it fails
                
        elif method == "Smart Audio Looping":
            # This method replaces the content entirely with user's voice
            target_length = len(target_audio)
            ref_length = len(reference_audio)
            
            if ref_length >= target_length:
                converted = reference_audio[:target_length]
            else:
                # Smart looping with smooth transitions
                converted = []
                fade_samples = min(2000, ref_length // 15)  # Longer, smoother fades
                
                remaining = target_length
                while remaining > 0:
                    if remaining >= ref_length:
                        segment = reference_audio.copy()
                        # Apply crossfade
                        if len(converted) > 0 and fade_samples > 0:
                            # Create smooth transition
                            fade_in = np.linspace(0, 1, fade_samples)
                            segment[:fade_samples] *= fade_in
                        converted.extend(segment)
                        remaining -= ref_length
                    else:
                        segment = reference_audio[:remaining]
                        converted.extend(segment)
                        remaining = 0
                
                converted = np.array(converted)
        
        else:  # Direct Audio Replacement
            # Simple replacement - most reliable method
            if len(reference_audio) >= len(target_audio):
                converted = reference_audio[:len(target_audio)]
            else:
                # Simple looping
                loops_needed = int(len(target_audio) / len(reference_audio)) + 1
                looped_ref = np.tile(reference_audio, loops_needed)
                converted = looped_ref[:len(target_audio)]
            
            # Apply gentle pitch adjustment if requested
            if pitch_shift != 0:
                limited_pitch = np.clip(pitch_shift, -4, 4)
                converted = librosa.effects.pitch_shift(converted, sr=sample_rate, n_steps=limited_pitch)
        
        # Gentle volume matching
        target_rms = np.sqrt(np.mean(target_audio**2))
        converted_rms = np.sqrt(np.mean(converted**2))
        
        if target_rms > 0 and converted_rms > 0:
            # Very conservative volume matching
            volume_ratio = target_rms / converted_rms
            volume_ratio = np.clip(volume_ratio, 0.5, 2.0)  # Limit volume changes
            converted = converted * volume_ratio
        
        # Apply user volume boost
        if volume_boost != 1.0:
            boost = np.clip(volume_boost, 0.3, 3.0)
            converted = converted * boost
        
        # Gentle normalization to prevent clipping
        max_val = np.max(np.abs(converted))
        if max_val > 0.9:
            converted = converted * (0.9 / max_val)
        
        # Apply very gentle compression to smooth out any artifacts
        try:
            # Simple dynamic range compression
            threshold = 0.7
            ratio = 0.3
            above_threshold = np.abs(converted) > threshold
            compressed = converted.copy()
            compressed[above_threshold] = np.sign(converted[above_threshold]) * (
                threshold + (np.abs(converted[above_threshold]) - threshold) * ratio
            )
            converted = compressed
        except:
            pass
        
        return converted
        
    except Exception as e:
        st.error(f"Error in voice conversion: {e}")
        # Return original target audio if conversion fails
        return target_audio

# Sidebar
with st.sidebar:
    st.markdown("## 🎛️ RVC Studio")
    
    st.markdown("### 📊 System Status")
    rvc_installed = model_manager.check_rvc_installation()
    st.write(f"**RVC Installed**: {'✅' if rvc_installed else '❌'}")
    
    if rvc_installed:
        models = model_manager.get_available_models()
        st.write(f"**Trained Models**: {len(models)}")
        
        if models:
            st.markdown("### 🎯 Available Models")
            for model in models:
                st.write(f"• {model['name']}")
    
    st.markdown("### 📚 Quick Guide")
    st.markdown("""
    **First Time Setup:**
    1. Install RVC (automatic)
    2. Upload voice samples (MP3s)
    3. Train your model (30+ minutes)
    4. Convert videos to your voice!
    
    **Voice Conversion:**
    1. Select trained model
    2. Upload MP4 video
    3. Extract audio
    4. Convert voice
    5. Download result
    """)
    
    st.markdown("### ⚙️ Tips")
    st.markdown("""
    - Use 10+ minutes of voice data
    - Record in quiet environment
    - Speak clearly and naturally
    - More data = better results
    - Training takes 30-60 minutes
    """)

if __name__ == "__main__":
    main()
