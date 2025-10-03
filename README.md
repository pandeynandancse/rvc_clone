# RVC Voice Cloning Studio

A comprehensive Streamlit application for training and using RVC (Retrieval-based Voice Conversion) models to clone your voice and convert any video to use your voice.

## 🎯 Features

### 🎓 **Model Training**
- **Automatic RVC Setup**: Downloads and configures RVC from GitHub
- **Voice Sample Processing**: Upload multiple MP3/WAV files of your voice
- **Dataset Preparation**: Automatically segments and processes audio
- **Custom Model Training**: Train personalized RVC models with your voice
- **Training Progress**: Real-time monitoring of training progress
- **Model Persistence**: Automatically saves trained models for future use

### 🔄 **Voice Conversion**
- **Video Processing**: Extract audio from MP4 videos
- **Voice Conversion**: Convert extracted audio to your voice using trained models
- **Video Recreation**: Combine converted audio back with original video
- **Model Management**: Automatically detects and loads existing models
- **High Quality Output**: Professional-quality voice conversion results

### 🎨 **User Interface**
- **Modern Streamlit UI**: Beautiful, responsive web interface
- **Progress Tracking**: Visual progress bars and status updates
- **Model Selection**: Easy switching between different trained models
- **File Management**: Drag-and-drop file uploads
- **Real-time Preview**: Audio playback for immediate feedback

## 🏗️ Architecture

```
Input MP4 Video → Audio Extraction → Voice Conversion → Final Video Output
                                          ↑
                  Voice Samples → RVC Model Training → Trained Model
```

### Components:
1. **RVC Model Manager**: Handles model training, loading, and inference
2. **Audio Processor**: Extracts and processes audio from videos
3. **Training Pipeline**: Manages dataset preparation and model training
4. **Inference Engine**: Performs voice conversion using trained models
5. **Video Processor**: Combines converted audio back with video

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Git (for RVC installation)
- FFmpeg (for video processing)
- CUDA-compatible GPU recommended (for faster training)

### Installation

1. **Clone or Download the Project**
   ```bash
   # Download the files to your directory
   ```

2. **Run the Setup Script**
   ```bash
   # On Windows:
   run_rvc_studio.bat
   
   # On Linux/Mac:
   chmod +x run_rvc_studio.sh
   ./run_rvc_studio.sh
   ```

3. **Manual Installation (if needed)**
   ```bash
   # Create virtual environment
   python -m venv rvc_env
   
   # Activate (Windows)
   rvc_env\Scripts\activate
   
   # Activate (Linux/Mac)
   source rvc_env/bin/activate
   
   # Install requirements
   pip install -r requirements_rvc.txt
   
   # Run application
   streamlit run rvc_voice_cloning_studio.py
   ```

4. **Access the Application**
   - Open browser to: `http://localhost:8501`

## 📋 Usage Guide

### 🎓 **First Time Setup (Training Your Model)**

#### Step 1: RVC Installation
- The app will automatically detect if RVC is installed
- Click "Install RVC" if needed (takes 5-10 minutes)
- Downloads RVC from GitHub and required pre-trained models

#### Step 2: Prepare Voice Samples
- Record 10-20 minutes of your voice in MP3/WAV format
- Use clear, high-quality recordings
- Multiple shorter files are better than one long file
- Record in a quiet environment

#### Step 3: Train Your Model
1. Go to "Train New Model" tab
2. Enter a unique model name (e.g., "my_voice")
3. Upload your voice sample files
4. Configure training settings:
   - **Epochs**: 300-500 (more = better quality, longer time)
   - **Batch Size**: 8-16 (higher = faster, more memory)
   - **F0 Method**: "harvest" (most stable)
5. Click "Start Training"
6. Wait 30-60 minutes for training to complete

#### Step 4: Training Progress
- Monitor real-time progress bars
- View current epoch and training logs
- Training saves automatically every 50 epochs
- Final model saved when training completes

### 🔄 **Voice Conversion (Using Trained Models)**

#### Step 1: Select Model
- App automatically detects trained models
- Choose from dropdown of available models
- View model information and creation date

#### Step 2: Upload Target Video
1. Select "Voice Conversion" tab
2. Upload MP4 video file
3. Preview the video in the interface

#### Step 3: Extract Audio
1. Click "Extract Audio from Video"
2. Audio is extracted and processed
3. Preview the extracted audio

#### Step 4: Convert Voice
1. Click "Convert Voice"
2. App processes audio through your trained model
3. Preview the converted audio with your voice

#### Step 5: Create Final Video
1. Click "Generate Video with Your Voice"
2. App combines converted audio with original video
3. Download the final result

## ⚙️ Configuration Options

### Training Settings
- **Sample Rate**: 40kHz (high quality)
- **Hop Length**: 512 samples
- **Window Length**: 2048 samples
- **F0 Methods**: harvest, pm, crepe, mangio-crepe
- **Batch Sizes**: 4, 8, 16, 32
- **Epochs**: 100-1000 (default: 300)

### Audio Processing
- **Automatic Segmentation**: 30-second chunks
- **Minimum Segment Length**: 5 seconds
- **Sample Rate Conversion**: Automatic
- **Format Support**: MP3, WAV, MP4

## 📊 System Requirements

### Minimum Requirements
- **CPU**: Quad-core processor
- **RAM**: 8GB
- **Storage**: 10GB free space
- **GPU**: Optional (CPU training supported)

### Recommended Requirements
- **CPU**: 8+ core processor
- **RAM**: 16GB+
- **Storage**: 20GB+ SSD
- **GPU**: NVIDIA RTX 3060+ with 8GB+ VRAM

### Training Time Estimates
- **CPU Only**: 2-4 hours
- **GPU (RTX 3060)**: 30-60 minutes
- **GPU (RTX 4080+)**: 15-30 minutes

## 📁 File Structure

```
rvc_models/
├── models/          # Trained RVC models
│   ├── my_voice/    # Individual model directory
│   │   ├── model_info.json
│   │   ├── my_voice.pth
│   │   └── config.json
├── datasets/        # Training datasets
├── temp/            # Temporary processing files
├── logs/            # Training logs
└── RVC-WebUI/      # RVC installation
```

## 🔧 Troubleshooting

### Common Issues

1. **"RVC Installation Failed"**
   - Ensure Git is installed and in PATH
   - Check internet connection
   - Try running as administrator

2. **"Training Failed"**
   - Check voice sample quality and length
   - Ensure sufficient disk space (5GB+)
   - Verify no other training processes running

3. **"Voice Conversion Poor Quality"**
   - Train with more voice data (15+ minutes)
   - Use higher epoch count (500+)
   - Ensure training completed successfully

4. **"Out of Memory During Training"**
   - Reduce batch size to 4 or 8
   - Close other applications
   - Consider using CPU-only training

### Performance Tips
- Use SSD storage for faster I/O
- Close unnecessary applications during training
- Use GPU acceleration when available
- Record voice samples in quiet environment
- Use consistent microphone and settings

## 🎯 Best Practices

### Voice Sample Recording
- **Duration**: 15-30 minutes total
- **Quality**: 44.1kHz, 16-bit minimum
- **Environment**: Quiet room, no echo
- **Content**: Varied speech (read articles, books)
- **Consistency**: Same microphone and distance

### Training Optimization
- **Data Preparation**: Clean, segment properly
- **Epoch Count**: Start with 300, increase if needed
- **Monitoring**: Check training logs regularly
- **Validation**: Test model during training

### Conversion Quality
- **Model Selection**: Use well-trained models
- **Input Quality**: High-quality source videos
- **Post-Processing**: Check output before final use

## 🚨 Important Notes

### Ethical Usage
- Only clone your own voice or with explicit permission
- Respect privacy and consent
- Follow local laws regarding voice synthesis
- Do not use for deceptive purposes

### Technical Limitations
- Training requires significant computational resources
- Quality depends on training data quantity and quality
- Real-time conversion not supported
- Works best with single-speaker content

## 🔄 Updates and Maintenance

The app automatically:
- Checks for trained models on startup
- Manages temporary files and cleanup
- Validates model integrity
- Provides system status information

## 📞 Support

### System Status
- Check sidebar for installation status
- View available models and system info
- Monitor training progress in real-time

### Logs and Debugging
- Training logs saved in `rvc_models/logs/`
- Check console output for detailed errors
- Temporary files in `rvc_models/temp/` for debugging

---

## 🎉 Ready to Clone Your Voice!

This RVC Voice Cloning Studio provides a complete pipeline for training personalized voice models and converting any video to use your voice. The system handles all the complexity while providing a simple, intuitive interface.

**Quick Start Command:**
```bash
run_rvc_studio.bat
```

Then open `http://localhost:8501` and start cloning your voice! 🎙️✨

