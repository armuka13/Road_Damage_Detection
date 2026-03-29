# 🛣️ RoadGuard AI - Road Damage Detection System

A deep learning-based application for automated detection and classification of road surface defects using computer vision.

---

## 👥 Team Members

| Name | Role | Responsibilities |
|------|------|-----------------|
| Nikola | Frontend Developer | Streamlit application development, UI/UX design, card-based layout implementation, PDF report generation |
| Arjan | ML Engineer | Model training, data preprocessing, hyperparameter tuning, model optimization |

Note: Both team members collaborated throughout the project, providing mutual support across all phases of development.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Installation](#installation)
- [Usage](#usage)
- [AI Approach](#ai-approach)
- [Project Structure](#project-structure)
- [Model Performance](#model-performance)
- [Future Improvements](#future-improvements)

---

## 🎯 Overview

RoadGuard AI is an intelligent road damage detection system that automatically identifies and classifies four types of road surface defects:

1. Potholes (Critical severity)
2. Alligator Cracks (High severity)
3. Transverse Cracks (Medium severity)
4. Longitudinal Cracks (Low severity)

The system uses a deep learning model based on MobileNetV2 architecture to provide real-time analysis of road images, generating detailed reports suitable for maintenance planning and road safety assessments.

---

## ✨ Features

### Core Functionality
- 🔍 Multi-image batch processing - Analyze multiple road images simultaneously
- 🎯 4-class damage classification - Accurate categorization of road defects
- ⚠️ Safety override system - Prioritizes critical damage types (potholes, severe cracks)
- 📊 Confidence scoring - Provides probability distributions for all classes
- 🎨 Card-based UI - Clean, modern interface with expandable details

### Advanced Features
- 📄 PDF Report Generation - Professional reports with executive summaries
- 📈 Real-time metrics - Live statistics during analysis
- 🔄 Progress tracking - Visual feedback during batch processing
- 🎨 Severity color-coding - Intuitive visual indicators (🔴 🟠 🟡 🔵)

---

## 🛠️ Technology Stack

### Machine Learning
- PyTorch - Deep learning framework
- torchvision - Pre-trained models and image transformations
- MobileNetV2 - Base architecture (transfer learning)

### Frontend
- Streamlit - Web application framework
- Pillow (PIL) - Image processing
- Pandas - Data manipulation

### Reporting
- ReportLab - PDF generation
- Matplotlib/Plotly (optional) - Data visualization

### Hardware
- CUDA - GPU acceleration (NVIDIA RTX 3050)
- CPU fallback - Compatible with non-GPU systems

---

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- (Optional) NVIDIA GPU with CUDA support for faster inference

### Required Dependencies
```txt
streamlit>=1.28.0
torch>=2.0.0
torchvision>=0.15.0
Pillow>=10.0.0
pandas>=2.0.0
reportlab>=4.0.0
```

### Step 4: Download Model Weights
Ensure the trained model file is in the project directory:
```
roadguard-ai/
├── best_model_Stage2.pth  ← Model weights file
├── app.py
├── README.md
└── requirements.txt
```

---

## 🚀 Usage

### Running the Application

1. Start the Streamlit server:
```bash
streamlit run app.py
```

2. Open your browser:
   - The application will automatically open at `http://localhost:8501`
   - If not, manually navigate to the provided URL

3. Upload images:
   - Click "Browse files" or drag-and-drop road images
   - Supported formats: JPG, JPEG, PNG
   - Multiple files can be uploaded simultaneously

4. Analyze:
   - Click "🔍 Analyze Road Surface"
   - Wait for processing to complete
   - Review results organized by severity

5. Export results:
   - Click "📄 Download PDF Report" for comprehensive documentation
   - Reports include executive summaries and detailed analysis

### Example Workflow
```bash
# 1. Activate environment
source venv/bin/activate  # or venv\Scripts\activate on Windows

# 2. Run application
streamlit run app.py

# 3. Upload road images through the web interface

# 4. Download PDF report after analysis
```

---

## 🤖 AI Approach

### Dataset

The model was trained on the RDD-2022 (Road Damage Detection) dataset with the following characteristics:

- Dataset split into train/validation/test sets
- Four damage classes with varying frequencies
- Balanced sampling using WeightedRandomSampler to handle class imbalance
- Images captured from real-world road conditions

Class distribution (approximate):
- Longitudinal Crack: Most common
- Transverse Crack: Common
- Alligator Crack: Less common
- Pothole: Least common (but most critical)

### Model Architecture

Base Model: MobileNetV2 (pre-trained on ImageNet)

Custom Classifier Head:
```python
nn.Sequential(
    nn.Linear(1280, 256),      # First dense layer
    nn.ReLU(inplace=True),     # Activation
    nn.Dropout(0.3),           # Regularization
    nn.Linear(256, 4)          # Output layer (4 classes)
)
```

### Training Strategy

1. Transfer Learning
   - Started with MobileNetV2 pre-trained on ImageNet
   - Fine-tuned on road damage dataset
   - Leveraged learned feature representations

2. Data Preprocessing
   - Image resizing to 300x300 pixels
   - Training augmentation:
     - Random horizontal flip (50% probability)
     - Random rotation (±10 degrees)
     - Color jitter (brightness ±20%, contrast ±20%)
   - Normalization using ImageNet statistics:
     - Mean: [0.485, 0.456, 0.406] (RGB channels)
     - Std: [0.229, 0.224, 0.225] (RGB channels)
   - Validation/test: Resize and normalize only (no augmentation)

3. Training Configuration
   - Loss function: CrossEntropyLoss
   - Optimizer: Adam with weight decay (1e-4)
   - Learning rate: 
     - Stage 1: 1e-3 (classifier head only)
     - Stage 2: 1e-4 (full model fine-tuning)
   - Batch size: 64
   - Image size: 300x300 pixels
   - Two-stage training approach
   - Mixed precision training (AMP) for faster computation
   - Early stopping with patience of 4 epochs

4. Regularization Techniques
   - Dropout (p=0.3) to prevent overfitting
   - Data augmentation for better generalization
   - Early stopping based on validation performance
   - Weight decay (L2 regularization)
   - Balanced sampling using WeightedRandomSampler

5. Two-Stage Training Approach
   - Stage 1 (15 epochs max):
     - Freeze MobileNetV2 backbone (features)
     - Train only the classifier head
     - Higher learning rate (1e-3)
     - Quickly adapts new head to road damage task
   - Stage 2 (25 epochs max):
     - Unfreeze entire model
     - Fine-tune all layers
     - Lower learning rate (1e-4)
     - Refines feature extraction for road-specific patterns
   - Early stopping applied in both stages (patience=4)

6. Performance Optimization
   - Mixed precision training (FP16) using PyTorch AMP
   - Persistent data workers to reduce loading overhead
   - Prefetching (factor=2) for faster batch preparation
   - Pin memory for faster GPU transfers
   - Gradient accumulation optimization

### Inference Pipeline

```
Input Image (any size)
    ↓
Resize to 300x300
    ↓
Convert to Tensor
    ↓
Normalize (ImageNet stats)
    ↓
Model Forward Pass
    ↓
Softmax Activation
    ↓
Class Probabilities (4 values)
    ↓
Safety Override Logic
    ↓
Final Prediction + Confidence
```

### Safety Override System

Critical damage types are prioritized using confidence thresholds:

```python
if pothole_probability >= 0.20:
    prediction = "Pothole"
    override_flag = True
elif alligator_crack_probability >= 0.30:
    prediction = "Alligator Crack"
    override_flag = True
else:
    prediction = highest_probability_class
    override_flag = False
```

This ensures that dangerous road conditions are never missed, even if they're not the highest probability prediction.

### Model Performance

- Overall Accuracy: ~83% (Stage 2 final)
- Stage 1 Accuracy: ~80% (classifier head only)
- Stage 2 Accuracy: ~83% (full fine-tuning)
- Device: CUDA-enabled (NVIDIA RTX 3050 or Tesla P100)
- Inference Speed: ~0.1-0.5 seconds per image (GPU)
- Model Size: ~9.2 MB (MobileNetV2 optimized)
- Training time: ~2-3 hours total (both stages on GPU)

Per-Class Performance:
- Pothole: High recall (prioritized by safety override)
- Alligator Crack: High recall (prioritized by safety override)
- Transverse Crack: Balanced precision/recall
- Longitudinal Crack: Balanced precision/recall

Note: Actual accuracy may vary depending on the specific dataset split and training run.

---

## 📊 Model Performance

### Training Metrics
- Best Validation Accuracy: ~83%
- Training performed with early stopping (patience=4)
- Best models automatically saved during training

### Training Characteristics
- Batch size: 64
- Image size: 300x300
- GPU memory usage: ~2-3 GB (RTX 3050)
- Training epochs: 15 (Stage 1) + 25 (Stage 2) max
- Actual epochs: May stop early due to early stopping

### Confusion Matrix Insights
- High true positive rate for critical classes (Pothole, Alligator Crack)
- Minimal false negatives for safety-critical categories
- Some confusion between crack types (expected due to visual similarity)
- Safety override system compensates for potential misclassifications

### Hardware Performance
- GPU (RTX 3050 / Tesla P100): ~0.1-0.3 seconds per image
- CPU (Fallback): ~1-3 seconds per image
- Batch Processing: Linear scaling with image count
- Mixed precision training reduces memory usage by ~40%

---

## 🙏 Acknowledgments

- Dataset: RDD-2022 (Road Damage Detection Dataset 2022) from Kaggle
- Pre-trained Model: MobileNetV2 from torchvision (ImageNet weights)
- Framework: Streamlit team
- Deep Learning Framework: PyTorch team

---

## 📧 Contact

For questions, suggestions, or collaboration:

- Nikola: [nrigo23@epoka.edu.al]
- Arjan: [armuka23@epoka.edu.al]
