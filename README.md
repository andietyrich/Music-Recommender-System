# Music Recommender System

## Project Overview
Content-based music recommendation system using audio feature analysis and neural networks for genre classification.

## Technologies Used
- Python
- Librosa (audio processing)
- Scikit-learn
- TensorFlow/Keras
- Pandas, NumPy
- Matplotlib, Seaborn

## Project Components

### 1. Music Genre Classification
- **Dataset**: GTZAN Music Genre Dataset
- **Features**: Audio features extracted using Librosa
  - MFCC (Mel-Frequency Cepstral Coefficients)
  - Spectral features
  - Chroma features
  - Tempo (BPM)

- **Genres** (10 classes):
  - Blues, Classical, Country, Disco, Hip-hop
  - Jazz, Metal, Pop, Reggae, Rock

### 2. Neural Network Models
Multiple architectures tested:
- **Model 1**: Simple 3-layer network
- **Model 2**: 4-layer with Dropout (0.2)
- **Model 3**: 4-layer with SGD optimizer (Best: 73.5% accuracy)
- **Model 4**: 5-layer deep network with RMSprop

### 3. Recommendation System
- **Method**: Content-Based Filtering using Cosine Similarity
- Feature extraction from trained neural network
- Similarity matrix computation
- Returns top-5 similar songs

## Key Features
- Audio signal visualization (waveforms, spectrograms)
- Feature correlation analysis
- PCA for dimensionality reduction
- Data normalization and standardization
- Multiple optimizer comparison (Adam, SGD, RMSprop)

## Results
- Best Classification Accuracy: 73.53% (Model 3)
- Successful recommendation generation based on audio features
- Visual analysis of genre characteristics

## Files
- `Recommender-System.ipynb` - Basic recommender system
- `Music-Classification-NN.ipynb` - Complete neural network implementation
- `Audio-Classification-XGBoost.ipynb` - XGBoost classifier (92% accuracy)

## Dataset Split
- Training: 70% (700 samples)
- Validation: 20% (198 samples)
- Testing: 10% (102 samples)
