# Facial Emotion Detection

Real-time webcam emotion recognition using a CNN trained on FER-2013. Classifies 7 emotions at ~30 FPS with a Flask web interface.

## Emotions detected
Angry · Disgust · Fear · Happy · Neutral · Sad · Surprise

## Performance
| Metric | Score |
|---|---|
| Test Accuracy | 66.2% |
| Macro F1 | 0.63 |
| Weighted F1 | 0.66 |

## Project structure
```
facial-emotion-detection/
├── data/                    ← place fer2013.csv here (download from Kaggle)
├── models/                  ← .h5 weights saved here after training
├── logs/                    ← training CSV log + confusion matrix plots
├── app/
│   ├── app.py               ← Flask server (MJPEG stream + /predict API)
│   └── templates/
│       └── index.html       ← frontend UI
├── model.py                 ← CNN architecture (4 conv blocks)
├── train.py                 ← full training pipeline
├── evaluate.py              ← metrics, F1, confusion matrix
└── requirements.txt
```

## Setup & run

### 1. Download the dataset
Go to [FER-2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013), download `fer2013.csv`, and place it in the `data/` folder.

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the model
```bash
python train.py
```
This saves `models/emotion_cnn_best.h5` and `models/emotion_cnn.h5`.

### 5. Evaluate
```bash
python evaluate.py
```
Prints classification report and saves confusion matrix to `logs/`.

### 6. Run the Flask web app
```bash
cd app
python app.py
```
Open [http://localhost:5000](http://localhost:5000) in your browser.

## Architecture
- 4× Conv2D blocks (32→64→128→256 filters) with BatchNorm + MaxPool + Dropout
- Dense head: 512 → 256 → 7 (softmax)
- L2 regularisation + class weights for imbalanced classes
- Adam optimizer, ReduceLROnPlateau, EarlyStopping

## Dataset
FER-2013 — 35,887 grayscale 48×48 face images, 7 emotion classes.  
Available at: https://www.kaggle.com/datasets/msambare/fer2013
