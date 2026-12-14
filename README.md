# EmotiVision: AI-Based Emotion Recognition and Video Creator

EmotiVision is a web app that takes a story or script, detects the emotion in each scene using an NLP model, and turns it into an short video.

## Features
- Script analysis with an NLP pipeline (preprocessing, stop word removal, GloVe embeddings)
- Emotion detection using a BiLSTM model with a softmax output layer (16 GoEmotions classes)
- Scene-wise emotion confidence shown on the website (Emotion Lab page)
- Video generation using FFmpeg from a shared JSON scene plan
- SQLite database for projects and scenes

## Tech Stack
- Backend: Python, Flask
- Frontend: HTML, CSS, JavaScript
- Database: SQLite
- ML:TensorFlow/Keras (BiLSTM), GloVe 100d embeddings
- Video: FFmpeg

## Model Results
| Metric | Value |
|---|---|
| Test accuracy | 0.617 |
| Macro F1 | 0.524 |

## Setup
1. Clone the repo and install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Download GloVe 6B 100d embeddings (`glove.6B.100d.txt`) and keep it in the project folder.
3. Train the model:
   ```
   python train_emotion.py
   ```
4. Run the app:
   ```
   python app.py
   ```

## Status
Work in progress. Planned: image-to-text analysis, login / My Projects, real images and voice, reel-style video format.