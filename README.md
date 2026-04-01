# TruthScope — Intelligent Fake News Detection System
## TF-IDF Text Vectorization + Optimized ML Ensemble

---

## Project Overview

TruthScope is a full-stack machine learning application that detects fake news using **TF-IDF (Term Frequency–Inverse Document Frequency)** vectorization combined with an ensemble of **5 optimized classifiers**.

---

## ML Architecture

### Text Preprocessing Pipeline
```
Raw Text → Lowercasing → URL Removal → Punctuation Strip → Whitespace Norm → TF-IDF Vectorization
```

### TF-IDF Configuration
| Parameter         | Value              |
|-------------------|--------------------|
| ngram_range       | (1, 2) — unigrams + bigrams |
| max_features      | 5,000              |
| sublinear_tf      | True (log scaling) |
| stop_words        | English            |
| normalization     | L2                 |

### TF-IDF Formula
```
TF-IDF(t, d, D) = TF(t, d) × IDF(t, D)
IDF(t, D) = log(N / |{d ∈ D : t ∈ d}|) + 1
Sublinear TF = 1 + log(TF)  [when TF > 0]
```

### Classifiers

| Model                  | Type           | Key Hyperparameters          |
|------------------------|----------------|------------------------------|
| Logistic Regression    | Linear         | C=1.0, max_iter=1000, L2 reg |
| Passive Aggressive     | Online Linear  | max_iter=1000, C=1.0         |
| LinearSVC              | SVM            | max_iter=2000, hinge loss    |
| Random Forest          | Tree Ensemble  | n_estimators=100, bagging    |
| Gradient Boosting      | Boosting       | n_estimators=100, log-loss   |

### Ensemble Strategy
```
Final verdict = FAKE  if  Σ(fake_votes) > n_models / 2
Final confidence = mean(model_confidences)
```

---

## Project Structure

```
fakenews/
├── backend/
│   ├── app.py              # Flask REST API
│   └── requirements.txt    # Python dependencies
└── frontend/
    └── index.html          # Complete SPA (self-contained, runs without server)
```

---

## Quick Start

### Frontend (Standalone — no server needed)
```bash
open frontend/index.html
# or
python -m http.server 8080  # then visit http://localhost:8080/frontend
```

### Backend API
```bash
cd backend
pip install -r requirements.txt
python app.py
# API runs at http://localhost:5000
```

### API Endpoints

| Method | Endpoint       | Description                          |
|--------|----------------|--------------------------------------|
| GET    | /api/health    | Server health + model list           |
| GET    | /api/metrics   | Per-model accuracy, precision, etc.  |
| POST   | /api/analyze   | Analyze a news article               |

#### POST /api/analyze
**Request:**
```json
{ "text": "BREAKING: Scientists admit 5G towers are mind control devices!" }
```

**Response:**
```json
{
  "ensemble": {
    "prediction": "FAKE",
    "confidence": 94.2,
    "fake_votes": 5,
    "total_votes": 5
  },
  "models": {
    "Logistic Regression": { "prediction": "FAKE", "confidence": 97.1, "inference_ms": 0.82 },
    "Passive Aggressive":  { "prediction": "FAKE", "confidence": null,  "inference_ms": 0.11 },
    "LinearSVC":           { "prediction": "FAKE", "confidence": null,  "inference_ms": 0.09 },
    "Random Forest":       { "prediction": "FAKE", "confidence": 91.0,  "inference_ms": 18.4 },
    "Gradient Boosting":   { "prediction": "FAKE", "confidence": 88.7,  "inference_ms": 12.1 }
  },
  "features": {
    "word_count": 12,
    "sensationalism_score": 60,
    "credibility_score": 20,
    "caps_ratio": 18.5,
    "exclamation_count": 1,
    "sensational_words": ["breaking", "admit"]
  }
}
```

---

## Feature Engineering

In addition to TF-IDF vectors, the system computes interpretable text features:

| Feature               | Description                                         |
|-----------------------|-----------------------------------------------------|
| sensationalism_score  | Density of sensational buzzwords (%)                |
| credibility_score     | Presence of factual/academic language (%)           |
| caps_ratio            | Proportion of uppercase characters (%)             |
| exclamation_count     | Number of exclamation marks                         |
| sensational_words     | List of detected sensational/conspiratorial terms   |

---

## Dataset

Training data: 80 samples (40 real, 40 fake)
- Real news: factual, sourced from science/economics/geopolitics domains
- Fake news: conspiracy theories, misinformation, sensationalist hoaxes

---

## Tech Stack

**Backend:** Python · Flask · scikit-learn · NumPy  
**Frontend:** Vanilla JS · TF-IDF implemented in-browser · CSS animations  
**ML:** TF-IDF Vectorization · LR · PA · SVM · RF · GB · Ensemble Voting  
