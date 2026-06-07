================================================================
MOODIFY — PHYSIOLOGICAL MUSIC RECOMMENDER
Applied Machine Learning for Business — Albert School
June 2026
================================================================

"En 2026, l'intelligence emotionnelle des plateformes de 
streaming ne sera plus optionnelle — elle sera attendue."

================================================================
PROJECT OVERVIEW
================================================================

Moodify is a machine learning project that recommends music 
based on your real-time physiological state — not your 
listening history.

Streaming platforms like Spotify ignore how you feel right now.
Moodify reads Apple Watch data (heart rate, HRV, stress level)
and recommends music that matches your current state.

Pipeline:
Apple Watch (HR, RMSSD, HRV) -> ML Model -> Mood -> Top 10 Songs

================================================================
TEAM
================================================================

Sherley   — ML Pipeline & Feature Engineering
Iliane    — EDA & Visualisations
Anaelle   — Interpretability & SHAP
Diana     — Dimensionality Reduction & Streamlit App

================================================================
NOTE ON DATASETS
================================================================

The full datasets are available on Kaggle (links below).
The files in this repo are representative samples of 1500 rows
each — sufficient to reproduce the full pipeline.

Full datasets :

- Moodify (277,938 rows) :
  https://www.kaggle.com/datasets/abdullahorzan/moodify-dataset

- HRV SWELL (369,289 rows) :
  https://www.kaggle.com/datasets/qiriro/swell-heart-rate-variability-hrv

================================================================
DATASETS
================================================================

1. hrv_sample.csv (sample — 1500 rows)
   Full dataset : 369,289 physiological measurements
   Features : HR, MEAN_RR, RMSSD, SDRR, LF_HF, pNN50, sampen
   Target : no stress / interruption / time pressure
   Source : Kaggle — HRV SWELL Dataset

2. moodify_sample.csv (sample — 1500 rows)
   Full dataset : 277,938 Spotify tracks with audio features
   Features : danceability, energy, valence, tempo, acousticness,
              instrumentalness, liveness, loudness, speechiness
   Labels : 0=Sad / 1=Happy / 2=Energetic / 3=Calm
   Source : Kaggle — Moodify Dataset

================================================================
MOOD MAPPING — Russell (1980) Circumplex Model
================================================================

Condition         HR / RMSSD        Mood
-------------------------------------------------
no stress         HR >= 90          Energetic
no stress         70 <= HR < 90     Happy
no stress         HR < 70           Calm
interruption      —                 Calm
time pressure     RMSSD < 12        Sad
time pressure     RMSSD >= 12       Calm

================================================================
ML PIPELINE
================================================================

Step 1 — Feature Engineering
   - Engineered mood_target from HRV data
   - 3 synthetic features: hour_of_day, activity_level, declared_genre
   - Dataset: 16 features x 369,289 observations
   - Split: 60% Train / 20% Validation / 20% Test (stratified)

Step 2 — Models Compared

   Rank  Model                F1 Macro   Time
   1     Random Forest        0.9996     22.4s
   2     LightGBM             0.9990      4.1s
   3     XGBoost              0.9986      4.0s
   4     AdaBoost             0.684      33.1s
   5     Logistic Regression  0.629      21.4s

   NOTE ON DATA LEAKAGE:
   RF/LightGBM/XGBoost reach F1=1.0 because mood_target was
   deterministically engineered from the same HRV features
   given to the model. AdaBoost (0.684) and Logistic Regression
   (0.629) reflect honest performance. In production, labels
   would come from real user feedback (like/dislike, skip rate).

Step 3 — Interpretability
   - Decision Tree (depth=3): readable business rules
   - MDI vs Permutation Importance
   - HR and RMSSD are the dominant features

Step 4 — SHAP
   - TreeExplainer on Random Forest
   - Waterfall plots for 3 user profiles
   - Beeswarm global view

Step 5 — Dimensionality Reduction
   - PCA: 32.6% variance explained
   - UMAP: distinct clusters for all 4 moods
   - t-SNE: micro-clusters comparison

Step 6 — Recommendation Function
   predict_and_recommend(hr, rmssd, activity, genre, top_n=10)
   -> Returns: predicted mood + confidence + top 10 songs

================================================================
STREAMLIT DEMO APP
================================================================

Run the app locally:
   pip install streamlit spotipy
   streamlit run app.py

Features:
   - Apple Watch data simulator (HR, RMSSD sliders)
   - Real-time mood prediction with confidence score
   - Top 10 playlist with Spotify album covers
   - "See Why" view with biometrics details

================================================================
REPOSITORY STRUCTURE
================================================================

moodify/
├── moodify_notebook.ipynb       Main ML notebook (9 steps)
├── app.py                       Streamlit demo app
├── best_model.pkl               Trained Random Forest
├── label_encoder.pkl            Label encoder
├── feature_cols.pkl             Feature columns
├── moodify_sample.csv           Moodify dataset sample (1500 rows)
├── hrv_sample.csv               HRV SWELL dataset sample (1500 rows)
└── README.txt

================================================================
V2 PERSPECTIVES
================================================================

- 50/50 familiar/discovery via Spotify listening history
- Auto-create Spotify playlist named "Moodify — Calm — 20h"
- Real-time Apple Watch via HealthKit streaming
- Activity detection: run, yoga, HIIT -> auto-adjust tempo
- Micro-expressions via front camera (Affectiva)
- CoreML on-device inference < 10ms, no internet required
- A/B test KPI: -20% skip rate vs standard Spotify
- RGPD: HRV = health data -> explicit consent required

================================================================
REFERENCES
================================================================

- Russell, J. A. (1980). A circumplex model of affect.
  Journal of Personality and Social Psychology
- HRV SWELL Dataset — Kaggle
- Moodify Dataset — Kaggle
- Affectiva — Emotion AI
- Apple HealthKit Documentation

================================================================
