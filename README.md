# Marks Prediction API

Hi, I am Haseeb Rasool. I am a BS Robotics and Artificial Intelligence
student at University of Lahore. I made this small project to learn how
a machine learning model is used in a real API.

The idea is simple. Student gives study hours and attendance, and the
model predicts marks and tells Pass or Fail.

## How it works

- First I made data of 200 students myself (synthetic data, not real
  students). Study hours and attendance are inputs, marks are output.
- I trained a Random Forest model with scikit-learn.
- MLflow records the experiment, like number of trees and MAE, so I
  can check later which run was better.
- FastAPI makes the API. There is a `/predict` endpoint for prediction.
- Dockerfile is also there, so the app can run in Docker.

## My result

- Model: Random Forest, 200 trees
- MAE: 2.97 marks

This result is on my own synthetic data, so it is only for learning.
Real student data will give different result.

## How to run

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000/docs and test the API from there.

## Example

Request:

```json
POST /predict
{"study_hours": 6, "attendance": 80}
```

Response:

```json
{"predicted_marks": 62.8, "result": "Pass"}
```

## Run with Docker

```bash
docker build -t marks-api .
docker run -p 8000:8000 marks-api
```

## What I learned

- Training a model is one part, giving it to users through an API is
  another part. FastAPI made this easy.
- MLflow is useful to remember old experiments and their results.
- Docker packs the app with everything it needs.

## Tech I used

Python, scikit-learn, FastAPI, MLflow, Docker, NumPy
