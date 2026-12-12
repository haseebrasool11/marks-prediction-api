# Marks Prediction API

A complete AI project by **Haseeb Rasool** — BS Robotics & AI student at the University of Lahore.

This project combines three tools in one application:

- **Scikit-learn + MLflow** — a Random Forest model is trained to predict student marks from study hours and attendance, and the experiment (parameters and MAE) is recorded with MLflow.
- **FastAPI** — the trained model is served as a REST API with a `/predict` endpoint.
- **Docker** — the whole app is containerised so it runs anywhere.

## Model performance

- Model: Random Forest (200 trees)
- MAE: 2.97 marks

## Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000/docs to test the API.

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

## Tech stack

Python · Scikit-learn · FastAPI · MLflow · Docker · NumPy
