# marks prediction wala chhota project
# model train karke FastAPI se API banayi hai, MLflow mein result record hota hai
# Docker ke liye alag Dockerfile hai
import mlflow
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# pehle model train karo aur MLflow mein record karo
np.random.seed(42)
hours = np.random.uniform(1, 10, 200)
attendance = np.random.uniform(40, 100, 200)
X = np.column_stack([hours, attendance])
y = 3 * hours + 0.3 * attendance + 20 + np.random.normal(0, 3, 200)
y = np.clip(y, 0, 100)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

mlflow.set_experiment("marks-api")
with mlflow.start_run(run_name="random-forest-200"):
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    mae = mean_absolute_error(y_test, model.predict(X_test))
    mlflow.log_param("n_estimators", 200)
    mlflow.log_metric("mae", mae)
    print(f"Model train ho gaya, MAE: {mae:.2f} (MLflow mein record)")

# ab FastAPI wali API
app = FastAPI(title="Haseeb Marks Prediction API")

class Student(BaseModel):
    study_hours: float
    attendance: float

@app.get("/")
def home():
    return {"message": "Marks Prediction API chal rahi hai", "model_mae": round(mae, 2)}

@app.post("/predict")
def predict(student: Student):
    data = np.array([[student.study_hours, student.attendance]])
    marks = float(model.predict(data)[0])
    marks = max(0, min(100, marks))
    return {
        "predicted_marks": round(marks, 1),
        "result": "Pass" if marks >= 50 else "Fail",
    }
