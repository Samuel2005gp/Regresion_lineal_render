from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel

app = FastAPI(title="Modelo de Regresión Lineal")

# 📦 Cargar modelo una sola vez
model = joblib.load("models/modelo_regresion.pkl")


# 📥 Esquema de entrada (importante)
class InputData(BaseModel):
    horas_estudio: float


@app.get("/")
def home():
    return {"mensaje": "API funcionando correctamente"}


@app.post("/predict")
def predict(data: InputData):
    horas = np.array([[data.horas_estudio]])
    pred = model.predict(horas)

    return {
        "horas_estudio": data.horas_estudio,
        "calificacion_predicha": float(pred[0])
    }