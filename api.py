import os
from functools import lru_cache
import joblib
import pandas as pd
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from train import FEATURES
app=FastAPI(title="Customer Churn Baseline")
class Customer(BaseModel):
    tenure_months: int=Field(ge=0,le=600)
    monthly_spend: float=Field(ge=0,le=100000)
    support_tickets: int=Field(ge=0,le=10000)
    plan: str=Field(min_length=1,max_length=100)
@lru_cache(maxsize=1)
def model():
    try: return joblib.load(os.getenv("MODEL_PATH","model.joblib"))
    except FileNotFoundError: raise HTTPException(503,"Train the model first")
@app.post("/predict")
def predict(customer:Customer):
    frame=pd.DataFrame([customer.model_dump()],columns=FEATURES)
    probability=float(model().predict_proba(frame)[0,1])
    return {"churn_probability":probability,"prediction":int(probability>=.5)}
