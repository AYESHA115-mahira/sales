from fastapi import FastAPI
from pymongo import MongoClient
from prophet import Prophet
import pandas as pd
import json
from transformers import pipeline
from fastapi.responses import JSONResponse

# MongoDB Connection
client = MongoClient("mongodb://localhost:27017/")
database = client["supply_chain_db"]
collection = database["sales_data"]

sentiment_analyzer=pipeline("sentiment-analysis")

# FastAPI App
app = FastAPI()


@app.get("/forecast/{product_id}")
def forecast(product_id: str):
    data = list(collection.find({"product_id": product_id}))
    if not data:
        return {"error": "Product ID not found"}

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])
    df_prf = df[["date", "sales_quantity"]].rename(columns={"date": "ds", "sales_quantity": "y"})

    model = Prophet()
    model.fit(df_prf)

    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)

    result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(30)
    return JSONResponse(content=json.loads(result.to_json(orient="records", date_format="iso")))


@app.get("/inventory/{product_id}")
def inventory(product_id: str):
    data = list(collection.find({"product_id": product_id}))
    if not data:
        return {"error": "Product ID not found"}

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])
    df_prf = df[["date", "sales_quantity"]].rename(columns={"date": "ds", "sales_quantity": "y"})

    model = Prophet()
    model.fit(df_prf)

    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)

    lead_days = 5
    next_30d = forecast.tail(30)
    safety_stock = next_30d["yhat"].std() * 1.65
    avg_daily = next_30d["yhat"].mean()
    cur_qua = df.iloc[-1]["inventory_level"]

    rsp = (avg_daily * lead_days) + safety_stock
    needed_qua = rsp - cur_qua
    reorder_qua = max(0, needed_qua)

    return {
        "Product Id": str(product_id),
        "Current Quantity": float(cur_qua),
        "Daily Avg": float(avg_daily),
        "Reorder Quantity": float(reorder_qua)
    }

@app.post("/analysis")
def analysis(text:str):
    result=sentiment_analyzer(text)
    label=result[0]['label']
    if label=="POSITIVE":
        fd="The stock demand is achieved"
    elif label=="NEGATIVE":
        fd="The stock is insufficient"
    else:
        fd="Keep monitoring"

    return{
        "text":text,
        "Sentiment":label,
        "Statement":fd
    }