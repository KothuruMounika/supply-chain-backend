from fastapi import FastAPI,File,UploadFile
from fastapi.responses import JSONResponse
import pandas as pd
from prophet import Prophet
from fastapi.middleware.cors import CORSMiddleware
import io
app=FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]


)
@app.post("/forecast")
async def forecast_sales(file:UploadFile=File(...)):
    try:
        contents=await file.read()
        df=pd.read_csv(io.StringIO(contents.decode('utf-8')))#converts file(object) into string
        if 'order_date' not in df.columns or 'units_sold' not in df.columns:
            return JSONResponse(status_code=400,content={"error":"csv doesn't consists of cols"})
    except Exception as e:
        return JSONResponse(status_code=500,content={"error":str(e)})
    #prepare data
    df['ds']=pd.to_datetime(df['order_date'])
    df['y']=df['units_sold']
    df=df[['ds','y']]
    #prepare model
    model=Prophet()
    model.fit(df)
    #forecast model
    future=model.make_future_dataframe(periods=90)
    forecast=model.predict(future)
    #fetch text based result
    forecast_res=forecast[['ds','yhat','yhat_lower','yhat_upper']].tail(90)#yhat=average
    result=forecast_res.to_dict(orient='records')
    return {"forecast":result}


