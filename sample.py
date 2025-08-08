import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt
#1.Load your sales data
df=pd.read_csv("Train.csv")
print(df.head())
#rename order_date col to ds
#2.prepare data for prophet model
df['ds']=pd.to_datetime(df['order_date'])
#rename units_sold col to y
df['y']=df['units_sold']
df=df[['ds','y']] #keep required cols for ip
print(df.head())
#3.initialize and fit the model
model=Prophet()
model.fit(df)
#4.forecast for 30 future days
future=model.make_future_dataframe(periods=90)
forecast=model.predict(future)
#plot the forecast
model.plot(forecast)
plt.title("sales forecast")
#plt.show()
#model.plot_components(forecast)
plt.show()
