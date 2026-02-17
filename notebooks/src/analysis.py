# ---------------------------------------------
# STOCK MARKET ANALYSIS & PRICE FORECASTING
# ---------------------------------------------

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

sns.set(style="whitegrid")

# -----------------------------
# 1. DATA ACQUISITION
# -----------------------------
ticker = "AAPL"
start = "2015-01-01"
end = "2025-01-01"

df = yf.download(ticker, start=start, end=end)
df = df[["Close"]].dropna()

print(df.head())

# -----------------------------
# 2. EXPLORATORY ANALYSIS
# -----------------------------

# Closing price
plt.figure(figsize=(12,5))
plt.plot(df["Close"], label="Close Price")
plt.title(f"{ticker} Closing Price")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.show()

# Moving averages
df["MA50"] = df["Close"].rolling(50).mean()
df["MA200"] = df["Close"].rolling(200).mean()

plt.figure(figsize=(12,5))
plt.plot(df["Close"], label="Close", alpha=0.7)
plt.plot(df["MA50"], label="50-day MA")
plt.plot(df["MA200"], label="200-day MA")
plt.title(f"{ticker} Moving Averages")
plt.legend()
plt.show()

# Daily returns
df["Returns"] = df["Close"].pct_change()

plt.figure(figsize=(12,4))
df["Returns"].plot()
plt.title(f"{ticker} Daily Returns")
plt.show()

print(df["Returns"].describe())

# -----------------------------
# 3. TIME SERIES MODELING
# -----------------------------
ts = np.log(df["Close"]).dropna()

# ACF & PACF
fig, ax = plt.subplots(1,2, figsize=(14,4))
plot_acf(ts.diff().dropna(), ax=ax[0], lags=30)
plot_pacf(ts.diff().dropna(), ax=ax[1], lags=30)
ax[0].set_title("ACF")
ax[1].set_title("PACF")
plt.show()

# Train-test split
train_size = int(len(ts) * 0.9)
train, test = ts[:train_size], ts[train_size:]

# ARIMA model
model = ARIMA(train, order=(1,1,1))
fit = model.fit()
print(fit.summary())

# Forecast
n_test = len(test)
n_future = 30
steps = n_test + n_future

forecast = fit.get_forecast(steps=steps)
mean = forecast.predicted_mean
ci = forecast.conf_int()

# Convert back to price
forecast_price = np.exp(mean)
lower = np.exp(ci["lower Close"])
upper = np.exp(ci["upper Close"])

# -----------------------------
# 4. VISUALIZATION OF FORECAST
# -----------------------------
plt.figure(figsize=(14,6))
plt.plot(df["Close"], label="Historical Price")

forecast_index = pd.date_range(start=df.index[train_size], periods=steps+1, freq="B")[1:]
plt.plot(forecast_index, forecast_price, label="Forecast", color="red")

plt.fill_between(forecast_index, lower, upper, color="pink", alpha=0.3)

plt.title(f"{ticker} Price Forecast (ARIMA)")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.show()

# -----------------------------
# 5. MODEL EVALUATION
# -----------------------------
actual = df["Close"].iloc[train_size:train_size+n_test]
pred = forecast_price.iloc[:n_test]

rmse = np.sqrt(np.mean((pred - actual)**2))
print(f"Test RMSE: {rmse:.2f} USD")
