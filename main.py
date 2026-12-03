main.py
import requests
import pandas as pd
import time

def get_bitcoin_data():
    url = "https://api.binance.com/api/v3/klines"
    params = {
        "symbol": "BTCUSDT",
        "interval": "1h",
        "limit": 100
    }
    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()
    data = response.json()

    df = pd.DataFrame(data)
    df["close"] = df[4].astype(float)
    return df

def calculate_indicators(df):
    delta = df["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    df["RSI"] = 100 - (100 / (1 + rs))

    df["EMA20"] = df["close"].ewm(span=20).mean()
    df["EMA50"] = df["close"].ewm(span=50).mean()

    return df

def analyze(df):
    last = df.iloc[-1]

    if last["RSI"] < 30 and last["EMA20"] > last["EMA50"]:
        return "إشارة شراء تجريبية"

    if last["RSI"] > 70 and last["EMA20"] < last["EMA50"]:
        return "إشارة بيع تجريبية"

    return "انتظار"

def main():
    df = get_bitcoin_data()
    df = calculate_indicators(df)

    last = df.iloc[-1]

    print("===== AI TRADING MONITOR =====")
    print("Bitcoin:", last["close"], "USDT")
    print("RSI:", round(last["RSI"], 2))
    print("EMA20:", round(last["EMA20"], 2))
    print("EMA50:", round(last["EMA50"], 2))
    print("Signal:", analyze(df))
    print("==============================")

if __name__ == "__main__":
    main()
