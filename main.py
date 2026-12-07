import requests
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# جلب بيانات البيتكوين التاريخية
def get_bitcoin_data():
    url = "https://api.binance.com/api/v3/klines"

    params = {
        "symbol": "BTCUSDT",
        "interval": "1h",
        "limit": 1000
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()

    data = response.json()

    df = pd.DataFrame(data, columns=[
        "time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "buy_volume", "buy_quote", "ignore"
    ])

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)

    return df


# حساب المؤشرات
def calculate_indicators(df):
    df = df.copy()

    delta = df["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))

    df["EMA20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["close"].ewm(span=50, adjust=False).mean()

    df["MACD"] = (
        df["close"].ewm(span=12, adjust=False).mean()
        - df["close"].ewm(span=26, adjust=False).mean()
    )

    df["MACD_SIGNAL"] = df["MACD"].ewm(
        span=9, adjust=False
    ).mean()

    df["RETURN"] = df["close"].pct_change()

    df["VOLATILITY"] = df["RETURN"].rolling(20).std()

    return df


# إعداد بيانات التعلم
def prepare_learning_data(df):
    df = df.copy()

    # هل ارتفع السعر بعد 3 ساعات؟
    future_return = df["close"].shift(-3) / df["close"] - 1

    df["TARGET"] = (future_return > 0).astype(int)

    features = [
        "RSI",
        "EMA20",
        "EMA50",
        "MACD",
        "MACD_SIGNAL",
        "RETURN",
        "VOLATILITY",
        "volume"
    ]

    df = df.dropna().copy()

    # حذف آخر 3 شموع لعدم اكتمال بيانات المستقبل
    df = df.iloc[:-3]

    return df, features


# تدريب النموذج واختباره
def train_and_test(df, features):

    split = int(len(df) * 0.70)

    train = df.iloc[:split]
    test = df.iloc[split:]

    X_train = train[features]
    y_train = train["TARGET"]

    X_test = test[features]
    y_test = test["TARGET"]

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=5,
        min_samples_leaf=10,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n===== MACHINE LEARNING =====")
    print("Training samples:", len(train))
    print("Testing samples:", len(test))
    print("Test accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\nFeature importance:")

    importance = pd.Series(
        model.feature_importances_,
        index=features
    ).sort_values(ascending=False)

    print(importance)

    # تحليل آخر بيانات متاحة
    latest = df.iloc[[-1]][features]

    probability = model.predict_proba(latest)[0]

    print("\n===== EDUCATIONAL ANALYSIS =====")
    print("Bitcoin price:", df.iloc[-1]["close"])
    print("RSI:", round(df.iloc[-1]["RSI"], 2))
    print("Probability of upward movement:",
          round(probability[1] * 100, 2), "%")

    print("This is an experimental model, not a trading instruction.")
    print("No real trades are executed.")
    print("===============================")


def main():

    print("Loading historical Bitcoin data...")

    df = get_bitcoin_data()

    df = calculate_indicators(df)

    df, features = prepare_learning_data(df)

    train_and_test(df, features)


if __name__ == "__main__":
    main()
