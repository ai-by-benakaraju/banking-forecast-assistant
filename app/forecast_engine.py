# import pandas as pd
# import numpy as np
# import os, joblib
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from xgboost import XGBClassifier
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, Dense
# from tensorflow.keras.callbacks import EarlyStopping
# from tensorflow.keras.models import load_model

# os.makedirs("models", exist_ok=True)

# # ---------- Loan Default Model ----------
# def train_default_model():
#     df = pd.read_csv("data/loans.csv")
#     X = df[["age","income","loan_amount","tenure_months","emi_paid","balance"]]
#     y = df["defaulted"]
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#     model = XGBClassifier(
#         n_estimators=100, learning_rate=0.1, max_depth=5,
#         subsample=0.8, colsample_bytree=0.8, random_state=42
#     )
#     model.fit(X_train, y_train)
#     joblib.dump(model, "models/xgb_default.pkl")
#     print("✅ Loan Default model trained & saved.")
#     return model

# def predict_default(df):
#     model = joblib.load("models/xgb_default.pkl")
#     X = df[["age","income","loan_amount","tenure_months","emi_paid","balance"]]
#     df["default_probability"] = model.predict_proba(X)[:,1]
#     return df[["customer_id","default_probability"]]

# # ---------- Liquidity Forecast Model ----------
# # def train_liquidity_model():
# #     df = pd.read_csv("data/liquidity.csv")
# #     df["date"] = pd.to_datetime(df["date"])
# #     df = df.sort_values(["branch_id","date"])
# #     X, y = [], []
# #     seq_len = 7
# #     for branch in df.branch_id.unique():
# #         subset = df[df.branch_id==branch]["balance"].values
# #         for i in range(len(subset)-seq_len):
# #             X.append(subset[i:i+seq_len])
# #             y.append(subset[i+seq_len])
# #     X, y = np.array(X), np.array(y)
# #     X = np.expand_dims(X, axis=2)

# #     model = Sequential([
# #         LSTM(32, input_shape=(seq_len,1)),
# #         Dense(16, activation="relu"),
# #         Dense(1)
# #     ])
# #     model.compile(optimizer="adam", loss="mse")
# #     es = EarlyStopping(monitor="loss", patience=3)
# #     model.fit(X, y, epochs=10, batch_size=16, verbose=0, callbacks=[es])
# #     model.save("models/lstm_liquidity.h5")
# #     print("✅ Liquidity Forecast model trained & saved.")
# #     return model

# # def forecast_liquidity(branch_id):
# #     model = load_model("models/lstm_liquidity.h5")
# #     df = pd.read_csv("data/liquidity.csv")
# #     df["date"] = pd.to_datetime(df["date"])
# #     subset = df[df.branch_id==branch_id].sort_values("date")["balance"].values
# #     seq_len = 7
# #     last_seq = subset[-seq_len:]
# #     forecasts = []
# #     current = last_seq.copy()
# #     for _ in range(7):
# #         x_in = np.expand_dims(current.reshape((1,seq_len,1)), axis=0)
# #         pred = model.predict(x_in, verbose=0)[0][0]
# #         forecasts.append(pred)
# #         current = np.append(current[1:], pred)
# #     future_dates = pd.date_range(df.date.max()+pd.Timedelta(days=1), periods=7)
# #     return pd.DataFrame({"date":future_dates, "forecast_balance":forecasts})

# # ---------- Liquidity Forecast Model ----------
# def train_liquidity_model():
#     df = pd.read_csv("data/liquidity.csv")
#     df["date"] = pd.to_datetime(df["date"])
#     df = df.sort_values(["branch_id", "date"])
    
#     X, y = [], []
#     seq_len = 7
#     for branch in df.branch_id.unique():
#         subset = df[df.branch_id == branch]["balance"].values
#         for i in range(len(subset) - seq_len):
#             X.append(subset[i:i+seq_len])
#             y.append(subset[i+seq_len])
#     X, y = np.array(X), np.array(y)
#     X = np.expand_dims(X, axis=2)

#     model = Sequential([
#         LSTM(32, input_shape=(seq_len, 1)),
#         Dense(16, activation="relu"),
#         Dense(1)
#     ])
#     model.compile(optimizer="adam", loss="mse")
#     es = EarlyStopping(monitor="loss", patience=3)
#     model.fit(X, y, epochs=10, batch_size=16, verbose=0, callbacks=[es])

#     # ✅ Use modern Keras format instead of HDF5 (.h5)
#     # model.save("models/lstm_liquidity.keras")

#     model = load_model("models/lstm_liquidity.keras", compile=False)

#     print("✅ Liquidity Forecast model trained & saved.")
#     return model


# def forecast_liquidity(branch_id):
#     import tensorflow as tf

#     # ✅ Load safely in new Keras versions
#     try:
#         model = load_model("models/lstm_liquidity.keras", compile=False)
#     except Exception:
#         # fallback in case the old .h5 exists
#         model = load_model("models/lstm_liquidity.h5", compile=False)

#     df = pd.read_csv("data/liquidity.csv")
#     df["date"] = pd.to_datetime(df["date"])
#     subset = df[df.branch_id == branch_id].sort_values("date")["balance"].values
#     seq_len = 7
#     last_seq = subset[-seq_len:]
#     forecasts = []
#     current = last_seq.copy()

#     for _ in range(7):
#         x_in = np.expand_dims(current.reshape((1, seq_len, 1)), axis=0)
#         pred = model.predict(x_in, verbose=0)[0][0]
#         forecasts.append(pred)
#         current = np.append(current[1:], pred)

#     future_dates = pd.date_range(df.date.max() + pd.Timedelta(days=1), periods=7)
#     return pd.DataFrame({"date": future_dates, "forecast_balance": forecasts})


# if __name__ == "__main__":
#     if not os.path.exists("models/xgb_default.pkl"):
#         train_default_model()
#     if not os.path.exists("models/lstm_liquidity.h5"):
#         train_liquidity_model()



# import pandas as pd
# import numpy as np
# import os, joblib
# from sklearn.model_selection import train_test_split
# from xgboost import XGBClassifier
# from tensorflow.keras.models import Sequential, load_model
# from tensorflow.keras.layers import LSTM, Dense
# from tensorflow.keras.callbacks import EarlyStopping

# # Ensure model directory exists
# os.makedirs("models", exist_ok=True)

# # ==============================================================
# # ---------- Loan Default Model ----------
# # ==============================================================

# def train_default_model():
#     """Train and save the XGBoost model for loan default prediction."""
#     df = pd.read_csv("data/loans.csv")

#     X = df[["age", "income", "loan_amount", "tenure_months", "emi_paid", "balance"]]
#     y = df["defaulted"]

#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42
#     )

#     model = XGBClassifier(
#         n_estimators=100,
#         learning_rate=0.1,
#         max_depth=5,
#         subsample=0.8,
#         colsample_bytree=0.8,
#         random_state=42
#     )

#     model.fit(X_train, y_train)
#     joblib.dump(model, "models/xgb_default.pkl")
#     print("✅ Loan Default model trained & saved at models/xgb_default.pkl")
#     return model


# def predict_default(df):
#     """Predict default probabilities for given customers."""
#     model = joblib.load("models/xgb_default.pkl")
#     X = df[["age", "income", "loan_amount", "tenure_months", "emi_paid", "balance"]]
#     df["default_probability"] = model.predict_proba(X)[:, 1]
#     return df[["customer_id", "default_probability"]]

# # ==============================================================
# # ---------- Liquidity Forecast Model ----------
# # ==============================================================

# def train_liquidity_model():
#     """Train and save an LSTM model for liquidity forecasting."""
#     df = pd.read_csv("data/liquidity.csv")
#     df["date"] = pd.to_datetime(df["date"])
#     df = df.sort_values(["branch_id", "date"])
    
#     X, y = [], []
#     seq_len = 7

#     # Create sliding windows of liquidity sequences
#     for branch in df.branch_id.unique():
#         subset = df[df.branch_id == branch]["balance"].values
#         for i in range(len(subset) - seq_len):
#             X.append(subset[i:i + seq_len])
#             y.append(subset[i + seq_len])

#     X, y = np.array(X), np.array(y)
#     X = np.expand_dims(X, axis=2)

#     model = Sequential([
#         LSTM(32, input_shape=(seq_len, 1)),
#         Dense(16, activation="relu"),
#         Dense(1)
#     ])
#     model.compile(optimizer="adam", loss="mse")

#     es = EarlyStopping(monitor="loss", patience=3)
#     model.fit(X, y, epochs=10, batch_size=16, verbose=0, callbacks=[es])

#     # ✅ Save model in modern Keras format
#     model.save("models/lstm_liquidity.keras")

#     print("✅ Liquidity Forecast model trained & saved at models/lstm_liquidity.keras")
#     return model


# def forecast_liquidity(branch_id):
#     """Forecast the next 7 days of liquidity for a given branch."""
#     # Try loading modern Keras format first, fallback to legacy if needed
#     try:
#         model = load_model("models/lstm_liquidity.keras", compile=False)
#     except Exception:
#         model = load_model("models/lstm_liquidity.keras", compile=False)

#     df = pd.read_csv("data/liquidity.csv")
#     df["date"] = pd.to_datetime(df["date"])

#     subset = df[df.branch_id == branch_id].sort_values("date")["balance"].values
#     seq_len = 7
#     last_seq = subset[-seq_len:]
#     forecasts = []
#     current = last_seq.copy()

#     # Predict next 7 days iteratively
#     for _ in range(7):
#         x_in = current.reshape((1, seq_len, 1))
#         pred = model.predict(x_in, verbose=0)[0][0]
#         forecasts.append(pred)
#         current = np.append(current[1:], pred)

#     future_dates = pd.date_range(df.date.max() + pd.Timedelta(days=1), periods=7)
#     forecast_df = pd.DataFrame({
#         "date": future_dates,
#         "forecast_balance": forecasts
#     })
#     return forecast_df


# # ==============================================================
# # ---------- Main Entry Point ----------
# # ==============================================================

# if __name__ == "__main__":
#     # Train models if missing
#     if not os.path.exists("models/xgb_default.pkl"):
#         train_default_model()
#     else:
#         print("✅ Loan Default model already exists.")

#     if not os.path.exists("models/lstm_liquidity.keras"):
#         train_liquidity_model()
#     else:
#         print("✅ Liquidity Forecast model already exists.")








# import pandas as pd
# import numpy as np
# import os
# import joblib
# from sklearn.model_selection import train_test_split
# from xgboost import XGBClassifier
# from tensorflow.keras.models import Sequential, load_model
# from tensorflow.keras.layers import LSTM, Dense
# from tensorflow.keras.callbacks import EarlyStopping

# # ------------------ Setup ------------------
# MODEL_DIR = "models"
# os.makedirs(MODEL_DIR, exist_ok=True)

# XGB_PATH = os.path.join(MODEL_DIR, "xgb_default.pkl")
# LSTM_PATH = os.path.join(MODEL_DIR, "lstm_liquidity.keras")

# # ------------------ Loan Default Model ------------------
# def train_default_model():
#     """Train and save the XGBoost model for loan default prediction."""
#     print("[DEBUG] Training Loan Default model...")
#     df = pd.read_csv("data/loans.csv")
#     X = df[["age", "income", "loan_amount", "tenure_months", "emi_paid", "balance"]]
#     y = df["defaulted"]

#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42
#     )

#     model = XGBClassifier(
#         n_estimators=100,
#         learning_rate=0.1,
#         max_depth=5,
#         subsample=0.8,
#         colsample_bytree=0.8,
#         random_state=42
#     )

#     model.fit(X_train, y_train)
#     joblib.dump(model, XGB_PATH)
#     print(f"✅ Loan Default model trained & saved at {XGB_PATH}")
#     return model

# def predict_default(df):
#     """Predict default probabilities for given customers."""
#     if not os.path.exists(XGB_PATH):
#         print("[DEBUG] XGB model missing. Training now...")
#         train_default_model()
#     print("[DEBUG] Loading Loan Default model...")
#     model = joblib.load(XGB_PATH)
#     X = df[["age", "income", "loan_amount", "tenure_months", "emi_paid", "balance"]]
#     df["default_probability"] = model.predict_proba(X)[:, 1]
#     return df[["customer_id", "default_probability"]]

# # ------------------ Liquidity Forecast Model ------------------
# def train_liquidity_model():
#     """Train and save an LSTM model for liquidity forecasting."""
#     print("[DEBUG] Training Liquidity Forecast model...")
#     df = pd.read_csv("data/liquidity.csv")
#     df["date"] = pd.to_datetime(df["date"])
#     df = df.sort_values(["branch_id", "date"])
    
#     X, y = [], []
#     seq_len = 7

#     for branch in df.branch_id.unique():
#         subset = df[df.branch_id == branch]["balance"].values
#         for i in range(len(subset) - seq_len):
#             X.append(subset[i:i + seq_len])
#             y.append(subset[i + seq_len])

#     X, y = np.array(X), np.array(y)
#     X = np.expand_dims(X, axis=2)

#     model = Sequential([
#         LSTM(32, input_shape=(seq_len, 1)),
#         Dense(16, activation="relu"),
#         Dense(1)
#     ])
#     model.compile(optimizer="adam", loss="mse")

#     es = EarlyStopping(monitor="loss", patience=3)
#     model.fit(X, y, epochs=10, batch_size=16, verbose=1, callbacks=[es])

#     model.save(LSTM_PATH)
#     print(f"✅ Liquidity Forecast model trained & saved at {LSTM_PATH}")
#     return model

# def forecast_liquidity(branch_id):
#     """Forecast the next 7 days of liquidity for a given branch."""
#     # Load model with debug
#     if not os.path.exists(LSTM_PATH):
#         print("[DEBUG] LSTM model missing. Training now...")
#         train_liquidity_model()

#     print("[DEBUG] Loading Liquidity Forecast model...")
#     try:
#         model = load_model(LSTM_PATH, compile=False)
#     except Exception as e:
#         print(f"[ERROR] Failed to load LSTM model: {e}")
#         print("[DEBUG] Retraining LSTM model...")
#         model = train_liquidity_model()

#     df = pd.read_csv("data/liquidity.csv")
#     df["date"] = pd.to_datetime(df["date"])
#     subset = df[df.branch_id == branch_id].sort_values("date")["balance"].values

#     if len(subset) < 7:
#         raise ValueError(f"[ERROR] Not enough data to forecast for branch {branch_id}")

#     seq_len = 7
#     last_seq = subset[-seq_len:]
#     forecasts = []
#     current = last_seq.copy()

#     for _ in range(7):
#         x_in = current.reshape((1, seq_len, 1))
#         pred = model.predict(x_in, verbose=0)[0][0]
#         forecasts.append(pred)
#         current = np.append(current[1:], pred)

#     future_dates = pd.date_range(df.date.max() + pd.Timedelta(days=1), periods=7)
#     forecast_df = pd.DataFrame({
#         "date": future_dates,
#         "forecast_balance": forecasts
#     })
#     print("[DEBUG] Forecasting complete.")
#     return forecast_df

# # ------------------ Main Entry Point ------------------
# if __name__ == "__main__":
#     # Train Loan Default model if missing
#     if not os.path.exists(XGB_PATH):
#         train_default_model()
#     else:
#         print("✅ Loan Default model already exists.")

#     # Train Liquidity Forecast model if missing
#     if not os.path.exists(LSTM_PATH):
#         train_liquidity_model()
#     else:
#         print("✅ Liquidity Forecast model already exists.")

#     # Example debug run
#     print("[DEBUG] Example forecast for branch 1:")
#     forecast_df = forecast_liquidity(branch_id=1)
#     print(forecast_df)


# #########################################################





import pandas as pd
import numpy as np
import os, joblib
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

os.makedirs("models", exist_ok=True)

# ---------- Loan Default Model ----------
def train_default_model():
    df = pd.read_csv("data/loans.csv")
    X = df[["age","income","loan_amount","tenure_months","emi_paid","balance"]]
    y = df["defaulted"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = XGBClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, random_state=42
    )
    model.fit(X_train, y_train)
    joblib.dump(model, "models/xgb_default.pkl")
    print("✅ Loan Default model trained & saved.")
    return model

def predict_default(df):
    model = joblib.load("models/xgb_default.pkl")
    X = df[["age","income","loan_amount","tenure_months","emi_paid","balance"]]
    df["default_probability"] = model.predict_proba(X)[:,1]
    return df[["customer_id","default_probability"]]

def explain_top_risks(df, top_n=5):
    """Return a summary of top risk factors for high default probability loans."""
    high_risk = df.sort_values("default_probability", ascending=False).head(top_n)
    reasons = []
    for _, row in high_risk.iterrows():
        reason = f"Customer {row['customer_id']}: "
        if row["balance"] < row["emi_paid"]:
            reason += "Low balance compared to EMI paid. "
        if row["loan_amount"] > 2 * row["income"]:
            reason += "High loan amount relative to income. "
        if row["tenure_months"] > 60:
            reason += "Long loan tenure. "
        reasons.append(reason)
    return "\n".join(reasons)

# ---------- Liquidity Forecast Model ----------
def train_liquidity_model():
    df = pd.read_csv("data/liquidity.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["branch_id","date"])
    X, y = [], []
    seq_len = 7
    for branch in df.branch_id.unique():
        subset = df[df.branch_id==branch]["balance"].values
        for i in range(len(subset)-seq_len):
            X.append(subset[i:i+seq_len])
            y.append(subset[i+seq_len])
    X, y = np.array(X), np.array(y)
    X = np.expand_dims(X, axis=2)
    model = Sequential([
        LSTM(32, input_shape=(seq_len,1)),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    es = EarlyStopping(monitor="loss", patience=3)
    model.fit(X, y, epochs=10, batch_size=16, verbose=0, callbacks=[es])
    model.save("models/lstm_liquidity.keras")
    print("✅ Liquidity Forecast model trained & saved.")
    return model

def forecast_liquidity(branch_id):
    try:
        model = load_model("models/lstm_liquidity.keras")
        df = pd.read_csv("data/liquidity.csv")
        df["date"] = pd.to_datetime(df["date"])
        if branch_id not in df.branch_id.unique():
            print(f"[ERROR] Branch {branch_id} not found in data.")
            future_dates = pd.date_range(start=pd.to_datetime("today"), periods=7)
            return pd.DataFrame({"date": future_dates, "forecast_balance": [0]*7})
        subset = df[df.branch_id == branch_id].sort_values("date")["balance"].values
        if len(subset) < 7:
            print(f"[ERROR] Not enough data for branch {branch_id}.")
            future_dates = pd.date_range(start=pd.to_datetime("today"), periods=7)
            return pd.DataFrame({"date": future_dates, "forecast_balance": [0]*7})
        seq_len = 7
        last_seq = subset[-seq_len:]
        forecasts = []
        current = last_seq.copy()
        for _ in range(7):
            x_in = current.reshape((1, seq_len, 1))
            pred = model.predict(x_in, verbose=0)[0][0]
            forecasts.append(pred)
            current = np.append(current[1:], pred)
        future_dates = pd.date_range(df.date.max() + pd.Timedelta(days=1), periods=7)
        return pd.DataFrame({"date": future_dates, "forecast_balance": forecasts})
    except Exception as e:
        print(f"[ERROR] Error in forecast_liquidity: {e}")
        future_dates = pd.date_range(start=pd.to_datetime("today"), periods=7)
        return pd.DataFrame({"date": future_dates, "forecast_balance": [0]*7})

def explain_forecast_trend(branch_id):
    """Return a summary of the liquidity trend for the selected branch."""
    df = pd.read_csv("data/liquidity.csv")
    df["date"] = pd.to_datetime(df["date"])
    branch_data = df[df.branch_id == branch_id].sort_values("date")
    recent = branch_data.tail(7)
    avg_balance = recent["balance"].mean()
    trend = "increasing" if recent["balance"].iloc[-1] > recent["balance"].iloc[0] else "decreasing"
    return f"Branch {branch_id}: Average balance over the last 7 days is {avg_balance:,.2f}. The trend is {trend}."


if __name__ == "__main__":
    if not os.path.exists("models/xgb_default.pkl"):
        train_default_model()
    if not os.path.exists("models/lstm_liquidity.keras"):
        train_liquidity_model()