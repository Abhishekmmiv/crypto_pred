import streamlit as st
import ccxt
import pandas as pd
import pandas_ta as ta
import numpy as np
import plotly.graph_objects as go
import time
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

# --- 1. DATA RETRIEVAL ---
def get_binance_data(symbol, timeframe, limit=200):
    try:
        exchange = ccxt.binance()
        bars = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        return df
    except Exception as e:
        st.error(f"Binance Connection Error: {e}")
        return None

# --- 2. FEATURE ENGINEERING (The "Clues") ---
def add_features(df):
    # Indicators
    df['RSI'] = ta.rsi(df['close'], length=14)
    df['EMA_20'] = ta.ema(df['close'], length=20)
    df['ATR'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    
    # Lags (Short-term memory)
    df['lag_1'] = df['close'].shift(1)
    df['lag_2'] = df['close'].shift(2)
    df['lag_3'] = df['close'].shift(3)
    
    # The Answer Key (Price for the next candle)
    df['target'] = df['close'].shift(-1)
    
    return df.dropna()

# --- 3. THE TRIPLE ENSEMBLE BRAIN ---
def train_ensemble(df):
    features = ['RSI', 'EMA_20', 'ATR', 'lag_1', 'lag_2', 'lag_3']
    X = df[features]
    y = df['target']
    
    # Experts: XGBoost, LightGBM, and Random Forest
    m1 = XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=5)
    m2 = LGBMRegressor(n_estimators=100, learning_rate=0.05, verbose=-1)
    m3 = RandomForestRegressor(n_estimators=100, max_depth=5)
    
    # Combine the experts
    ensemble = VotingRegressor([('xgb', m1), ('lgbm', m2), ('rf', m3)])
    ensemble.fit(X, y)
    
    # Generate Backtest Predictions
    df['preds'] = ensemble.predict(X)
    df['preds_shifted'] = df['preds'].shift(1) # Align with actual price time
    
    # Calculate Metrics
    eval_df = df.dropna()
    mae = mean_absolute_error(eval_df['target'], eval_df['preds'])
    mape = mean_absolute_percentage_error(eval_df['target'], eval_df['preds']) * 100
    
    # Directional Hit Rate (Up/Down logic)
    actual_dir = np.sign(eval_df['target'] - eval_df['close'])
    pred_dir = np.sign(eval_df['preds'] - eval_df['close'])
    hit_rate = (actual_dir == pred_dir).mean() * 100
    
    metrics = {"MAE": mae, "MAPE": mape, "HitRate": hit_rate}
    return df, ensemble, features, metrics

# --- 4. RECURSIVE FUTURE FORECAST ---
def forecast_future(model, df, features, steps):
    future_preds = []
    current_features = df[features].iloc[-1].copy()
    
    for _ in range(steps):
        # Predict 1 step ahead
        pred = model.predict(current_features.values.reshape(1, -1))[0]
        future_preds.append(pred)
        
        # Update Lags for the next recursive step
        current_features['lag_3'] = current_features['lag_2']
        current_features['lag_2'] = current_features['lag_1']
        current_features['lag_1'] = pred
        
    return future_preds

# --- 5. STREAMLIT UI SETUP ---
st.set_page_config(page_title="Ensemble AI Pro", layout="wide")
st.title("🤖 Triple Ensemble AI: Live Market Prediction")

# Sidebar Configuration
st.sidebar.header("Market Controls")
symbol = st.sidebar.text_input("Crypto Pair", "BTC/USDT")
timeframe = st.sidebar.selectbox("Live Chart Interval", ["1m", "5m", "15m", "1h"], index=1)
horizon = st.sidebar.slider("Forecast Horizon (Candles)", 1, 30, 12)
refresh_rate = st.sidebar.slider("Update Every (Seconds)", 5, 60, 15)

# This is the "drawing board" that clears and redraws every loop
placeholder = st.empty()

# --- 6. THE CONTINUOUS LIVE LOOP ---
while True:
    with placeholder.container():
        # A. FETCH DATA (Short-term & Long-term)
        df_live = get_binance_data(symbol, timeframe, limit=150)
        df_macro = get_binance_data(symbol, "4h", limit=100)
        
        if df_live is not None and df_macro is not None:
            # B. PROCESS & TRAIN
            df_ready = add_features(df_live.copy())
            df_final, model, f_cols, metrics = train_ensemble(df_ready)
            
            # C. FORECAST FUTURE PATH
            future_path = forecast_future(model, df_final, f_cols, horizon)
            
            # --- D. TOP PERFORMANCE METRICS ---
            c1, c2, c3, c4 = st.columns(4)
            curr_price = df_live['close'].iloc[-1]
            c1.metric("Live Price", f"${curr_price:,.2f}")
            c2.metric("Directional Hit Rate", f"{metrics['HitRate']:.1f}%")
            c3.metric("Avg. $ Deviation (MAE)", f"${metrics['MAE']:.2f}")
            c4.metric("AI Confidence Score", f"{100 - metrics['MAPE']:.2f}%")

            # --- E. MICRO CHART (Live & AI Forecast) ---
            st.subheader(f"📍 Live {timeframe} Analysis & Forecast Path")
            fig = go.Figure()
            
            # Historical Price (Cyan)
            fig.add_trace(go.Scatter(x=df_final['timestamp'], y=df_final['close'], 
                                     name="Actual Market Price", line=dict(color='#00d4ff', width=2)))
            
            # Backtest/Validation (Orange Dotted)
            fig.add_trace(go.Scatter(x=df_final['timestamp'], y=df_final['preds_shifted'], 
                                     name="AI Past Validation", line=dict(color='#ffaa00', dash='dot')))
            
            # Build Future Forecast Time Axis
            last_time = df_final['timestamp'].iloc[-1]
            time_delta = df_final['timestamp'].iloc[-1] - df_final['timestamp'].iloc[-2]
            future_times = [last_time + (time_delta * (i+1)) for i in range(horizon)]
            
            # Plot Future Path (Thick Red)
            full_future_path = [df_final['close'].iloc[-1]] + future_path
            full_future_times = [last_time] + future_times
            fig.add_trace(go.Scatter(x=full_future_times, y=full_future_path, 
                                     name="Future Forecast", line=dict(color='#ff4b4b', width=4)))

            fig.update_layout(template="plotly_dark", height=450, margin=dict(l=10,r=10,t=10,b=10))
            # Added unique key
            st.plotly_chart(fig, use_container_width=True, key="live_forecast_chart")

            # --- F. MACO CHART (4H Trend Analysis) ---
            st.subheader("🌲 The Big Picture (4-Hour Trend Context)")
            df_macro['SMA_20'] = df_macro['close'].rolling(window=20).mean()
            
            fig_macro = go.Figure()
            fig_macro.add_trace(go.Scatter(x=df_macro['timestamp'], y=df_macro['close'], 
                                           name="4H Price", line=dict(color='#8884d8', width=2)))
            fig_macro.add_trace(go.Scatter(x=df_macro['timestamp'], y=df_macro['SMA_20'], 
                                           name="20 SMA (Macro Trend)", line=dict(color='yellow', dash='dot')))
            
            fig_macro.update_layout(template="plotly_dark", height=250, margin=dict(l=10,r=10,t=10,b=10))
            # Added unique key
            st.plotly_chart(fig_macro, use_container_width=True, key="macro_trend_chart")

            # --- G. PREDICTION DEVIATION (Residuals) ---
            st.subheader("⚠️ Prediction Deviation (AI Error Gap)")
            residuals = df_final['close'] - df_final['preds_shifted']
            
            fig_res = go.Figure()
            fig_res.add_trace(go.Bar(
                x=df_final['timestamp'], 
                y=residuals, 
                marker_color=np.where(residuals > 0, "#00ffcc", "#ff4b4b"),
                marker_line_width=0,
                name="Deviation"
            ))
            # Add Zero Line
            fig_res.add_shape(type="line", line=dict(color="white", width=2, dash="dash"),
                              x0=df_final['timestamp'].iloc[0], x1=df_final['timestamp'].iloc[-1],
                              y0=0, y1=0)
            
            fig_res.update_layout(template="plotly_dark", height=300, bargap=0.05,
                                  yaxis=dict(title="Price Error ($)"), margin=dict(l=10,r=10,t=10,b=10))
            # Added unique key
            st.plotly_chart(fig_res, use_container_width=True, key="residual_error_chart")

        # Wait for the next update cycle
        time.sleep(refresh_rate)