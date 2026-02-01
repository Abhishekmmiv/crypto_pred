import streamlit as st
import ccxt
import pandas as pd
import pandas_ta as ta
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error

# --- 0. UI CONFIG & MATTE THEME ---
st.set_page_config(page_title="AI Strategic Terminal", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
        .main { background-color: #0E1117; }
        .stMetric { background-color: #161B22; border-radius: 8px; padding: 15px; border: 1px solid #30363D; }
        [data-testid="stSidebar"] { background-color: #0D1117; border-right: 1px solid #30363D; }
        .stTitle { font-size: 2.2rem !important; font-weight: 700 !important; color: #FFFFFF; letter-spacing: -1px; }
        .signal-box { padding: 20px; border-radius: 8px; text-align: center; font-weight: bold; font-size: 1.4rem; margin-bottom: 25px; }
        h3 { color: #8B949E; font-size: 1rem; text-transform: uppercase; letter-spacing: 1px; }
    </style>
""", unsafe_allow_html=True)

# --- 1. DATA ENGINE ---
@st.cache_data(ttl=10)
def get_watchlist_prices(symbols):
    try:
        exchange = ccxt.binance()
        tickers = exchange.fetch_tickers(symbols)
        return {s: tickers[s]['last'] for s in symbols}
    except: return {s: 0.0 for s in symbols}

def get_binance_data(symbol, timeframe, limit=500):
    try:
        exchange = ccxt.binance()
        bars = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        return df
    except: return None

# --- 2. STRATEGIC FEATURE ENGINEERING ---
def add_features(df):
    df['returns'] = df['close'].pct_change()
    df['lag_1'] = df['returns'].shift(1)
    
    # 1. Ichimoku Tenkan-sen (Midpoint of 9-period range)
    high_9 = df['high'].rolling(9).max()
    low_9 = df['low'].rolling(9).min()
    df['tenkan'] = (high_9 + low_9) / 2
    df['dist_tenkan'] = (df['close'] - df['tenkan']) / df['tenkan']

    # 2. VWAP Proxy (Typical Price weighted by Volume)
    # Essential for 15m+ timeframes
    tp = (df['high'] + df['low'] + df['close']) / 3
    df['vwap'] = (tp * df['volume']).rolling(20).sum() / df['volume'].rolling(20).sum()
    df['dist_vwap'] = (df['close'] - df['vwap']) / df['vwap']
    
    # 3. Bollinger Positioning
    bb = ta.bbands(df['close'], length=20, std=2)
    if bb is not None:
        df['bb_pos'] = (df['close'] - bb.iloc[:,0]) / (bb.iloc[:,2] - bb.iloc[:,0])
    
    # 4. Energy Indicators
    df['RSI'] = ta.rsi(df['close'], length=14) / 100
    df['vol_force'] = df['volume'].pct_change() * np.sign(df['returns'])
    
    df['target'] = df['returns'].shift(-1)
    return df.dropna()

# --- 3. HONEST AI PROCESSING ---
def process_ai_logic(df):
    features = ['lag_1', 'RSI', 'bb_pos', 'dist_tenkan', 'dist_vwap', 'vol_force']
    
    # 80/20 Split
    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]
    
    model = VotingRegressor([
        ('xgb', XGBRegressor(max_depth=3, learning_rate=0.03, n_estimators=100)),
        ('rf', RandomForestRegressor(n_estimators=50, max_depth=3)),
        ('linear', LinearRegression())
    ])
    model.fit(train_df[features], train_df['target'])
    
    # Honest Stats
    test_preds = model.predict(test_df[features])
    hit_rate = (np.sign(test_df['target']) == np.sign(test_preds)).mean() * 100
    
    # Confidence (Inverse MAPE)
    mape = mean_absolute_percentage_error(test_df['close'], (test_df['close'] * (1 + test_preds)))
    confidence = max(0, 100 - (mape * 100))
    
    # Predictions for UI
    df['preds_shifted'] = (df['close'] * (1 + model.predict(df[features]))).shift(1)
    
    return df, model, features, hit_rate, confidence

def forecast(model, df, features, steps):
    path = []
    last_p, curr_f = df['close'].iloc[-1], df[features].iloc[-1].copy()
    for _ in range(steps):
        pred_ret = model.predict(curr_f.values.reshape(1, -1))[0]
        next_p = last_p * (1 + pred_ret)
        path.append(next_p)
        curr_f['lag_1'] = pred_ret
        last_p = next_p
    return path

# --- 4. SIDEBAR WATCHLIST & CONTROLS ---
st.sidebar.caption("LIVE MARKET WATCHLIST")
watchlist_symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "ADA/USDT"]
prices = get_watchlist_prices(watchlist_symbols)

# Restore Sidebar Prices
for s, p in prices.items():
    st.sidebar.markdown(f"<p style='color:#8B949E; margin-bottom:-5px; font-size:0.75rem;'>{s}</p><h3 style='margin-top:0px; color:#E6EDF3;'>${p:,.2f}</h3>", unsafe_allow_html=True)

st.sidebar.divider()
selected_symbol = st.sidebar.selectbox("Active Analysis", watchlist_symbols)
# Updated tradeable timeframes
tf = st.sidebar.selectbox("Tradeable Interval", ["15m", "30m", "1h", "4h", "1d"], index=0)
horizon = st.sidebar.slider("Forecast Horizon", 5, 24, 12)
refresh_rate = st.sidebar.slider("Auto-Refresh (Sec)", 10, 120, 30)

# --- 5. MAIN ANALYTICS DASHBOARD ---
df_live = get_binance_data(selected_symbol, tf)
df_macro = get_binance_data(selected_symbol, "4h", limit=100)

if df_live is not None and df_macro is not None:
    df_feat = add_features(df_live.copy())
    df_final, model, f_cols, hit_rate, confidence = process_ai_logic(df_feat)
    future_path = forecast(model, df_final, f_cols, horizon)
    
    # 1. Dynamic Title
    st.title(f"📊 {selected_symbol} PREDICTIVE TERMINAL")

    # 2. Signal Strength Box
    # Using a 3-bar forecast to determine immediate signal
    pred_move = (future_path[2] - df_live['close'].iloc[-1]) / df_live['close'].iloc[-1] * 100
    threshold = 0.25 # Higher threshold for longer timeframes
    
    if abs(pred_move) > threshold:
        sig_type = "STRONG BUY" if pred_move > 0 else "STRONG SELL"
        sig_color = "#00ffcc" if pred_move > 0 else "#ff4b4b"
    else:
        sig_type = "NEUTRAL / ACCUMULATE"
        sig_color = "#8B949E"

    st.markdown(f"""
        <div class="signal-box" style="background-color: {sig_color}22; border: 1px solid {sig_color}; color: {sig_color};">
            STRATEGIC SIGNAL: {sig_type} ({pred_move:+.2f}% Forecasted)
        </div>
    """, unsafe_allow_html=True)

    # 3. Metric Row
    m1, m2, m3, m4 = st.columns(4)
    curr_p = df_live['close'].iloc[-1]
    resid = df_final['close'] - df_final['preds_shifted']
    std_2 = resid.std() * 2
    is_stable = abs(resid.iloc[-1]) < std_2
    
    m1.metric("Live Market Price", f"${curr_p:,.2f}")
    m2.metric("Honest Hit Rate", f"{hit_rate:.1f}%")
    m3.metric("Market Stability", "STABLE" if is_stable else "UNSTABLE")
    m4.metric("Model Confidence", f"{confidence:.2f}%")

    # 4. Aligned Live Charts
    fig_live = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.7, 0.3])
    
    # Price, Validation, Forecast
    fig_live.add_trace(go.Scatter(x=df_final['timestamp'], y=df_final['close'], name="Market Price", line=dict(color='#00d4ff', width=2)), row=1, col=1)
    fig_live.add_trace(go.Scatter(x=df_final['timestamp'], y=df_final['preds_shifted'], name="AI Validation", line=dict(color='#ffaa00', dash='dot')), row=1, col=1)
    
    last_t = df_final['timestamp'].iloc[-1]
    t_delta = df_final['timestamp'].iloc[-1] - df_final['timestamp'].iloc[-2]
    f_times = [last_t + (t_delta * (i+1)) for i in range(horizon)]
    fig_live.add_trace(go.Scatter(x=[last_t]+f_times, y=[curr_p]+future_path, name="Future Path", line=dict(color='#ff4b4b', width=4)), row=1, col=1)

    # Residuals with Guard Rails
    fig_live.add_trace(go.Bar(x=df_final['timestamp'], y=resid, name="AI Deviation", marker_color=np.where(resid > 0, "#00ffcc", "#ff4b4b")), row=2, col=1)
    fig_live.add_hline(y=std_2, line_dash="dash", line_color="rgba(255,165,0,0.3)", row=2, col=1)
    fig_live.add_hline(y=-std_2, line_dash="dash", line_color="rgba(255,165,0,0.3)", row=2, col=1)

    fig_live.update_layout(template="plotly_dark", height=650, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(t=10, b=0), legend=dict(orientation="h", y=1.05, x=1, xanchor="right"))
    st.plotly_chart(fig_live, use_container_width=True, key="live_dash")

    # 5. Macro Analysis
    st.markdown("### 🌲 MACRO TREND CONTEXT (4H)")
    df_macro['SMA'] = df_macro['close'].rolling(20).mean()
    fig_macro = go.Figure()
    fig_macro.add_trace(go.Scatter(x=df_macro['timestamp'], y=df_macro['close'], name="4H Price", line=dict(color='#8884d8')))
    fig_macro.add_trace(go.Scatter(x=df_macro['timestamp'], y=df_macro['SMA'], name="Trend (20 SMA)", line=dict(color='yellow', dash='dot')))
    fig_macro.update_layout(template="plotly_dark", height=350, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(t=10, b=0))
    st.plotly_chart(fig_macro, use_container_width=True, key="macro_dash")

    # --- AUTO REFRESH CYCLE ---
    time.sleep(refresh_rate)
    st.rerun()