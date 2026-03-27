import streamlit as st
import yfinance as yf
from prophet import Prophet
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

# 1. Pagina-instellingen
st.set_page_config(page_title="AI Pro Quantamental Dashboard", layout="wide")
st.title("🏛️ AI Pro: Global Market Monitor (50+ Assets)")

# 2. De Grote Lijst (Gecategoriseerd)
targets = {
    "🇳🇱 Nederland (AEX)": ["ASML.AS", "ADYEN.AS", "INGA.AS", "UNA.AS", "SHELL.AS", "AD.AS", "DSM.AS", "HEIA.AS", "KPN.AS", "NN.AS", "^AEX"],
    "🇺🇸 Tech & Groei": ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "NFLX", "AMD", "INTC", "SMCI", "AVGO", "PLTR", "ORCL", "CRM"],
    "🌐 Wereldwijd & Dividend": ["V", "MA", "JPM", "GS", "BRK-B", "JNJ", "PFE", "KO", "PEP", "DIS", "NKE", "MC.PA", "SAP", "LVMUY"],
    "₿ Crypto-Currency": ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "ADA-USD", "DOGE-USD", "DOT-USD", "LINK-USD", "AVAX-USD", "SHIB-USD"],
    "📉 Indices & Grondstoffen": ["^IXIC", "^GSPC", "^DJI", "GC=F", "CL=F", "^VIX"]
}

# Selectiemenu bouwen
st.sidebar.header("Portefeuille Selectie")
category = st.sidebar.selectbox("Kies een categorie:", list(targets.keys()))
ticker_sym = st.sidebar.selectbox("Kies je asset:", targets[category])

# 3. Data & Info ophalen
data = yf.download(ticker_sym, period="2y")
# Info ophalen kan soms traag zijn, we cachen dit voor snelheid
@st.cache_data
def get_info(symbol):
    return yf.Ticker(symbol).info
info = get_info(ticker_sym)

# 4. RSI Berekening
def calculate_rsi(data, window=14):
    delta = data.diff()
    up = delta.clip(lower=0); down = -1 * delta.clip(upper=0)
    ema_up = up.ewm(com=window-1, adjust=False).mean()
    ema_down = down.ewm(com=window-1, adjust=False).mean()
    rs = ema_up / ema_down
    return 100 - (100 / (1+rs))

# 5. AI Voorspelling
df_price = data['Close'].reset_index()
df_price.columns = ['ds', 'y']
df_price['ds'] = df_price['ds'].dt.tz_localize(None)
df_price['y'] = df_price['y'].astype(float)

m = Prophet(daily_seasonality=True)
m.fit(df_price)
future = m.make_future_dataframe(periods=30)
forecast = m.predict(future)

# 6. Grafiek Layout
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, 
                    subplot_titles=(f'Koers & AI Target: {ticker_sym}', 'RSI Momentum Monitor'), row_heights=[0.7, 0.3])

fig.add_trace(go.Scatter(x=data.index, y=data['Close'].values.flatten(), name="Huidig", line=dict(color='#1f77b4')), row=1, col=1)
fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], name="AI Target", line=dict(dash='dash', color='orange')), row=1, col=1)

rsi = calculate_rsi(data['Close'])
fig.add_trace(go.Scatter(x=data.index, y=rsi.values.flatten(), name="RSI", line=dict(color='purple')), row=2, col=1)
fig.add_hline(y=70, line_dash="dot", line_color="red", row=2, col=1)
fig.add_hline(y=30, line_dash="dot", line_color="green", row=2, col=1)

fig.update_layout(height=750, template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)

# 7. FUNDAMENTELE & TECHNISCHE ANALYSE
st.subheader(f"🔍 Analyse: {info.get('longName', ticker_sym)}")
c1, c2, c3 = st.columns(3)

current_p = data['Close'].iloc[-1].item()
pred_p = forecast['yhat'].iloc[-1]
diff = ((pred_p - current_p) / current_p) * 100
rsi_v = rsi.iloc[-1].item()

pe_ratio = info.get('trailingPE', None)
eps = info.get('trailingEps', None)

with c1:
    st.metric("Huidige Koers", f"{current_p:.2f}")
    if pe_ratio:
        st.write(f"**P/E (Koers/Winst):** {pe_ratio:.2f}")
    st.write(f"**Marktkapitalisatie:** {info.get('marketCap', 'N/B'):,}")

with c2:
    status = "NEUTRAAL"
    kleur = "white"
    if diff > 2 and rsi_v < 60:
        status = "🚀 STRONG BUY (LONG)"
        kleur = "#00FF00"
    elif diff < -2 and rsi_v > 40:
        status = "⚠️ STRONG SELL (SHORT)"
        kleur = "#FF0000"
    st.markdown(f"<h2 style='color: {kleur};'>{status}</h2>", unsafe_allow_html=True)
    st.write(f"AI Verwachting (30d): **{diff:.2f}%**")

with c3:
    st.write("**Gezondheids-check:**")
    if pe_ratio and pe_ratio > 45:
        st.warning("⚠️ Dit aandeel is historisch gezien aan de dure kant (hoge P/E).")
    elif eps and eps > 0:
        st.success(f"✅ Dit bedrijf is winstgevend (EPS: {eps:.2f}).")
    if rsi_v > 70:
        st.error("🔥 RSI boven de 70: Pas op voor een terugslag!")
    elif rsi_v < 30:
        st.success("💧 RSI onder de 30: Mogelijk koopmoment!")

st.sidebar.markdown("---")
st.sidebar.write(f"**Sectie:** {info.get('sector', 'N/B')}")
st.sidebar.write(f"**Land:** {info.get('country', 'N/B')}")
