import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ta
import feedparser
from datetime import datetime, timedelta
import threading

st.set_page_config(page_title="USD/JPY FXシグナルダッシュボード", layout="wide")
st.title("🔔 USD/JPY FXシグナルダッシュボード")


@st.cache_data(ttl=60)
def fetch_data(period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    ticker = yf.Ticker("JPY=X")
    df = ticker.history(period=period, interval=interval)
    if df.empty:
        return df
    df["SMA20"] = ta.trend.sma_indicator(df["Close"], window=20)
    df["SMA50"] = ta.trend.sma_indicator(df["Close"], window=50)
    df["RSI"] = ta.momentum.rsi(df["Close"], window=14)
    macd = ta.trend.MACD(df["Close"])
    df["MACD"] = macd.macd()
    df["MACD_Signal"] = macd.macd_signal()
    df["MACD_Hist"] = macd.macd_diff()
    df["Buy"] = (
        (df["SMA20"] > df["SMA50"])
        & (df["SMA20"].shift(1) <= df["SMA50"].shift(1))
        & (df["RSI"] < 70)
    )
    df["Sell"] = (
        (df["SMA20"] < df["SMA50"])
        & (df["SMA20"].shift(1) >= df["SMA50"].shift(1))
        & (df["RSI"] > 30)
    )
    return df


def send_notification(signal_type: str, price: float):
    try:
        from plyer import notification
        notification.notify(
            title=f"USD/JPY {signal_type}シグナル",
            message=f"価格: {price:.3f}",
            timeout=10,
        )
    except Exception:
        pass


def build_chart(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.55, 0.2, 0.25],
        subplot_titles=("ドル円", "RSI（相対力指数）", "MACD"),
    )
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="ドル円",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA20"], name="短期移動平均(20)", line=dict(width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA50"], name="長期移動平均(50)", line=dict(width=1)), row=1, col=1)

    buys = df[df["Buy"]]
    sells = df[df["Sell"]]
    fig.add_trace(go.Scatter(
        x=buys.index, y=buys["Low"] * 0.999, mode="markers",
        marker=dict(symbol="triangle-up", size=12, color="lime"), name="買い",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=sells.index, y=sells["High"] * 1.001, mode="markers",
        marker=dict(symbol="triangle-down", size=12, color="red"), name="売り",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI", line=dict(color="purple")), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

    colors = ["green" if v >= 0 else "red" for v in df["MACD_Hist"].fillna(0)]
    fig.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="MACDヒストグラム", marker_color=colors), row=3, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD線", line=dict(width=1)), row=3, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="シグナル線", line=dict(width=1, dash="dash")), row=3, col=1)

    fig.update_layout(height=800, xaxis_rangeslider_visible=False, template="plotly_dark")
    return fig


def run_backtest(df: pd.DataFrame) -> pd.DataFrame:
    trades = []
    position = None
    for i in range(len(df)):
        if df["Buy"].iloc[i] and position is None:
            position = {"entry_date": df.index[i], "entry_price": df["Close"].iloc[i]}
        elif df["Sell"].iloc[i] and position is not None:
            pnl = df["Close"].iloc[i] - position["entry_price"]
            trades.append({
                "エントリー日": position["entry_date"].strftime("%Y-%m-%d"),
                "エントリー価格": round(position["entry_price"], 3),
                "決済日": df.index[i].strftime("%Y-%m-%d"),
                "決済価格": round(df["Close"].iloc[i], 3),
                "損益(円)": round(pnl, 3),
                "結果": "勝ち" if pnl > 0 else "負け",
            })
            position = None
    return pd.DataFrame(trades)


@st.cache_data(ttl=600)
def fetch_news() -> list[dict]:
    feeds = [
        "https://news.google.com/rss/search?q=ドル円&hl=ja&gl=JP&ceid=JP:ja",
        "https://news.google.com/rss/search?q=日銀+金融政策&hl=ja&gl=JP&ceid=JP:ja",
        "https://news.google.com/rss/search?q=FRB+FOMC&hl=ja&gl=JP&ceid=JP:ja",
    ]
    articles = []
    for url in feeds:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:5]:
                articles.append({
                    "title": entry.get("title", ""),
                    "link": entry.get("link", ""),
                    "published": entry.get("published", ""),
                })
        except Exception:
            continue
    return articles


# --- Sidebar ---
st.sidebar.header("設定")
PERIOD_OPTIONS = {"1ヶ月": "1mo", "3ヶ月": "3mo", "6ヶ月": "6mo", "1年": "1y", "2年": "2y", "5年": "5y"}
INTERVAL_OPTIONS = {"日足": "1d", "1時間足": "1h", "5分足": "5m"}
period_label = st.sidebar.selectbox("表示期間", list(PERIOD_OPTIONS.keys()), index=2)
interval_label = st.sidebar.selectbox("足の種類", list(INTERVAL_OPTIONS.keys()), index=0)
period = PERIOD_OPTIONS[period_label]
interval = INTERVAL_OPTIONS[interval_label]
notify_enabled = st.sidebar.checkbox("デスクトップ通知を有効化", value=False)

# --- Main ---
df = fetch_data(period=period, interval=interval)

if df.empty:
    st.error("データを取得できませんでした。ネットワーク接続を確認してください。")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
latest = df["Close"].iloc[-1]
prev = df["Close"].iloc[-2]
change = latest - prev
col1.metric("現在値", f"¥{latest:.3f}", f"{change:+.3f}")
col2.metric("RSI(14)", f"{df['RSI'].iloc[-1]:.1f}")
col3.metric("短期移動平均(20)", f"{df['SMA20'].iloc[-1]:.3f}")
col4.metric("長期移動平均(50)", f"{df['SMA50'].iloc[-1]:.3f}")

latest_signal = "—"
if df["Buy"].iloc[-1]:
    latest_signal = "🟢 買いシグナル"
    if notify_enabled:
        threading.Thread(target=send_notification, args=("買い", latest), daemon=True).start()
elif df["Sell"].iloc[-1]:
    latest_signal = "🔴 売りシグナル"
    if notify_enabled:
        threading.Thread(target=send_notification, args=("売り", latest), daemon=True).start()
st.subheader(f"最新シグナル: {latest_signal}")

st.plotly_chart(build_chart(df), use_container_width=True)

# --- Backtest ---
st.header("📊 バックテスト")
bt_col1, bt_col2 = st.columns(2)
with bt_col1:
    BT_PERIOD_OPTIONS = {"3ヶ月": "3mo", "6ヶ月": "6mo", "1年": "1y", "2年": "2y", "5年": "5y"}
    bt_period_label = st.selectbox("バックテスト期間", list(BT_PERIOD_OPTIONS.keys()), index=2, key="bt")
bt_df = fetch_data(period=BT_PERIOD_OPTIONS[bt_period_label], interval="1d")
trades = run_backtest(bt_df)

if trades.empty:
    st.info("指定期間にトレードシグナルがありませんでした。")
else:
    wins = len(trades[trades["結果"] == "勝ち"])
    total = len(trades)
    total_pnl = trades["損益(円)"].sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("トレード数", total)
    c2.metric("勝率", f"{wins / total * 100:.1f}%")
    c3.metric("累計損益(円)", f"{total_pnl:+.3f}")
    st.dataframe(trades, use_container_width=True)

# --- News ---
st.header("📰 関連ニュース")
news = fetch_news()
if news:
    for article in news[:15]:
        st.markdown(f"- [{article['title']}]({article['link']})  \n  <small>{article['published']}</small>", unsafe_allow_html=True)
else:
    st.info("ニュースを取得できませんでした。")
