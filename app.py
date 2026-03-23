import os
import math
import requests
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env")

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Terminal Stock Analysis Agent",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# STYLING
# -----------------------------
st.markdown("""
<style>
    .main {
        background-color: #0b0f14;
        color: #e8eef5;
    }

    .stApp {
        background: linear-gradient(180deg, #0b0f14 0%, #0f1720 100%);
    }

    h1, h2, h3 {
        color: #f3f7fb !important;
        letter-spacing: 0.2px;
    }

    .metric-card {
        background: #111821;
        border: 1px solid #1d2935;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 10px;
        box-shadow: 0 0 0 1px rgba(255,255,255,0.02);
    }

    .news-card {
        background: #111821;
        border: 1px solid #1d2935;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }

    .section-card {
        background: #111821;
        border: 1px solid #1d2935;
        border-radius: 16px;
        padding: 18px;
        margin-bottom: 14px;
    }

    .small-label {
        color: #93a4b6;
        font-size: 0.85rem;
        margin-bottom: 4px;
    }

    .big-value {
        color: #f8fbff;
        font-size: 1.35rem;
        font-weight: 700;
    }

    .muted {
        color: #9db0c3;
        font-size: 0.95rem;
    }

    .bull {
        color: #21c55d;
        font-weight: 600;
    }

    .bear {
        color: #ef4444;
        font-weight: 600;
    }

    .neutral {
        color: #f59e0b;
        font-weight: 600;
    }

    hr {
        border-color: #1d2935;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# API KEYS
# -----------------------------
openrouter_key = os.getenv("OPENROUTER_API_KEY")
finnhub_key = os.getenv("FINNHUB_API_KEY")

if not openrouter_key:
    st.error("OPENROUTER_API_KEY not found in .env")
    st.stop()

# -----------------------------
# SESSION STATE
# -----------------------------
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

# -----------------------------
# HELPERS
# -----------------------------
def safe_get(info: dict, key: str, default="N/A"):
    value = info.get(key, default)
    return default if value is None else value

def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)

def fmt_number(x, decimals=2):
    if not is_num(x):
        return "N/A"
    return f"{x:,.{decimals}f}"

def fmt_price(x):
    if not is_num(x):
        return "N/A"
    return f"${x:,.2f}"

def fmt_percent_ratio(x, decimals=2):
    # x is a fraction: 0.05 -> 5.00%
    if not is_num(x):
        return "N/A"
    return f"{x * 100:.{decimals}f}%"

def fmt_billions(x):
    if not is_num(x):
        return "N/A"
    return f"${x / 1_000_000_000:.1f}B"

def fmt_large_num(x):
    if not is_num(x):
        return "N/A"
    if abs(x) >= 1_000_000_000:
        return f"{x / 1_000_000_000:.2f}B"
    if abs(x) >= 1_000_000:
        return f"{x / 1_000_000:.2f}M"
    if abs(x) >= 1_000:
        return f"{x / 1_000:.2f}K"
    return f"{x:,.0f}"

def fmt_dividend_yield(raw):
    # raw is fraction from Yahoo, e.g. 0.0049 for 0.49%
    if not is_num(raw):
        return "N/A"
    return f"{raw * 100:.2f}%"

def render_stat_card(label, value, delta=None):
    delta_html = ""
    if delta is not None:
        color = "#21c55d" if str(delta).startswith("+") else "#ef4444" if str(delta).startswith("-") else "#9db0c3"
        delta_html = f'<div style="margin-top:4px;color:{color};font-size:0.92rem;font-weight:600;">{delta}</div>'

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="small-label">{label}</div>
            <div class="big-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True
    )

def timeframe_to_params(choice):
    mapping = {
        "5D": ("5d", "30m"),
        "1M": ("1mo", "1d"),
        "3M": ("3mo", "1d"),
        "6M": ("6mo", "1d"),
        "1Y": ("1y", "1d"),
        "5Y": ("5y", "1wk"),
    }
    return mapping.get(choice, ("6mo", "1d"))

def add_technicals(df: pd.DataFrame):
    df = df.copy()
    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA10"] = df["Close"].rolling(10).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()
    df["MA100"] = df["Close"].rolling(100).mean()
    df["MA200"] = df["Close"].rolling(200).mean()

    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    df["RSI14"] = 100 - (100 / (1 + rs))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_HIST"] = df["MACD"] - df["MACD_SIGNAL"]

    return df

def compute_returns(df: pd.DataFrame):
    if df.empty or "Close" not in df.columns:
        return {}

    closes = df["Close"].dropna()
    if len(closes) < 2:
        return {}

    def ret_n(n):
        if len(closes) > n:
            return (closes.iloc[-1] / closes.iloc[-(n + 1)] - 1)
        return None

    ytd = None
    if "Time" in df.columns:
        time_series = pd.to_datetime(df["Time"], errors="coerce")
        current_year = pd.Timestamp.now().year
        ytd_df = df[time_series.dt.year == current_year]
        if len(ytd_df) >= 2:
            ytd = ytd_df["Close"].iloc[-1] / ytd_df["Close"].iloc[0] - 1

    return {
        "1D": ret_n(1),
        "5D": ret_n(5),
        "1M": ret_n(21),
        "3M": ret_n(63),
        "6M": ret_n(126),
        "YTD": ytd
    }

def distance_from_ma(price, ma):
    if not (is_num(price) and is_num(ma) and ma != 0):
        return None
    return (price / ma - 1)

def trend_state(price, ma20, ma50, ma200):
    if not is_num(price):
        return "Unknown"
    above20 = is_num(ma20) and price > ma20
    above50 = is_num(ma50) and price > ma50
    above200 = is_num(ma200) and price > ma200

    if above20 and above50 and above200:
        return "Strong uptrend"
    if above50 and above200:
        return "Intermediate uptrend"
    if (not above20) and (not above50) and (not above200):
        return "Strong downtrend"
    if (not above50) and (not above200):
        return "Intermediate downtrend"
    return "Mixed / transitional"

def relative_strength(stock_ret, benchmark_ret):
    if stock_ret is None or benchmark_ret is None:
        return None
    return stock_ret - benchmark_ret

def get_history(symbol, period, interval):
    t = yf.Ticker(symbol)
    df = t.history(period=period, interval=interval, auto_adjust=False)
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
        time_col = "Datetime" if "Datetime" in df.columns else "Date"
        df = df.rename(columns={time_col: "Time"})
    return df

def get_benchmark_returns(period_choice):
    period, interval = timeframe_to_params(period_choice)
    spy = get_history("SPY", period, interval)
    qqq = get_history("QQQ", period, interval)

    def end_return(df):
        if df.empty or len(df) < 2:
            return None
        return df["Close"].iloc[-1] / df["Close"].iloc[0] - 1

    return {
        "SPY": end_return(spy),
        "QQQ": end_return(qqq)
    }

def get_headlines(symbol: str, api_key: str, days_back: int = 7, limit: int = 8):
    if not api_key:
        return []

    to_date = datetime.now(timezone.utc).date()
    from_date = to_date - timedelta(days=days_back)

    url = "https://finnhub.io/api/v1/company-news"
    params = {
        "symbol": symbol,
        "from": str(from_date),
        "to": str(to_date),
        "token": api_key,
    }

    try:
        resp = requests.get(url, params=params, timeout=30)
        data = resp.json()
        if isinstance(data, list):
            return data[:limit]
        return []
    except Exception:
        return []

def unix_to_str(ts):
    try:
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return "Unknown time"

def get_peer_list(info):
    sector = safe_get(info, "sector")
    industry = safe_get(info, "industry")

    peer_map = {
        "Banks—Diversified": ["JPM", "BAC", "C", "WFC", "MS", "GS"],
        "Credit Services": ["V", "MA", "AXP", "COF", "DFS", "PYPL"],
        "Asset Management": ["BLK", "KKR", "BX", "APO", "TROW"],
        "Semiconductors": ["NVDA", "AMD", "AVGO", "INTC", "QCOM"],
        "Consumer Electronics": ["AAPL", "SSNLF", "SONY", "HPQ"],
        "Software - Infrastructure": ["MSFT", "ORCL", "CRM", "NOW", "ADBE"],
    }

    if industry in peer_map:
        return peer_map[industry]

    if sector == "Financial Services":
        return ["JPM", "GS", "MS", "V", "MA", "BLK"]

    if sector == "Technology":
        return ["AAPL", "MSFT", "NVDA", "AMD", "GOOGL"]

    return []

def build_candlestick_chart(df: pd.DataFrame, ticker: str, show_ma=False):
    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=df["Time"],
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Price"
    ))

    if show_ma:
        for ma, color in [("MA20", "#3b82f6"), ("MA50", "#f59e0b"), ("MA200", "#a855f7")]:
            if ma in df.columns and df[ma].notna().sum() > 0:
                fig.add_trace(go.Scatter(
                    x=df["Time"],
                    y=df[ma],
                    mode="lines",
                    name=ma,
                    line=dict(width=1.4, color=color)
                ))

    fig.update_layout(
        title=f"{ticker} Price Chart",
        template="plotly_dark",
        height=540,
        xaxis_title="",
        yaxis_title="Price",
        margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        plot_bgcolor="#0f1720",
        paper_bgcolor="#0f1720"
    )

    fig.update_xaxes(rangeslider_visible=False)
    return fig

def metric_snapshot(info):
    dy_raw = safe_get(info, "dividendYield")
    dy_str = fmt_dividend_yield(dy_raw)
    return {
        "Ticker": ticker,
        "Company": safe_get(info, "longName"),
        "Sector": safe_get(info, "sector"),
        "Industry": safe_get(info, "industry"),
        "Exchange": safe_get(info, "exchange"),
        "Market Cap": fmt_billions(safe_get(info, "marketCap")),
        "Enterprise Value": fmt_billions(safe_get(info, "enterpriseValue")),
        "Shares Outstanding": fmt_large_num(safe_get(info, "sharesOutstanding")),
        "Float Shares": fmt_large_num(safe_get(info, "floatShares")),
        "Average Volume": fmt_large_num(safe_get(info, "averageVolume")),
        "Beta": fmt_number(safe_get(info, "beta")),
        "52W High": fmt_price(safe_get(info, "fiftyTwoWeekHigh")),
        "52W Low": fmt_price(safe_get(info, "fiftyTwoWeekLow")),
        "Dividend Yield": dy_str,
        "Short % Float": fmt_percent_ratio(safe_get(info, "shortPercentOfFloat")),
        "Shares Short": fmt_large_num(safe_get(info, "sharesShort")),
        "Days to Cover": fmt_number(safe_get(info, "sharesShortPreviousMonthDate")),
        "Institutional Ownership": fmt_percent_ratio(safe_get(info, "heldPercentInstitutions")),
        "Insider Ownership": fmt_percent_ratio(safe_get(info, "heldPercentInsiders")),
        "Analyst Opinions": fmt_number(safe_get(info, "numberOfAnalystOpinions"), 0),
        "Earnings Date": str(safe_get(info, "earningsDate")),
        "Ex-Dividend Date": str(safe_get(info, "exDividendDate")),
    }

def build_prompt_shared(info, trader_block, investor_block, headlines_text, horizon_choice, notes):
    company = safe_get(info, "longName")
    sector = safe_get(info, "sector")
    industry = safe_get(info, "industry")

    shared = f"""
Shared Core Dataset:
- Ticker: {ticker}
- Company: {company}
- Sector: {sector}
- Industry: {industry}
- Exchange: {safe_get(info, "exchange")}
- Current Price: {safe_get(info, "currentPrice")}
- Market Cap: {safe_get(info, "marketCap")}
- Enterprise Value: {safe_get(info, "enterpriseValue")}
- Shares Outstanding: {safe_get(info, "sharesOutstanding")}
- Float Shares: {safe_get(info, "floatShares")}
- Average Daily Volume: {safe_get(info, "averageVolume")}
- Beta: {safe_get(info, "beta")}
- 52-Week High: {safe_get(info, "fiftyTwoWeekHigh")}
- 52-Week Low: {safe_get(info, "fiftyTwoWeekLow")}
- Dividend Yield: {safe_get(info, "dividendYield")}
- Short Interest % Float: {safe_get(info, "shortPercentOfFloat")}
- Institutional Ownership: {safe_get(info, "heldPercentInstitutions")}
- Insider Ownership: {safe_get(info, "heldPercentInsiders")}
- Analyst Coverage Count: {safe_get(info, "numberOfAnalystOpinions")}
- Earnings Date: {safe_get(info, "earningsDate")}
- Ex-Dividend Date: {safe_get(info, "exDividendDate")}
- Business Summary: {safe_get(info, "longBusinessSummary")}
"""

    if horizon_choice == "Short-term":
        lens = """
You are a professional short-term trader and market analyst. Generate a short-term (intraday to multi-week) trading perspective on this company. Do NOT provide financial advice or explicit trade recommendations. Your goal is to interpret price action, positioning, and probabilities.
"""
        output = """
Structure your response EXACTLY as follows:

Market State Classification
- Identify the current regime: trending (up/down), range-bound, breakout, breakdown, or reversal attempt
- Clearly state what phase the stock is in

Price Action Narrative
- Explain what price is doing and WHY (not just indicators)
- Is this driven by momentum, panic, accumulation, distribution, or reaction to news?

Trend & Momentum Analysis
- Moving averages, momentum indicators (MACD, RSI)
- Interpret them (do not just list them)
- Is momentum strengthening or weakening?

Volatility & Liquidity Context
- Volume behavior (expansion vs contraction)
- Volatility (ATR, beta)
- What this implies for movement and risk

Positioning & Sentiment
- Institutional ownership, short interest, recent analyst actions
- Is the trade crowded or under-owned?
- Are participants trapped or in control?

Key Levels & Market Structure
- Support and resistance levels
- Breakout/breakdown zones
- Where liquidity likely sits (stops, reversals)

Setup Interpretation
- What type of setup is forming? (trend continuation, mean reversion, squeeze, breakdown, etc.)
- What conditions would confirm continuation vs reversal?

Scenario Mapping (Probabilities)
- Bullish scenario: what needs to happen?
- Neutral scenario: what range or chop looks like
- Bearish scenario: what confirms downside continuation

Risk Signals / Invalidation Logic
- What specific signals would suggest the current view is wrong?
- Focus on structure shifts (not arbitrary prices)

Key Signals to Watch
- 5–7 real-time indicators (volume spikes, reclaiming levels, momentum shifts, etc.)

Rules:
- Do NOT give buy/sell instructions
- Do NOT provide exact entry/stop targets
- Focus on interpretation, not prediction
- Think in probabilities, not certainties
- Prioritize flow, positioning, and behavior over static indicators
"""
        block = trader_block
    else:
        lens = """
You are an elite equity research analyst. Generate a long-term (3–5+ year) analytical perspective on this company. Do NOT provide financial advice or explicit buy/sell recommendations. Your goal is to help the reader understand how to think about the business, what drives it, and where the uncertainty lies.
"""
        output = """
Structure your response EXACTLY as follows:

Core Perspective (3–5 sentences)
- What is the most important takeaway about this company?
- How should an investor think about this business at a high level?

Market Expectations vs Reality
- What is the market likely pricing in?
- Where could expectations be too optimistic or too pessimistic?

Industry Context & Cycle
- Key industry dynamics (competition, supply/demand, pricing power)
- Where the industry sits in its cycle
- Macro forces influencing the business

Business Model & Key Drivers
- How the company makes money
- The 2–4 most important drivers of revenue and profitability
- What actually moves earnings over time

Competitive Positioning
- Relative strengths and weaknesses vs competitors
- Whether any structural advantage exists

Financial Quality (Interpretation-Focused)
- Trends in growth, margins, returns, and cash flow
- Balance sheet considerations
- Focus on what the numbers imply, not just what they are

Management & Capital Allocation
- How management deploys capital
- Whether decisions historically created or destroyed value

Forward Drivers (What Will Matter Most)
- Key factors that will shape outcomes over the next 3–5 years
- Be specific (not vague themes)

Key Risks & Uncertainties
- What could meaningfully change the trajectory of the business?
- What variables are hardest to predict?

Scenario Framing
- Upside scenario: what would need to go right?
- Base scenario: what likely happens
- Downside scenario: what breaks

Key Metrics to Watch
- List 5–8 critical indicators that signal whether the business is improving or deteriorating

Rules:
- Do NOT give buy/sell/hold recommendations
- Avoid generic summaries
- Focus on cause → effect → implication
- Prioritize insight over description
- Write with clarity, precision, and conviction
"""
        block = investor_block

    return f"""
You are an institutional-grade stock analysis assistant.
Use ONLY the information below.
Do not invent missing facts.
If data is unavailable, say that clearly.
Write in a serious, terminal-style tone.

{lens}

{shared}

Horizon-Specific Dataset:
{block}

Recent Headlines:
{headlines_text}

Additional Notes:
{notes if notes else "None."}

Also comment briefly on:
- where short-term flow disagrees with long-term fundamentals
- whether the stock seems overreacting or underreacting
- whether risk/reward currently looks better for a trade or an investment

{output}
"""

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("Control Panel")
ticker = st.sidebar.text_input("Ticker", "JPM").upper().strip()
horizon = st.sidebar.selectbox("Analysis Mode", ["Short-term", "Long-term"])
extra_notes = st.sidebar.text_area("Optional Notes / Research", "")
analyze = st.sidebar.button("Run Analysis", use_container_width=True)

# -----------------------------
# HEADER
# -----------------------------
st.title("Terminal Stock Analysis Agent")
st.caption("Multi-layer stock dashboard for traders and long-term investors.")

# -----------------------------
# LOAD DATA ONCE, STORE IN SESSION
# -----------------------------
if analyze:
    try:
        period, interval = timeframe_to_params("6M")
        stock = yf.Ticker(ticker)
        info = stock.info

        hist = stock.history(period=period, interval=interval, auto_adjust=False)
        if hist.empty:
            st.error("No price history found for this ticker.")
            st.stop()

        hist = hist.reset_index()
        time_col = "Datetime" if "Datetime" in hist.columns else "Date"
        hist = hist.rename(columns={time_col: "Time"})
        hist = add_technicals(hist)

        daily_hist = stock.history(period="1y", interval="1d", auto_adjust=False).reset_index()
        daily_hist = daily_hist.rename(columns={"Date": "Time"})
        daily_hist = add_technicals(daily_hist)

        current_price = safe_get(info, "currentPrice")
        previous_close = safe_get(info, "previousClose")
        day_change = None
        if is_num(current_price) and is_num(previous_close) and previous_close != 0:
            pct = (current_price / previous_close - 1) * 100
            sign = "+" if pct >= 0 else ""
            day_change = f"{sign}{pct:.2f}%"

        headlines = get_headlines(ticker, finnhub_key)

        st.session_state.analysis_result = {
            "ticker": ticker,
            "horizon": horizon,
            "info": info,
            "hist": hist,
            "daily_hist": daily_hist,
            "current_price": current_price,
            "day_change": day_change,
            "headlines": headlines,
            "extra_notes": extra_notes,
        }
    except Exception as e:
        st.error(f"Something went wrong: {e}")

# -----------------------------
# RENDER UI FROM SESSION DATA
# -----------------------------
data = st.session_state.analysis_result

if data is not None:
    try:
        ticker = data["ticker"]
        horizon = data["horizon"]
        info = data["info"]
        hist = data["hist"]
        daily_hist = data["daily_hist"]
        current_price = data["current_price"]
        day_change = data["day_change"]
        headlines = data["headlines"]
        extra_notes = data["extra_notes"]

        # TOP DASHBOARD
        row1 = st.columns(5)
        with row1[0]:
            render_stat_card("Price", fmt_price(current_price), day_change)
        with row1[1]:
            render_stat_card("Market Cap", fmt_billions(safe_get(info, "marketCap")))
        with row1[2]:
            render_stat_card("Volume", fmt_large_num(safe_get(info, "volume")))
        with row1[3]:
            render_stat_card("Trailing P/E", fmt_number(safe_get(info, "trailingPE")))
        with row1[4]:
            render_stat_card("Forward P/E", fmt_number(safe_get(info, "forwardPE")))

        row2 = st.columns(5)
        with row2[0]:
            render_stat_card("Price / Book", fmt_number(safe_get(info, "priceToBook")))
        with row2[1]:
            render_stat_card("Beta", fmt_number(safe_get(info, "beta")))
        with row2[2]:
            dy_raw = safe_get(info, "dividendYield")
            render_stat_card("Dividend Yield", fmt_dividend_yield(dy_raw))
        with row2[3]:
            render_stat_card("52W High", fmt_price(safe_get(info, "fiftyTwoWeekHigh")))
        with row2[4]:
            render_stat_card("52W Low", fmt_price(safe_get(info, "fiftyTwoWeekLow")))

        # TABS
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Overview", "Chart", "News", "AI Thesis", "Raw Data"
        ])

        # OVERVIEW TAB
        with tab1:
            left, right = st.columns([1.2, 1])

            with left:
                st.markdown('<div class="section-card">', unsafe_allow_html=True)
                st.subheader("Company Profile")
                st.write(f"**Company:** {safe_get(info, 'longName')}")
                st.write(f"**Sector:** {safe_get(info, 'sector')}")
                st.write(f"**Industry:** {safe_get(info, 'industry')}")
                st.write(f"**Exchange:** {safe_get(info, 'exchange')}")
                st.write(f"**Business Summary:** {safe_get(info, 'longBusinessSummary')}")
                peers = get_peer_list(info)
                st.write(f"**Peer Group:** {', '.join(peers) if peers else 'N/A'}")
                st.markdown('</div>', unsafe_allow_html=True)

            with right:
                st.markdown('<div class="section-card">', unsafe_allow_html=True)
                st.subheader("Shared Core Dataset")
                core = metric_snapshot(info)
                core_df = pd.DataFrame(core.items(), columns=["Metric", "Value"])
                st.dataframe(core_df, use_container_width=True, hide_index=True)
                st.markdown('</div>', unsafe_allow_html=True)

            st.subheader("Trader and Investor Lens")

            if horizon == "Short-term":
                last = daily_hist.iloc[-1]
                close = last["Close"]
                ma20 = last.get("MA20")
                ma50 = last.get("MA50")
                ma200 = last.get("MA200")
                atr = last.get("ATR14")
                rsi = last.get("RSI14")
                macd_hist = last.get("MACD_HIST")

                returns = compute_returns(daily_hist)
                bench = get_benchmark_returns("6M")
                rel_spy = relative_strength(returns.get("6M"), bench.get("SPY"))
                rel_qqq = relative_strength(returns.get("6M"), bench.get("QQQ"))

                st.markdown('<div class="section-card">', unsafe_allow_html=True)
                st.subheader("Trader Metrics")

                trend = trend_state(close, ma20, ma50, ma200)
                if "uptrend" in trend.lower():
                    trend_color = "#21c55d"
                elif "downtrend" in trend.lower():
                    trend_color = "#ef4444"
                else:
                    trend_color = "#f59e0b"
                st.markdown(
                    f"**Trend State:** <span style='color:{trend_color};font-weight:600;'>{trend}</span>",
                    unsafe_allow_html=True
                )

                rsi_val = rsi if is_num(rsi) else None
                if rsi_val is None:
                    rsi_color = "#d3deea"
                elif rsi_val > 70:
                    rsi_color = "#f59e0b"
                elif rsi_val < 30:
                    rsi_color = "#21c55d"
                else:
                    rsi_color = "#d3deea"
                st.markdown(
                    f"**RSI(14):** <span style='color:{rsi_color};'>{fmt_number(rsi)}</span>",
                    unsafe_allow_html=True
                )

                st.write(f"**ATR(14):** {fmt_number(atr)}")
                st.write(f"**MACD Histogram:** {fmt_number(macd_hist)}")

                rel_spy_color = "#21c55d" if is_num(rel_spy) and rel_spy > 0 else "#ef4444" if is_num(rel_spy) and rel_spy < 0 else "#d3deea"
                rel_qqq_color = "#21c55d" if is_num(rel_qqq) and rel_qqq > 0 else "#ef4444" if is_num(rel_qqq) and rel_qqq < 0 else "#d3deea"

                st.markdown(
                    f"**6M Relative Strength vs SPY:** <span style='color:{rel_spy_color};'>{fmt_percent_ratio(rel_spy) if rel_spy is not None else 'N/A'}</span>",
                    unsafe_allow_html=True
                )
                st.markdown(
                    f"**6M Relative Strength vs QQQ:** <span style='color:{rel_qqq_color};'>{fmt_percent_ratio(rel_qqq) if rel_qqq is not None else 'N/A'}</span>",
                    unsafe_allow_html=True
                )

                st.write(f"**Distance from 20DMA:** {fmt_percent_ratio(distance_from_ma(close, ma20))}")
                st.write(f"**Distance from 50DMA:** {fmt_percent_ratio(distance_from_ma(close, ma50))}")
                st.write(f"**Distance from 200DMA:** {fmt_percent_ratio(distance_from_ma(close, ma200))}")
                st.markdown('</div>', unsafe_allow_html=True)

            else:
                st.markdown('<div class="section-card">', unsafe_allow_html=True)
                st.subheader("Long-Term Investor Metrics")
                st.write(f"**Revenue Growth:** {fmt_percent_ratio(safe_get(info, 'revenueGrowth'))}")
                st.write(f"**Earnings Growth:** {fmt_percent_ratio(safe_get(info, 'earningsGrowth'))}")
                st.write(f"**ROE:** {fmt_percent_ratio(safe_get(info, 'returnOnEquity'))}")
                st.write(f"**Operating Margin:** {fmt_percent_ratio(safe_get(info, 'operatingMargins'))}")
                st.write(f"**Profit Margin:** {fmt_percent_ratio(safe_get(info, 'profitMargins'))}")
                st.write(f"**Free Cash Flow:** {fmt_billions(safe_get(info, 'freeCashflow'))}")
                st.write(f"**Operating Cash Flow:** {fmt_billions(safe_get(info, 'operatingCashflow'))}")
                st.write(f"**Total Debt:** {fmt_billions(safe_get(info, 'totalDebt'))}")
                st.write(f"**Cash:** {fmt_billions(safe_get(info, 'totalCash'))}")
                st.write(f"**Enterprise Value / EBITDA:** {fmt_number(safe_get(info, 'enterpriseToEbitda'))}")
                st.markdown('</div>', unsafe_allow_html=True)

        # CHART TAB
        with tab2:
            st.subheader("Candlestick Chart")

            chart_tf = st.selectbox(
                "Chart Timeframe",
                ["5D", "1M", "3M", "6M", "1Y", "5Y"],
                index=3
            )

            period_chart, interval_chart = timeframe_to_params(chart_tf)
            chart_hist = yf.Ticker(ticker).history(period=period_chart, interval=interval_chart, auto_adjust=False)

            if chart_hist.empty:
                st.error("No price history for this timeframe.")
            else:
                chart_hist = chart_hist.reset_index()
                time_col = "Datetime" if "Datetime" in chart_hist.columns else "Date"
                chart_hist = chart_hist.rename(columns={time_col: "Time"})
                fig = build_candlestick_chart(chart_hist, ticker, show_ma=False)
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("Price Action and Trend")
            returns = compute_returns(daily_hist)
            r1, r2, r3, r4, r5, r6 = st.columns(6)
            r1.metric("1D", fmt_percent_ratio(returns.get("1D")))
            r2.metric("5D", fmt_percent_ratio(returns.get("5D")))
            r3.metric("1M", fmt_percent_ratio(returns.get("1M")))
            r4.metric("3M", fmt_percent_ratio(returns.get("3M")))
            r5.metric("6M", fmt_percent_ratio(returns.get("6M")))
            r6.metric("YTD", fmt_percent_ratio(returns.get("YTD")))

            last = daily_hist.iloc[-1]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("MA20", fmt_price(last.get("MA20")))
            c2.metric("MA50", fmt_price(last.get("MA50")))
            c3.metric("MA200", fmt_price(last.get("MA200")))
            c4.metric("ATR(14)", fmt_number(last.get("ATR14")))

            c5, c6, c7, c8 = st.columns(4)
            c5.metric("RSI(14)", fmt_number(last.get("RSI14")))
            c6.metric("MACD", fmt_number(last.get("MACD")))
            c7.metric("MACD Signal", fmt_number(last.get("MACD_SIGNAL")))
            c8.metric("Distance to 50DMA", fmt_percent_ratio(distance_from_ma(last["Close"], last.get("MA50"))))

        # NEWS TAB
        with tab3:
            st.subheader("Current Company Headlines")
            if headlines:
                for item in headlines:
                    headline = item.get("headline", "No headline")
                    source = item.get("source", "Unknown source")
                    summary = item.get("summary", "")
                    url = item.get("url", "")
                    dt = unix_to_str(item.get("datetime", 0))

                    st.markdown(
                        f"""
                        <div class="news-card">
                            <div style="display:flex;justify-content:space-between;gap:16px;align-items:flex-start;">
                                <div style="font-size:1.04rem;font-weight:700;color:#f3f7fb;line-height:1.4;">
                                    {headline}
                                </div>
                                <div style="white-space:nowrap;color:#93a4b6;font-size:0.82rem;">
                                    {source}
                                </div>
                            </div>
                            <div style="margin-top:8px;color:#93a4b6;font-size:0.82rem;">
                                {dt}
                            </div>
                            <div style="margin-top:10px;color:#d3deea;font-size:0.94rem;line-height:1.5;">
                                {summary if summary else "No summary available."}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    if url:
                        st.markdown(f"[Open article]({url})")
            else:
                st.info("No news available. Add FINNHUB_API_KEY to enable company headlines.")

        # AI THESIS TAB (robust error handling)
        with tab4:
            st.subheader("AI Synthesis")

            last = daily_hist.iloc[-1]
            returns = compute_returns(daily_hist)
            bench = get_benchmark_returns("6M")

            trader_block = f"""
Trader Metrics:
- 1D Return: {returns.get("1D")}
- 5D Return: {returns.get("5D")}
- 1M Return: {returns.get("1M")}
- 3M Return: {returns.get("3M")}
- 6M Return: {returns.get("6M")}
- YTD Return: {returns.get("YTD")}
- Trend State: {trend_state(last['Close'], last.get('MA20'), last.get('MA50'), last.get('MA200'))}
- MA20: {last.get('MA20')}
- MA50: {last.get('MA50')}
- MA200: {last.get('MA200')}
- Distance from MA20: {distance_from_ma(last['Close'], last.get('MA20'))}
- Distance from MA50: {distance_from_ma(last['Close'], last.get('MA50'))}
- Distance from MA200: {distance_from_ma(last['Close'], last.get('MA200'))}
- ATR14: {last.get('ATR14')}
- RSI14: {last.get('RSI14')}
- MACD: {last.get('MACD')}
- MACD Signal: {last.get('MACD_SIGNAL')}
- MACD Histogram: {last.get('MACD_HIST')}
- Volume Today: {safe_get(info, 'volume')}
- Average Volume: {safe_get(info, 'averageVolume')}
- Relative Strength vs SPY (6M): {relative_strength(returns.get('6M'), bench.get('SPY'))}
- Relative Strength vs QQQ (6M): {relative_strength(returns.get('6M'), bench.get('QQQ'))}
- 52W High: {safe_get(info, 'fiftyTwoWeekHigh')}
- 52W Low: {safe_get(info, 'fiftyTwoWeekLow')}
"""

            investor_block = f"""
Long-Term Investor Metrics:
- Revenue Growth: {safe_get(info, 'revenueGrowth')}
- Earnings Growth: {safe_get(info, 'earningsGrowth')}
- ROE: {safe_get(info, 'returnOnEquity')}
- ROA: {safe_get(info, 'returnOnAssets')}
- Operating Margin: {safe_get(info, 'operatingMargins')}
- Profit Margin: {safe_get(info, 'profitMargins')}
- Gross Margin: {safe_get(info, 'grossMargins')}
- Free Cash Flow: {safe_get(info, 'freeCashflow')}
- Operating Cash Flow: {safe_get(info, 'operatingCashflow')}
- EBITDA: {safe_get(info, 'ebitda')}
- EV/EBITDA: {safe_get(info, 'enterpriseToEbitda')}
- Trailing PE: {safe_get(info, 'trailingPE')}
- Forward PE: {safe_get(info, 'forwardPE')}
- Price/Book: {safe_get(info, 'priceToBook')}
- Price/Sales: {safe_get(info, 'priceToSalesTrailing12Months')}
- Total Debt: {safe_get(info, 'totalDebt')}
- Total Cash: {safe_get(info, 'totalCash')}
- Debt/Equity: {safe_get(info, 'debtToEquity')}
- Shares Outstanding: {safe_get(info, 'sharesOutstanding')}
- Insider Ownership: {safe_get(info, 'heldPercentInsiders')}
- Institutional Ownership: {safe_get(info, 'heldPercentInstitutions')}
- Dividend Yield: {safe_get(info, 'dividendYield')}
- Analyst Coverage Count: {safe_get(info, 'numberOfAnalystOpinions')}
- Peer Group: {", ".join(get_peer_list(info)) if get_peer_list(info) else "N/A"}
"""

            headlines_text = "\n".join(
                [f"- {h.get('headline', 'No headline')} ({h.get('source', 'Unknown')})" for h in headlines]
            ) if headlines else "No recent headlines available."

            prompt = build_prompt_shared(
                info=info,
                trader_block=trader_block,
                investor_block=investor_block,
                headlines_text=headlines_text,
                horizon_choice=horizon,
                notes=extra_notes
            )

            try:
                response = requests.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {openrouter_key}",
                        "HTTP-Referer": "http://localhost:8501",
                        "X-Title": "Terminal Stock Analysis Agent",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": "openrouter/free",
                        "messages": [{"role": "user", "content": prompt}],
                    },
                    timeout=90,
                )

                if response.status_code != 200:
                    st.error(f"OpenRouter HTTP {response.status_code}: {response.text}")
                else:
                    if not response.text.strip():
                        st.error("OpenRouter returned an empty response.")
                    else:
                        try:
                            data = response.json()
                            if "choices" in data and len(data["choices"]) > 0:
                                report = data["choices"][0]["message"]["content"]
                                st.markdown('<div class="section-card">', unsafe_allow_html=True)
                                st.markdown(report)
                                st.markdown('</div>', unsafe_allow_html=True)
                            else:
                                st.error(f"OpenRouter error (no choices): {data}")
                        except Exception as json_err:
                            st.error(f"Failed to parse OpenRouter JSON: {json_err}\nRaw: {response.text[:500]}")
            except Exception as e:
                st.error(f"Error calling OpenRouter: {e}")

        # RAW DATA TAB
        with tab5:
            st.subheader("Raw Company Info")
            raw_df = pd.DataFrame(list(info.items()), columns=["Field", "Value"])
            st.dataframe(raw_df, use_container_width=True, height=600)

    except Exception as e:
        st.error(f"Something went wrong while rendering: {e}")
else:
    st.info("Enter a ticker and click Run Analysis to start.")
