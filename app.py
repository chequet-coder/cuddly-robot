# app.py
# Bloomberg-style interactive terminal in Streamlit:
# - Multi-pane layout with Plotly charts
# - Technicals: MAs, Bollinger Bands, RSI, MACD, Volume Profile (approx.)
# - Fundamentals snapshot (TTM + last FY)
# - Valuation: DCF, P/E, EV/EBITDA, P/S with sliders + Monte Carlo
# - Scenario panel & watchlist mini-terminal
# - No external services beyond yfinance

import os
import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objs as go
import streamlit as st

# ---------------------------- Page / Theme ---------------------------- #
st.set_page_config(
    page_title="Bloomberg-Style Terminal",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------- Utilities ---------------------------- #
@st.cache_data(show_spinner=False)
def fetch_price_data(ticker: str, start: datetime, end: datetime, interval: str = "1d") -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, interval=interval, auto_adjust=False, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    df.dropna(inplace=True)
    return df

@st.cache_data(show_spinner=False)
def fetch_ticker_obj(ticker: str):
    return yf.Ticker(ticker)

def safe_get(dct, key, default=None):
    try:
        v = dct.get(key, default)
        return default if v in (None, np.nan, float("nan")) else v
    except Exception:
        return default

def fmt_money(x, decimals=0):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    units = [("", 1), ("K", 1e3), ("M", 1e6), ("B", 1e9), ("T", 1e12)]
    sign = "-" if x < 0 else ""
    x = abs(x)
    for suffix, scale in reversed(units):
        if x >= scale:
            return f"{sign}{x/scale:.{decimals}f}{suffix}"
    return f"{sign}{x:.{decimals}f}"

def pct(x, decimals=1):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x*100:.{decimals}f}%"

def annualize_vol(daily_returns: pd.Series):
    return daily_returns.std() * np.sqrt(252)

def rsi(series: pd.Series, period: int = 14):
    delta = series.diff()
    up = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    down = -delta.clip(upper=0).ewm(alpha=1/period, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def bollinger_bands(series: pd.Series, window=20, num_std=2):
    ma = series.rolling(window).mean()
    std = series.rolling(window).std()
    upper = ma + num_std * std
    lower = ma - num_std * std
    return ma, upper, lower

def volume_profile(df: pd.DataFrame, bins: int = 24):
    if df.empty: 
        return pd.DataFrame()
    prices = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"]
    hist, edges = np.histogram(prices, bins=bins, weights=vol)
    centers = 0.5 * (edges[1:] + edges[:-1])
    return pd.DataFrame({"price": centers, "volume": hist})

# ---------------------------- Sidebar Controls ---------------------------- #
st.sidebar.title("🖥️ Bloomberg-Style Terminal")

default_ticker = st.sidebar.text_input("Ticker", value="AAPL", help="Enter a stock symbol (e.g., AAPL, MSFT, PLTR)").upper()
period_choice = st.sidebar.selectbox(
    "Period",
    ["1y", "2y", "5y", "10y", "YTD", "Custom"],
    index=0
)

if period_choice == "Custom":
    start_date = st.sidebar.date_input("Start", datetime.now() - timedelta(days=365))
    end_date = st.sidebar.date_input("End", datetime.now())
else:
    today = datetime.now()
    if period_choice == "1y":
        start_date, end_date = today - timedelta(days=365), today
    elif period_choice == "2y":
        start_date, end_date = today - timedelta(days=365*2), today
    elif period_choice == "5y":
        start_date, end_date = today - timedelta(days=365*5), today
    elif period_choice == "10y":
        start_date, end_date = today - timedelta(days=365*10), today
    elif period_choice == "YTD":
        start_date, end_date = datetime(today.year, 1, 1), today

interval = st.sidebar.selectbox("Interval", ["1d", "1h", "30m", "15m", "5m"], index=0)

# Valuation Defaults (can be adjusted in Valuation tab)
st.sidebar.markdown("---")
st.sidebar.caption("Valuation Defaults")
wacc_default = st.sidebar.slider("WACC (Discount Rate)", 4.0, 16.0, 9.0, 0.25) / 100
tg_default = st.sidebar.slider("Terminal Growth", 0.0, 5.0, 2.0, 0.25) / 100
years_default = st.sidebar.slider("Projection Years", 3, 10, 5, 1)

# Watchlist mini-terminal
st.sidebar.markdown("---")
watchlist = st.sidebar.text_area(
    "Watchlist (comma-separated)",
    value="AAPL, MSFT, NVDA, AMZN, PLTR"
)

# ---------------------------- Data Fetch ---------------------------- #
ticker = default_ticker
tkr = fetch_ticker_obj(ticker)

price_df = fetch_price_data(ticker, start=start_date, end=end_date, interval=interval)
if price_df.empty:
    st.warning("No price data found. Try a different ticker or date range.")
    st.stop()

fast = {}
try:
    fast = tkr.fast_info or {}
except Exception:
    fast = {}

info = {}
try:
    info = tkr.info or {}
except Exception:
    info = {}

# Financial statements
@st.cache_data(show_spinner=False)
def fetch_fins(tkr_obj):
    try:
        bs = tkr_obj.balance_sheet or pd.DataFrame()
    except Exception:
        bs = pd.DataFrame()
    try:
        cf = tkr_obj.cashflow or pd.DataFrame()
    except Exception:
        cf = pd.DataFrame()
    try:
        isf = tkr_obj.financials or pd.DataFrame()
    except Exception:
        isf = pd.DataFrame()
    try:
        q_is = tkr_obj.quarterly_financials or pd.DataFrame()
    except Exception:
        q_is = pd.DataFrame()
    return bs, cf, isf, q_is

bs, cf, isf, q_is = fetch_fins(tkr)

# Pull commonly used fields with fallbacks
last_close = price_df["Close"].iloc[-1]
fifty_two_w_high = price_df["High"].rolling(window=len(price_df)).max().iloc[-1]
fifty_two_w_low  = price_df["Low"].rolling(window=len(price_df)).min().iloc[-1]

shares_out = safe_get(fast, "shares_outstanding", safe_get(info, "sharesOutstanding"))
market_cap = safe_get(fast, "market_cap", safe_get(info, "marketCap"))
beta = safe_get(info, "beta", 1.0)
sector = safe_get(info, "sector", "—")
industry = safe_get(info, "industry", "—")
company_name = safe_get(info, "shortName", ticker)

# Approx net debt from BS (last column is most recent)
def bs_field(frame: pd.DataFrame, label: str):
    try:
        if label in frame.index:
            return float(frame.loc[label].dropna().iloc[0])
    except Exception:
        pass
    return None

total_debt = bs_field(bs, "Total Debt")
cash_st = bs_field(bs, "Cash And Cash Equivalents")
net_debt = None
if total_debt is not None and cash_st is not None:
    net_debt = total_debt - cash_st

# TTM proxies
def is_field(frame: pd.DataFrame, label: str):
    try:
        if label in frame.index:
            return float(frame.loc[label].dropna().iloc[0])
    except Exception:
        pass
    return None

ttm_revenue = safe_get(info, "totalRevenue", is_field(isf, "Total Revenue"))
ttm_ebit = is_field(isf, "Ebit")
d_and_a = is_field(cf, "Depreciation")
capex = is_field(cf, "Capital Expenditure")
oper_income = is_field(isf, "Operating Income")
if ttm_ebit is None and oper_income is not None:
    ttm_ebit = oper_income

# ---------------------------- Header / KPIs ---------------------------- #
top_l, top_m, top_r = st.columns([2, 3, 2])
with top_l:
    st.markdown(f"### {company_name} ({ticker})")
    st.caption(f"Sector: {sector} | Industry: {industry}")
with top_m:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Price", f"${last_close:,.2f}")
    k2.metric("52W High", f"${fifty_two_w_high:,.2f}")
    k3.metric("52W Low", f"${fifty_two_w_low:,.2f}")
    k4.metric("β (Beta)", f"{beta:.2f}" if isinstance(beta, (int, float)) else "—")
with top_r:
    st.metric("Market Cap", fmt_money(market_cap))
    st.metric("Shares Out", fmt_money(shares_out))
    st.metric("Net Debt", fmt_money(net_debt))

st.markdown("---")

# ---------------------------- Tabs ---------------------------- #
tab_overview, tab_chart, tab_technicals, tab_fund, tab_val, tab_watch = st.tabs(
    ["Overview", "Chart", "Technicals", "Fundamentals", "Valuation", "Watchlist"]
)

# ---------------------------- Overview ---------------------------- #
with tab_overview:
    colL, colR = st.columns([3, 2], gap="large")

    with colL:
        # Main price + MAs + BB
        close = price_df["Close"]
        ma20, upper, lower = bollinger_bands(close, window=20, num_std=2)
        ma50 = close.rolling(50).mean()
        ma200 = close.rolling(200).mean()

        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=price_df.index,
            open=price_df["Open"], high=price_df["High"],
            low=price_df["Low"], close=price_df["Close"],
            name="OHLC"
        ))
        fig.add_trace(go.Scatter(x=price_df.index, y=ma20, name="MA20"))
        fig.add_trace(go.Scatter(x=price_df.index, y=ma50, name="MA50"))
        fig.add_trace(go.Scatter(x=price_df.index, y=ma200, name="MA200"))
        fig.add_trace(go.Scatter(x=price_df.index, y=upper, name="Upper BB", line=dict(dash="dot")))
        fig.add_trace(go.Scatter(x=price_df.index, y=lower, name="Lower BB", line=dict(dash="dot")))
        fig.update_layout(height=520, xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)

    with colR:
        returns = close.pct_change().dropna()
        st.subheader("Return & Risk")
        r1, r2 = st.columns(2)
        r1.metric("Daily Mean Return", f"{returns.mean()*100:.2f}%")
        r2.metric("Annualized Vol", f"{annualize_vol(returns)*100:.2f}%")

        st.subheader("Volume Profile (Approx.)")
        vp = volume_profile(price_df, bins=24)
        if not vp.empty:
            vfig = go.Figure()
            vfig.add_trace(go.Bar(x=vp["volume"], y=vp["price"], orientation="h", name="Volume"))
            vfig.update_layout(height=300, yaxis_title="Price", xaxis_title="Volume")
            st.plotly_chart(vfig, use_container_width=True)
        else:
            st.info("Insufficient data for volume profile.")

# ---------------------------- Chart ---------------------------- #
with tab_chart:
    st.subheader("Interactive Price Chart")
    chart_cols = st.multiselect("Overlay", ["MA20", "MA50", "MA200", "BB", "VWAP"], default=["MA20", "MA50"])
    fig2 = go.Figure()
    fig2.add_trace(go.Candlestick(
        x=price_df.index,
        open=price_df["Open"], high=price_df["High"],
        low=price_df["Low"], close=price_df["Close"], name="OHLC"
    ))

    close = price_df["Close"]
    ma20 = close.rolling(20).mean()
    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()
    typical = (price_df["High"] + price_df["Low"] + price_df["Close"]) / 3
    vwap = (typical * price_df["Volume"]).cumsum() / price_df["Volume"].cumsum()
    upper = lower = None
    if "BB" in chart_cols:
        _, upper, lower = bollinger_bands(close)

    if "MA20" in chart_cols: fig2.add_trace(go.Scatter(x=price_df.index, y=ma20, name="MA20"))
    if "MA50" in chart_cols: fig2.add_trace(go.Scatter(x=price_df.index, y=ma50, name="MA50"))
    if "MA200" in chart_cols: fig2.add_trace(go.Scatter(x=price_df.index, y=ma200, name="MA200"))
    if "BB" in chart_cols:
        fig2.add_trace(go.Scatter(x=price_df.index, y=upper, name="Upper BB", line=dict(dash="dot")))
        fig2.add_trace(go.Scatter(x=price_df.index, y=lower, name="Lower BB", line=dict(dash="dot")))
    if "VWAP" in chart_cols: fig2.add_trace(go.Scatter(x=price_df.index, y=vwap, name="VWAP"))

    fig2.update_layout(height=650, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Volume")
    vol_fig = go.Figure()
    vol_fig.add_trace(go.Bar(x=price_df.index, y=price_df["Volume"], name="Volume"))
    vol_fig.update_layout(height=200, xaxis_rangeslider_visible=False)
    st.plotly_chart(vol_fig, use_container_width=True)

# ---------------------------- Technicals ---------------------------- #
with tab_technicals:
    st.subheader("Momentum & Oscillators")
    close = price_df["Close"]
    rsi_series = rsi(close, period=14)
    macd_line, signal_line, hist = macd(close)

    c1, c2 = st.columns(2)
    with c1:
        rsi_fig = go.Figure()
        rsi_fig.add_trace(go.Scatter(x=rsi_series.index, y=rsi_series, name="RSI(14)"))
        rsi_fig.add_hline(y=70, line_dash="dot")
        rsi_fig.add_hline(y=30, line_dash="dot")
        rsi_fig.update_layout(height=300, yaxis_title="RSI")
        st.plotly_chart(rsi_fig, use_container_width=True)

        st.caption("RSI > 70: overbought | RSI < 30: oversold")

    with c2:
        macd_fig = go.Figure()
        macd_fig.add_trace(go.Scatter(x=macd_line.index, y=macd_line, name="MACD"))
        macd_fig.add_trace(go.Scatter(x=signal_line.index, y=signal_line, name="Signal"))
        macd_fig.add_trace(go.Bar(x=hist.index, y=hist, name="Histogram"))
        macd_fig.update_layout(height=300, yaxis_title="MACD")
        st.plotly_chart(macd_fig, use_container_width=True)

    st.subheader("Return Distribution")
    rets = close.pct_change().dropna()
    hfig = go.Figure()
    hist_vals, bins = np.histogram(rets, bins=50)
    hfig.add_trace(go.Bar(x=bins[:-1], y=hist_vals, name="Daily Returns"))
    hfig.update_layout(height=280, xaxis_title="Daily Return", yaxis_title="Frequency")
    st.plotly_chart(hfig, use_container_width=True)

# ---------------------------- Fundamentals ---------------------------- #
with tab_fund:
    st.subheader("Snapshot (TTM / Latest)")
    # Construct basic table
    rows = []
    rows.append(("Market Cap", fmt_money(market_cap), "—"))
    rows.append(("Revenue (TTM)", fmt_money(ttm_revenue), "Income Statement"))
    rows.append(("EBIT (TTM)", fmt_money(ttm_ebit), "Income Statement"))
    rows.append(("D&A (TTM)", fmt_money(d_and_a), "Cash Flow"))
    rows.append(("CapEx (TTM)", fmt_money(capex), "Cash Flow"))
    rows.append(("Total Debt", fmt_money(total_debt), "Balance Sheet"))
    rows.append(("Cash & Equivalents", fmt_money(cash_st), "Balance Sheet"))
    rows.append(("Net Debt", fmt_money(net_debt), "Balance Sheet"))

    snap_df = pd.DataFrame(rows, columns=["Metric", "Value", "Source"])
    st.dataframe(snap_df, use_container_width=True, height=300)

    st.subheader("Statements (Most Recent Column)")
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Income Statement")
        st.dataframe(isf, use_container_width=True, height=300)
        st.caption("Cash Flow")
        st.dataframe(cf, use_container_width=True, height=300)
    with c2:
        st.caption("Balance Sheet")
        st.dataframe(bs, use_container_width=True, height=300)
        st.caption("Quarterly Financials")
        st.dataframe(q_is, use_container_width=True, height=300)

# ---------------------------- Valuation ---------------------------- #
with tab_val:
    st.subheader("Valuation Models")
    v_left, v_right = st.columns([2, 1], gap="large")

    # ---------------- DCF Inputs ---------------- #
    with v_right:
        st.markdown("**DCF Assumptions**")
        base_rev = st.number_input("Base Revenue (TTM)", value=float(ttm_revenue or 1.0), step=1e6, format="%.0f")
        growth = st.slider("Revenue CAGR (Years 1-5)", 0.0, 40.0, 12.0, 0.5) / 100
        ebit_margin = st.slider("EBIT Margin (steady-state)", 0.0, 40.0, 18.0, 0.5) / 100
        tax_rate = st.slider("Tax Rate", 0.0, 35.0, 15.0, 0.5) / 100
        da_pct = st.slider("D&A (% of Revenue)", 0.0, 10.0, 3.0, 0.25) / 100
        capex_pct = st.slider("CapEx (% of Revenue)", 0.0, 12.0, 4.0, 0.25) / 100
        nwc_pct = st.slider("ΔNWC (% of ΔRevenue)", -5.0, 10.0, 2.0, 0.25) / 100

        years = st.slider("Projection Years", 3, 10, years_default, 1)
        wacc = st.slider("WACC", 4.0, 16.0, float(wacc_default*100), 0.25) / 100
        tg = st.slider("Terminal Growth", 0.0, 5.0, float(tg_default*100), 0.25) / 100

        st.markdown("**Multiples Assumptions**")
        pe_multiple = st.slider("P/E Multiple", 5.0, 60.0, 22.0, 0.5)
        ev_ebitda_multiple = st.slider("EV/EBITDA Multiple", 4.0, 40.0, 16.0, 0.5)
        ps_multiple = st.slider("P/S Multiple", 0.5, 30.0, 6.0, 0.5)

        mc_sims = st.number_input("Monte Carlo Sims", min_value=200, max_value=5000, value=1000, step=100)
        mc_vol = st.slider("Growth Volatility (±%)", 0.0, 30.0, 8.0, 0.5) / 100
        run_mc = st.checkbox("Run Monte Carlo")

    # ---------------- DCF Engine ---------------- #
    with v_left:
        st.markdown("**Discounted Cash Flow (FCFF → EV → Equity → Price)**")

        years_arr = np.arange(1, years + 1)
        rev = [base_rev]
        for _ in years_arr:
            rev.append(rev[-1] * (1 + growth))
        rev = rev[1:]

        ebit = np.array(rev) * ebit_margin
        tax = ebit * tax_rate
        nopat = ebit - tax
        da = np.array(rev) * da_pct
        capex_proj = np.array(rev) * capex_pct
        d_revenue = np.diff([base_rev] + rev).tolist()
        d_revenue = np.array(d_revenue)
        d_nwc = d_revenue * nwc_pct
        fcf = nopat + da - capex_proj - d_nwc

        disc = np.array([(1 / ((1 + wacc) ** t)) for t in years_arr])
        pv_fcf = fcf * disc

        # Terminal value on year N (Gordon on next year's FCF proxy using steady-state)
        tv = (fcf[-1] * (1 + tg)) / (wacc - tg) if wacc > tg else np.nan
        pv_tv = tv * disc[-1]

        ev = np.nansum(pv_fcf) + (pv_tv if not np.isnan(pv_tv) else 0)

        if net_debt is None:
            # fallback: approximate from market cap & enterprise value ratio if available
            net_debt_used = 0.0
        else:
            net_debt_used = net_debt

        equity_value = ev - net_debt_used
        if shares_out and shares_out > 0:
            dcf_price = equity_value / shares_out
        else:
            dcf_price = np.nan

        # Table display
        dcf_tbl = pd.DataFrame({
            "Year": years_arr,
            "Revenue": rev,
            "EBIT": ebit,
            "NOPAT": nopat,
            "D&A": da,
            "CapEx": -capex_proj,
            "ΔNWC": -d_nwc,
            "FCF": fcf,
            "Disc FCF": pv_fcf
        })
        st.dataframe(dcf_tbl.style.format({
            "Revenue": "{:,.0f}", "EBIT": "{:,.0f}", "NOPAT": "{:,.0f}",
            "D&A": "{:,.0f}", "CapEx": "{:,.0f}", "ΔNWC": "{:,.0f}",
            "FCF": "{:,.0f}", "Disc FCF": "{:,.0f}"
        }), use_container_width=True, height=300)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Enterprise Value (DCF)", fmt_money(ev))
        k2.metric("Equity Value", fmt_money(equity_value))
        k3.metric("DCF Implied Price", f"${dcf_price:,.2f}" if not np.isnan(dcf_price) else "—")
        k4.metric("Upside vs. Last", f"{(dcf_price/last_close - 1)*100:,.1f}%" if not np.isnan(dcf_price) else "—")

        # Chart: FCF + PV FCF
        ffig = go.Figure()
        ffig.add_trace(go.Bar(x=years_arr, y=fcf, name="FCF"))
        ffig.add_trace(go.Bar(x=years_arr, y=pv_fcf, name="PV FCF"))
        ffig.update_layout(barmode="group", height=300, xaxis_title="Year", yaxis_title="USD")
        st.plotly_chart(ffig, use_container_width=True)

        # Monte Carlo on revenue growth
        if run_mc:
            sims = []
            for _ in range(int(mc_sims)):
                # simulate growth path around base 'growth'
                shocks = np.random.normal(loc=0, scale=mc_vol, size=years)
                g_path = (1 + growth + shocks).clip(0.0, None)
                rev_sim = [base_rev]
                for g in g_path:
                    rev_sim.append(rev_sim[-1] * g)
                rev_sim = np.array(rev_sim[1:])
                ebit_s = rev_sim * ebit_margin
                nopat_s = ebit_s - ebit_s * tax_rate
                da_s = rev_sim * da_pct
                capex_s = rev_sim * capex_pct
                d_rev_s = np.diff(np.concatenate([[base_rev], rev_sim]))
                d_nwc_s = d_rev_s * nwc_pct
                fcf_s = nopat_s + da_s - capex_s - d_nwc_s
                disc_s = np.array([(1 / ((1 + wacc) ** t)) for t in years_arr])
                pv_fcf_s = fcf_s * disc_s
                tv_s = (fcf_s[-1] * (1 + tg)) / (wacc - tg) if wacc > tg else np.nan
                pv_tv_s = tv_s * disc_s[-1]
                ev_s = np.nansum(pv_fcf_s) + (pv_tv_s if not np.isnan(pv_tv_s) else 0)
                eq_s = ev_s - (net_debt_used or 0.0)
                price_s = eq_s / shares_out if shares_out else np.nan
                sims.append(price_s)
            sims = np.array([s for s in sims if not np.isnan(s)])
            if sims.size > 0:
                lq, med, uq = np.percentile(sims, [25, 50, 75])
                s1, s2, s3 = st.columns(3)
                s1.metric("MC P25", f"${lq:,.2f}")
                s2.metric("MC Median", f"${med:,.2f}")
                s3.metric("MC P75", f"${uq:,.2f}")

                dist_fig = go.Figure()
                hist_vals, bins = np.histogram(sims, bins=40)
                dist_fig.add_trace(go.Bar(x=bins[:-1], y=hist_vals, name="DCF Price Sims"))
                dist_fig.add_vline(x=float(med), line_dash="dash")
                dist_fig.update_layout(height=280, xaxis_title="Price", yaxis_title="Freq")
                st.plotly_chart(dist_fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Relative Valuation")

    # Compute trailing earnings & EBITDA approximations from statements
    net_income = is_field(isf, "Net Income")
    ebitda = None
    if ttm_ebit is not None and d_and_a is not None:
        ebitda = ttm_ebit + d_and_a

    rel_l, rel_r, rel_s = st.columns(3)
    # P/E → Price
    pe_implied = np.nan
    if net_income and shares_out and net_income > 0:
        eps = net_income / shares_out
        pe_implied = eps * pe_multiple

    # EV/EBITDA → EV → Equity → Price
    ev_ebitda_price = np.nan
    if ebitda and ebitda > 0 and shares_out:
        ev_from_mult = ebitda * ev_ebitda_multiple
        eq_from_mult = ev_from_mult - (net_debt or 0.0)
        ev_ebitda_price = eq_from_mult / shares_out

    # P/S → Price
    ps_price = np.nan
    if ttm_revenue and ttm_revenue > 0 and shares_out:
        sales_per_share = ttm_revenue / shares_out
        ps_price = sales_per_share * ps_multiple

    rel_l.metric("P/E Implied Price", f"${pe_implied:,.2f}" if not np.isnan(pe_implied) else "—")
    rel_r.metric("EV/EBITDA Implied Price", f"${ev_ebitda_price:,.2f}" if not np.isnan(ev_ebitda_price) else "—")
    rel_s.metric("P/S Implied Price", f"${ps_price:,.2f}" if not np.isnan(ps_price) else "—")

    comp_tbl = pd.DataFrame([
        ["Last Close", last_close, "—"],
        ["DCF Implied", dcf_price if not np.isnan(dcf_price) else None, "FCFF → DCF"],
        ["P/E Implied", pe_implied if not np.isnan(pe_implied) else None, f"P/E = {pe_multiple:.1f}x"],
        ["EV/EBITDA Implied", ev_ebitda_price if not np.isnan(ev_ebitda_price) else None, f"EV/EBITDA = {ev_ebitda_multiple:.1f}x"],
        ["P/S Implied", ps_price if not np.isnan(ps_price) else None, f"P/S = {ps_multiple:.1f}x"],
    ], columns=["Model", "Price", "Notes"])
    st.dataframe(comp_tbl.style.format({"Price": "${:,.2f}"}), use_container_width=True, height=210)

# ---------------------------- Watchlist ---------------------------- #
with tab_watch:
    st.subheader("Mini Terminal")
    wl = [w.strip().upper() for w in watchlist.split(",") if w.strip()]
    if not wl:
        st.info("Add tickers to your watchlist in the sidebar.")
    else:
        rows = []
        for tk in wl:
            try:
                finfo = yf.Ticker(tk).fast_info or {}
            except Exception:
                finfo = {}
            price = safe_get(finfo, "last_price", None)
            day_high = safe_get(finfo, "day_high", None)
            day_low = safe_get(finfo, "day_low", None)
            prev_close = safe_get(finfo, "previous_close", None)
            chg = (price/prev_close - 1.0) if price and prev_close else None
            mcap = safe_get(finfo, "market_cap", None)

            rows.append([tk,
                         f"${price:,.2f}" if price else "—",
                         f"{(chg*100):.2f}%" if chg is not None else "—",
                         f"${day_high:,.2f}" if day_high else "—",
                         f"${day_low:,.2f}" if day_low else "—",
                         fmt_money(mcap)])
        wl_df = pd.DataFrame(rows, columns=["Ticker", "Price", "Δ%", "Day High", "Day Low", "Market Cap"])
        st.dataframe(wl_df, use_container_width=True, height=320)

        st.subheader("Quick Compare (Normalized)")
        compare = st.multiselect("Select up to 6 for comparison", wl, default=wl[: min(4, len(wl))])
        if compare:
            comp_fig = go.Figure()
            for tk in compare:
                dfc = fetch_price_data(tk, start=start_date, end=end_date, interval="1d")
                if dfc.empty: 
                    continue
                norm = dfc["Close"] / dfc["Close"].iloc[0]
                comp_fig.add_trace(go.Scatter(x=norm.index, y=norm, name=tk))
            comp_fig.update_layout(height=420, yaxis_title="Normalized (1.0 = start)")
            st.plotly_chart(comp_fig, use_container_width=True)
