import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm

# --- Page Config ---
st.set_page_config(page_title="Delta Hedging Simulator", layout="wide")
st.title("Dynamic 'Greeks' Hedging Simulator")
st.markdown("""
**The Scenario:** You are a Market Maker. You have sold (shorted) a Call Option to a client. 
To protect yourself, you hedge by buying stock (Delta Hedging). This simulation tracks your P&L as the stock moves,
showing how **Gamma** (curvature) and **Theta** (time decay) fight against each other.
""")

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Option Parameters")
    S0 = st.number_input("Initial Stock Price ($)", value=100.0)
    K = st.number_input("Strike Price ($)", value=100.0)
    T_days = st.number_input("Days to Maturity", value=30)
    vol = st.number_input("Implied Volatility (%, Pricing)", value=20.0) / 100
    r = st.number_input("Risk-Free Rate (%)", value=2.0) / 100

    st.header("Simulation Settings")
    n_steps = st.slider("Simulation Steps (Days)", 10, T_days, 20)
    vol_realized = st.number_input("Realized Volatility (%)", value=20.0, help="Actual volatility of the stock path. If higher than implied vol, you lose money on Gamma.") / 100
    
    rehedge_freq = st.selectbox("Re-hedging Frequency", ["Daily", "Every 5 Days", "Never"])
    
    run_sim = st.button("Run Simulation", type="primary")

# --- Black-Scholes Functions ---
def d1_d2(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2

def bs_call_price(S, K, T, r, sigma):
    if T <= 0: return max(S - K, 0)
    d1, d2 = d1_d2(S, K, T, r, sigma)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def bs_delta(S, K, T, r, sigma):
    if T <= 0: return 1.0 if S > K else 0.0
    d1, _ = d1_d2(S, K, T, r, sigma)
    return norm.cdf(d1)

def bs_gamma(S, K, T, r, sigma):
    if T <= 0: return 0
    d1, _ = d1_d2(S, K, T, r, sigma)
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))

def bs_theta(S, K, T, r, sigma):
    if T <= 0: return 0
    d1, d2 = d1_d2(S, K, T, r, sigma)
    term1 = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
    term2 = -r * K * np.exp(-r * T) * norm.cdf(d2)
    return term1 + term2

# --- Simulation Engine ---
if run_sim:
    # Setup Time Grid
    dt = (T_days / 365) / n_steps
    time_grid = np.linspace(0, T_days / 365, n_steps + 1)
    
    # Generate Stock Path (Geometric Brownian Motion)
    # Using realized volatility for the path, but implied vol for pricing/hedging
    S = np.zeros(n_steps + 1)
    S[0] = S0
    np.random.seed(42) # Fixed seed for reproducibility
    Z = np.random.normal(0, 1, n_steps)
    
    for i in range(n_steps):
        S[i+1] = S[i] * np.exp((r - 0.5 * vol_realized**2) * dt + vol_realized * np.sqrt(dt) * Z[i])

    # Arrays to store simulation data
    history = []
    
    # Initial Setup
    # Short 1 Call Option
    init_call_price = bs_call_price(S0, K, T_days/365, r, vol)
    cash = init_call_price # We received premium
    
    # Initial Hedge (Delta Neutral)
    curr_delta = bs_delta(S0, K, T_days/365, r, vol)
    shares_held = curr_delta
    cash -= shares_held * S0 # Cost to buy shares
    
    # Run Simulation Loop
    for i in range(n_steps + 1):
        t_current = time_grid[i]
        T_remaining = (T_days / 365) - t_current
        
        # Market Data
        S_curr = S[i]
        
        # Option Valuation (Mark to Market)
        call_price = bs_call_price(S_curr, K, T_remaining, r, vol)
        
        # Greeks Calculation
        delta = bs_delta(S_curr, K, T_remaining, r, vol)
        gamma = bs_gamma(S_curr, K, T_remaining, r, vol)
        theta = bs_theta(S_curr, K, T_remaining, r, vol)
        
        # P&L Calculation
        # Portfolio Value = Cash + Stock Value - Option Liability
        if i > 0:
            # Apply risk-free rate to cash
            cash *= np.exp(r * dt)
        
        port_value = cash + (shares_held * S_curr) - call_price
        
        # Store Data
        history.append({
            "Step": i,
            "Stock Price": S_curr,
            "Option Price": call_price,
            "Portfolio Value": port_value,
            "Delta": delta,
            "Gamma": gamma,
            "Theta": theta,
            "Shares Held": shares_held
        })

        # Re-hedging Logic
        should_rehedge = False
        if rehedge_freq == "Daily":
            should_rehedge = True
        elif rehedge_freq == "Every 5 Days" and i % 5 == 0 and i > 0:
            should_rehedge = True
        
        # Don't rehedge on the very last step, just liquidate/expire
        if i < n_steps and should_rehedge:
            new_delta = delta
            diff = new_delta - shares_held
            shares_held = new_delta # Update position
            cash -= diff * S_curr # Pay/Receive cash for stock diff

    df = pd.DataFrame(history)
    df["PnL"] = df["Portfolio Value"] - df["Portfolio Value"].iloc[0]

    # --- Visuals ---
    
    # Layout with Tabs
    tab1, tab2 = st.tabs(["Performance Dashboard", "Greeks & Mechanics"])
    
    with tab1:
        st.subheader("Hedging Performance")
        
        col1, col2, col3 = st.columns(3)
        final_pnl = df["PnL"].iloc[-1]
        color = "green" if final_pnl >= 0 else "red"
        col1.metric("Final P&L", f"${final_pnl:.2f}")
        col2.metric("Realized Vol", f"{vol_realized*100:.1f}%")
        col3.metric("Implied Vol (Priced)", f"{vol*100:.1f}%")

        # PnL Chart
        fig_pnl = go.Figure()
        fig_pnl.add_trace(go.Scatter(x=df["Step"], y=df["PnL"], mode='lines', name='Total P&L', line=dict(color=color, width=3)))
        fig_pnl.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_pnl.update_layout(title="Cumulative P&L Over Time", xaxis_title="Time Steps", yaxis_title="Profit/Loss ($)")
        st.plotly_chart(fig_pnl, use_container_width=True)
        
        st.info("""
        **Interpretation:**
        * If **Realized Vol < Implied Vol**, you generally make money (Theta profits > Gamma losses).
        * If **Realized Vol > Implied Vol**, you generally lose money (Gamma losses > Theta profits).
        * **Re-hedging Frequency** affects how closely you track the theoretical P&L.
        """)

    with tab2:
        colA, colB = st.columns(2)
        
        with colA:
            # Stock Price vs Delta
            fig_dual = go.Figure()
            fig_dual.add_trace(go.Scatter(x=df["Step"], y=df["Stock Price"], name="Stock Price", line=dict(color='blue')))
            fig_dual.add_trace(go.Scatter(x=df["Step"], y=df["Delta"], name="Delta (Hedge Ratio)", yaxis="y2", line=dict(color='orange', dash='dot')))
            
            fig_dual.update_layout(
                title="Stock Price vs. Hedge Ratio (Delta)",
                yaxis=dict(title="Stock Price"),
                yaxis2=dict(title="Delta", overlaying="y", side="right")
            )
            st.plotly_chart(fig_dual, use_container_width=True)
            
        with colB:
            # Gamma vs Theta
            fig_greeks = go.Figure()
            fig_greeks.add_trace(go.Scatter(x=df["Step"], y=df["Gamma"], name="Gamma", line=dict(color='purple')))
            fig_greeks.add_trace(go.Scatter(x=df["Step"], y=df["Theta"], name="Theta", yaxis="y2", line=dict(color='teal')))
            
            fig_greeks.update_layout(
                title="Gamma vs. Theta Exposure",
                yaxis=dict(title="Gamma"),
                yaxis2=dict(title="Theta", overlaying="y", side="right")
            )
            st.plotly_chart(fig_greeks, use_container_width=True)

        st.dataframe(df.round(4))
