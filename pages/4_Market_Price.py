import altair as alt
import streamlit as st

from utils.market import (
    commodities,
    filter_prices,
    load_market_data,
    state_averages,
    states_for,
    top_markets,
)

st.set_page_config(page_title="Market Price Tracker", page_icon="📈", layout="wide")

st.title("📈 Mandi Price Tracker")
st.caption("Prices are in ₹ per quintal (100 kg), as reported by each market.")

df = load_market_data()
if df.empty:
    st.warning("Market data could not be loaded.")
    st.stop()

snapshot_dates = df["Arrival_Date"].dropna().dt.strftime("%d %b %Y").unique().tolist()
if len(snapshot_dates) == 1:
    st.info(f"📅 This is a **single-day snapshot ({snapshot_dates[0]})**, so it compares markets, not price over time.")
n_states = df["State"].nunique()
top_state = df["State"].value_counts(normalize=True).iloc[0]
if top_state > 0.5:
    st.caption(
        f"Note: {df['State'].value_counts().index[0]} accounts for {top_state:.0%} of the {len(df):,} records, "
        f"so other states ({n_states - 1}) have thinner coverage."
    )

# ---------------- Filters ----------------
items = commodities(df)
default_idx = items.index("Wheat") if "Wheat" in items else 0
c1, c2 = st.columns(2)
commodity = c1.selectbox("Commodity", items, index=default_idx)
state_choice = c2.selectbox("State", ["All states"] + states_for(df, commodity))
state = None if state_choice == "All states" else state_choice

sub = filter_prices(df, commodity, state)
if sub.empty:
    st.warning("No price records for this selection.")
    st.stop()

# ---------------- Headline numbers ----------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Markets reporting", f"{sub['Market'].nunique():,}")
m2.metric("Average modal price", f"₹{sub['Modal_Price'].mean():,.0f}")
m3.metric("Lowest modal price", f"₹{sub['Modal_Price'].min():,.0f}")
m4.metric("Highest modal price", f"₹{sub['Modal_Price'].max():,.0f}")
st.caption("*Modal price* is the price at which most of the produce sold that day.")

# ---------------- Where is the price highest? ----------------
st.subheader(f"🏆 Where {commodity} is fetching the best price")
best = top_markets(sub, n=10)
chart = (
    alt.Chart(best)
    .mark_bar()
    .encode(
        x=alt.X("Modal_Price:Q", title="Modal price (₹/quintal)"),
        y=alt.Y("Label:N", sort="-x", title=None),
        tooltip=[
            alt.Tooltip("Market:N"),
            alt.Tooltip("State:N"),
            alt.Tooltip("Modal_Price:Q", title="₹/quintal", format=",.0f"),
        ],
    )
    .properties(height=max(120, 32 * len(best)))
)
st.altair_chart(chart, width="stretch")

# ---------------- State comparison ----------------
if state is None and sub["State"].nunique() > 1:
    st.subheader("🗺️ Average price by state")
    by_state = state_averages(sub)
    chart2 = (
        alt.Chart(by_state)
        .mark_bar()
        .encode(
            x=alt.X("Avg_Modal_Price:Q", title="Average modal price (₹/quintal)"),
            y=alt.Y("State:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("State:N"),
                alt.Tooltip("Avg_Modal_Price:Q", title="₹/quintal", format=",.0f"),
                alt.Tooltip("Markets:Q", title="Markets"),
            ],
        )
        .properties(height=max(120, 28 * len(by_state)))
    )
    st.altair_chart(chart2, width="stretch")

# ---------------- Raw rows ----------------
st.subheader("📋 All records")
show_cols = ["State", "District", "Market", "Variety", "Grade", "Min_Price", "Max_Price", "Modal_Price"]
table = sub[show_cols].sort_values("Modal_Price", ascending=False)
st.dataframe(table, width="stretch", hide_index=True)
st.download_button(
    "⬇️ Download these rows (CSV)",
    table.to_csv(index=False).encode("utf-8"),
    file_name=f"{commodity.replace(' ', '_')}_prices.csv",
    mime="text/csv",
)
st.caption("Prices vary by variety, grade and quality. Always check the price at your own mandi before selling.")
