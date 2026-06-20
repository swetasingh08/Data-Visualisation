import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="India Air Pollution Dashboard",
    page_icon="AQI",
    layout="wide",
)

sns.set_theme(style="whitegrid", palette="Set2")

AQI_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
AQI_COLORS = {
    "Good": "#2E7D32",
    "Satisfactory": "#66BB6A",
    "Moderate": "#F9A825",
    "Poor": "#EF6C00",
    "Very Poor": "#C62828",
    "Severe": "#6A1B9A",
}
CITY_COLORS = {
    "Delhi": "#D95F02",
    "Mumbai": "#1B9E77",
    "Chennai": "#7570B3",
    "Kolkata": "#E7298A",
    "Bangalore": "#66A61E",
}
POLLUTANTS = ["PM2.5", "PM10", "NO2", "NOx", "CO", "SO2", "O3"]


@st.cache_data
def load_data() -> pd.DataFrame:
    data = pd.read_csv("air_pollution_data.csv")
    data["Datetime"] = pd.to_datetime(data["Datetime"], format="%d-%m-%Y")
    data["Month"] = data["Datetime"].dt.month
    data["MonthName"] = data["Datetime"].dt.strftime("%B")
    return data


def format_delta(value: float) -> str:
    direction = "above" if value >= 0 else "below"
    return f"{abs(value):.1f} {direction} overall avg"


df = load_data()

st.title("India Air Pollution Dashboard")
st.caption("Interactive AQI, PM2.5, and pollutant trend analysis for Q1 2015")

with st.sidebar:
    st.header("Filters")
    selected_cities = st.multiselect(
        "Cities",
        sorted(df["City"].unique()),
        default=sorted(df["City"].unique()),
    )
    date_range = st.date_input(
        "Date range",
        value=(df["Datetime"].min().date(), df["Datetime"].max().date()),
        min_value=df["Datetime"].min().date(),
        max_value=df["Datetime"].max().date(),
    )
    selected_bucket = st.multiselect(
        "AQI category",
        [bucket for bucket in AQI_ORDER if bucket in df["AQI_Bucket"].unique()],
        default=[bucket for bucket in AQI_ORDER if bucket in df["AQI_Bucket"].unique()],
    )
    selected_pollutant = st.selectbox("Pollutant focus", POLLUTANTS)

if len(date_range) == 2:
    start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_date = end_date = pd.to_datetime(date_range[0])

filtered = df[
    df["City"].isin(selected_cities)
    & df["AQI_Bucket"].isin(selected_bucket)
    & df["Datetime"].between(start_date, end_date)
].copy()

if filtered.empty:
    st.warning("No records match the selected filters. Try widening the date, city, or AQI category selections.")
    st.stop()

avg_aqi = filtered["AQI"].mean()
overall_avg = df["AQI"].mean()
worst_row = filtered.loc[filtered["AQI"].idxmax()]
best_city = filtered.groupby("City")["AQI"].mean().idxmin()
severe_days = int(filtered["AQI_Bucket"].eq("Severe").sum())

kpi_cols = st.columns(4)
kpi_cols[0].metric("Average AQI", f"{avg_aqi:.1f}", format_delta(avg_aqi - overall_avg))
kpi_cols[1].metric("Highest AQI", f"{worst_row['AQI']:.1f}", f"{worst_row['City']} on {worst_row['Datetime']:%d %b}")
kpi_cols[2].metric("Cleanest city", best_city, "lowest selected avg AQI")
kpi_cols[3].metric("Severe days", f"{severe_days}", "selected records")

tab1, tab2, tab3, tab4 = st.tabs(
    ["AQI Trends", "City Rankings", "Pollutants", "Insights"]
)

with tab1:
    st.subheader("Daily AQI Trends")
    fig, ax = plt.subplots(figsize=(13, 6))
    for city in sorted(filtered["City"].unique()):
        city_data = filtered[filtered["City"] == city].sort_values("Datetime")
        ax.plot(
            city_data["Datetime"],
            city_data["AQI"],
            label=city,
            color=CITY_COLORS.get(city),
            linewidth=2.2,
            marker="o",
            markersize=4,
        )
    ax.axhline(100, color="#F9A825", linestyle="--", linewidth=1.2, label="Moderate threshold")
    ax.axhline(300, color="#C62828", linestyle="--", linewidth=1.2, label="Very poor threshold")
    ax.set_title("AQI Movement by City")
    ax.set_xlabel("Date")
    ax.set_ylabel("AQI")
    ax.legend(ncol=3, frameon=True)
    ax.grid(alpha=0.25)
    st.pyplot(fig, use_container_width=True)

with tab2:
    st.subheader("City Ranking and Variability")
    city_stats = (
        filtered.groupby("City")
        .agg(
            Average_AQI=("AQI", "mean"),
            Peak_AQI=("AQI", "max"),
            Average_PM25=("PM2.5", "mean"),
            Records=("AQI", "size"),
        )
        .sort_values("Average_AQI", ascending=False)
    )

    left, right = st.columns([1.25, 1])
    with left:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        colors = [CITY_COLORS.get(city, "#4C78A8") for city in city_stats.index]
        ax.barh(city_stats.index, city_stats["Average_AQI"], color=colors)
        ax.invert_yaxis()
        ax.set_xlabel("Average AQI")
        ax.set_title("Average AQI by City")
        st.pyplot(fig, use_container_width=True)
    with right:
        display_city_stats = city_stats.copy()
        display_city_stats[["Average_AQI", "Peak_AQI", "Average_PM25"]] = (
            display_city_stats[["Average_AQI", "Peak_AQI", "Average_PM25"]].round(1)
        )
        st.dataframe(display_city_stats, use_container_width=True)

with tab3:
    st.subheader(f"{selected_pollutant} Exposure")
    monthly = (
        filtered.groupby(["City", "MonthName", "Month"], as_index=False)[["AQI", selected_pollutant]]
        .mean()
        .sort_values("Month")
    )

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        sns.lineplot(
            data=monthly,
            x="MonthName",
            y=selected_pollutant,
            hue="City",
            marker="o",
            palette=CITY_COLORS,
            ax=ax,
        )
        ax.set_xlabel("Month")
        ax.set_ylabel(selected_pollutant)
        ax.set_title(f"Monthly {selected_pollutant} Trend")
        st.pyplot(fig, use_container_width=True)
    with right:
        corr = filtered[["AQI", *POLLUTANTS]].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(8, 5.5))
        sns.heatmap(corr, annot=True, cmap="RdYlGn_r", center=0, fmt=".2f", ax=ax)
        ax.set_title("Correlation Between AQI and Pollutants")
        st.pyplot(fig, use_container_width=True)

with tab4:
    st.subheader("AQI Severity and Actionable Takeaways")
    left, right = st.columns([1, 1])

    with left:
        severity = (
            filtered["AQI_Bucket"]
            .value_counts()
            .reindex(AQI_ORDER)
            .dropna()
            .astype(int)
        )
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(severity.index, severity.values, color=[AQI_COLORS[bucket] for bucket in severity.index])
        ax.set_ylabel("Records")
        ax.set_title("AQI Category Distribution")
        ax.tick_params(axis="x", rotation=25)
        st.pyplot(fig, use_container_width=True)

    with right:
        pm25_summary = (
            filtered.groupby("City")["PM2.5"]
            .agg(
                Mean_PM25="mean",
                Peak_PM25="max",
                Days_Above_WHO=lambda x: int((x > 25).sum()),
            )
            .sort_values("Mean_PM25", ascending=False)
        )
        display_pm25_summary = pm25_summary.copy()
        display_pm25_summary[["Mean_PM25", "Peak_PM25"]] = (
            display_pm25_summary[["Mean_PM25", "Peak_PM25"]].round(1)
        )
        st.dataframe(display_pm25_summary, use_container_width=True)

    worst_city = city_stats.index[0]
    strongest_pollutant = corr["AQI"].drop("AQI").abs().idxmax()
    st.info(
        f"{worst_city} has the highest selected-period average AQI at "
        f"{city_stats.loc[worst_city, 'Average_AQI']:.1f}. "
        f"The strongest AQI-pollutant relationship in the filtered data is with "
        f"{strongest_pollutant}."
    )
