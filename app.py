import sys
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from classification import predict_booking
from cleaning import clean_data
from clustering import assign_segments, load_segmenter
from single_prediction_reg import predict_adr

DATA_PATH = PROJECT_DIR / "data" / "H2.csv"
OUTPUTS = PROJECT_DIR / "outputs"
MODEL_PATHS = {
    "regression": PROJECT_DIR / "artifacts" / "reg_xgboost_tuned.pkl",
    "classification": PROJECT_DIR / "artifacts" / "classification_model.joblib",
    "clustering": PROJECT_DIR / "artifacts" / "clustering" / "final_segmenter.joblib",
}
SEGMENT_NAMES = {
    0: "Weekday stays booked well ahead",
    1: "Longer online leisure stays",
    2: "Weekend breaks",
    3: "Solo travellers booked through agents",
    4: "Last-minute couples",
    5: "Last-minute solo business travellers",
}

st.set_page_config(page_title="Hotel Booking ML", page_icon="🏨", layout="wide")


@st.cache_data
def load_data():
    raw = pd.read_csv(DATA_PATH)
    return raw, clean_data(raw, remove_zero_guests=True)


@st.cache_resource
def load_model(task):
    path = MODEL_PATHS[task]
    if not path.exists():
        return None
    return load_segmenter(path) if task == "clustering" else joblib.load(path)


def show_folder(folder):
    if not folder.exists():
        st.info(f"No results yet in `{folder.relative_to(PROJECT_DIR)}`.")
        return
    for csv in sorted(folder.glob("*.csv")):
        st.markdown(f"**{csv.stem.replace('_', ' ').title()}**")
        st.dataframe(pd.read_csv(csv), width="stretch", hide_index=True)
    for image in sorted(folder.glob("*.png")):
        st.image(str(image), caption=image.stem.replace("_", " "), width="stretch")


def page_overview(raw, df):
    st.header("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw bookings", f"{len(raw):,}")
    c2.metric("After cleaning", f"{len(df):,}")
    c3.metric("Cancellation rate", f"{df['IsCanceled'].mean():.1%}")
    c4.metric("Median ADR", f"{df['ADR'].median():.0f}")

    st.subheader("Sample rows")
    st.dataframe(df.head(20), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Missing values (raw data)")
        missing = raw.isna().sum()
        st.dataframe(missing[missing > 0].rename("Missing"), width="stretch")
    with right:
        st.subheader("Column types")
        st.dataframe(raw.dtypes.astype(str).rename("Type"), width="stretch")

    st.subheader("Exploratory analysis")
    show_folder(OUTPUTS / "eda")


def page_results():
    st.header("Model results and tuning")
    tabs = st.tabs(["Regression (ADR)", "Classification (IsCanceled)", "Clustering", "PCA / LDA"])
    for tab, folder in zip(tabs, ["regression", "classification", "clustering", "member6_milestone2"]):
        with tab:
            show_folder(OUTPUTS / folder)


def choose(label, column):
    options = column.value_counts().index.tolist()
    return st.selectbox(label, options)


def booking_form(df):
    st.subheader("Booking details")
    c1, c2, c3 = st.columns(3)
    with c1:
        arrival = st.date_input("Arrival date", date(2017, 8, 15), min_value=date(2015, 7, 1),
                                max_value=date(2017, 12, 31))
        lead_time = st.number_input("Lead time (days)", 0, 700, 60)
        weekend = st.number_input("Weekend nights", 0, 20, 1)
        week = st.number_input("Week nights", 0, 50, 2)
        adults = st.number_input("Adults", 0, 10, 2)
        children = st.number_input("Children", 0, 10, 0)
    with c2:
        babies = st.number_input("Babies", 0, 10, 0)
        market = choose("Market segment", df["MarketSegment"])
        channel = choose("Distribution channel", df["DistributionChannel"])
        customer = choose("Customer type", df["CustomerType"])
        deposit = choose("Deposit type", df["DepositType"])
        meal = choose("Meal", df["Meal"])
    with c3:
        room = choose("Reserved room type", df["ReservedRoomType"])
        country = choose("Country", df["Country"])
        repeated = st.checkbox("Repeated guest")
        prev_cancel = st.number_input("Previous cancellations", 0, 30, 0)
        prev_ok = st.number_input("Previous bookings not cancelled", 0, 80, 0)

    return pd.DataFrame([{
        "LeadTime": lead_time,
        "ArrivalDateYear": arrival.year,
        "ArrivalDateMonth": arrival.strftime("%B"),
        "ArrivalDateWeekNumber": arrival.isocalendar()[1],
        "ArrivalDateDayOfMonth": arrival.day,
        "StaysInWeekendNights": weekend,
        "StaysInWeekNights": week,
        "Adults": adults,
        "Children": float(children),
        "Babies": babies,
        "Meal": meal,
        "Country": country,
        "MarketSegment": market,
        "DistributionChannel": channel,
        "IsRepeatedGuest": int(repeated),
        "PreviousCancellations": prev_cancel,
        "PreviousBookingsNotCanceled": prev_ok,
        "ReservedRoomType": room,
        "DepositType": deposit,
        "CustomerType": customer,
    }])


def page_predict(df):
    st.header("Predict a booking")
    booking = booking_form(df)
    if booking[["Adults", "Children", "Babies"]].sum(axis=1).iloc[0] == 0:
        st.warning("A booking needs at least one guest.")
        return
    if not st.button("Predict", type="primary"):
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        if not MODEL_PATHS["regression"].exists():
            st.info("Regression model not saved yet. Run `python regression.py` inside `src`.")
        else:
            st.metric("Predicted ADR (price per night)", f"{predict_adr(booking.iloc[0].to_dict()):.2f}")
            st.caption("XGBoost (tuned)")
    with c2:
        saved = load_model("classification")
        if saved is None:
            st.info("Classification model not saved yet. Run `python src/tune_classification.py`.")
        else:
            try:
                result = predict_booking(booking.iloc[0].to_dict(), saved)
                if result["probability"] is not None:
                    st.metric("Cancellation probability", f"{result['probability']:.1%}")
                st.metric("Prediction", "Will cancel" if result["canceled"] else "Will not cancel")
                st.caption(result["model"])
            except ValueError as error:
                st.error(str(error))
    with c3:
        bundle = load_model("clustering")
        if bundle is None:
            st.info("Clustering model not saved yet. Run `python src/clustering.py`.")
        else:
            segment = int(assign_segments(booking, bundle)[0])
            st.metric("Customer segment", f"Segment {segment}")
            st.write(SEGMENT_NAMES.get(segment, ""))


def page_clustering(df):
    st.header("Clustering analysis")
    bundle = load_model("clustering")
    if bundle is None:
        st.info("Run `python src/clustering.py` first to create the clustering model and results.")
        return
    st.write(f"**Selected model:** {bundle['algorithm']} with {bundle['params']}")
    profile = bundle["profile"].copy()
    profile.insert(0, "Name", [SEGMENT_NAMES.get(i, "") for i in profile.index])
    st.subheader("Segment profiles")
    st.caption("ADR and cancellation columns are descriptions only; they were not used to form the segments.")
    st.dataframe(profile, width="stretch")
    folder = OUTPUTS / "clustering"
    st.subheader("Baseline vs tuned")
    st.dataframe(pd.read_csv(folder / "baseline_vs_tuned.csv"), width="stretch", hide_index=True)
    for name in ["final_segment_profiles", "final_segments_pca", "pca_baseline_vs_tuned", "kmeans_selection",
                 "agglomerative_selection", "agglomerative_dendrograms", "gmm_selection"]:
        path = folder / f"{name}.png"
        if path.exists():
            st.image(str(path), caption=name.replace("_", " "), width="stretch")


def sidebar_status():
    st.sidebar.title("Hotel Booking ML")
    page = st.sidebar.radio("Page", ["Overview", "Model results", "Predict", "Clustering"])
    st.sidebar.subheader("Saved models")
    for task, path in MODEL_PATHS.items():
        st.sidebar.write(f"{'✅' if path.exists() else '❌'} {task.title()}")
    return page


def main():
    raw, df = load_data()
    page = sidebar_status()
    if page == "Overview":
        page_overview(raw, df)
    elif page == "Model results":
        page_results()
    elif page == "Predict":
        page_predict(df)
    else:
        page_clustering(df)


main()
