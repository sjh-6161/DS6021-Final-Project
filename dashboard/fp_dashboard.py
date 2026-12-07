##### Comments with 5 hashtag symbols indicate a fix that I made after Claude gave me the skeleton
"""

Note of AI Usage: As stated in the instructions for the final project, using Claude to help create the dashboard was not only
                  acceptable, but encouraged. I had Claude Opus 5.5 write this code, in the standard Claude UI, rather than
                  integrating Claude Code into my enviroment (personal choice). Claude gave me a rough skeleton of the dashboard,
                  and I spent alot of time going through and making edits to the code to add features that I believed were relevant
                  to the project. All changes and ideas that I chose to intergrate are included in the AI Usage document in the github repo

DS6021 Final Project - Virginia Hotel Rates dashboard.

Run from the repo root:
    pip install -r requirements-dashboard.txt
    streamlit run dashboard.py

Reads the files the notebooks already produce:
    predictions.csv, model_coefficients.csv, processed_filtered.csv,
    hotel price data/Hotels.csv, hotel price data/facilities.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent.parent
RAW = ROOT / "hotel price data"
PROCESSED = ROOT 
RESULTS = ROOT

# Colors (validated reference palette): blue = good value / raises price, red = the opposite.
BLUE = "#257de0"
RED = "#ec4647"
GRAY = "#9c9c9c"

##### Need consistent formatting with the x-axis on several of the charts that are in the dashboard 
NUMERIC_LABELS = {
    "stars": "Star rating",
    "rating": "Guest rating",
    "reviewCount": "Number of reviews",
    "total_facilities": "Total amenities",
    "events_1": "Events within 1 mile",
    "events_5": "Events within 5 miles",
    "events_10": "Events within 10 miles",
    "weighted_10": "Distance-weighted events (10 mi)",
    "is_chain": "Chain hotel",
}

##### Author and Title Names Added
st.set_page_config(page_title="Virginia Hotel Rates", page_icon="🏨", layout="wide")

# --------------------------------------------------------------------------- data
@st.cache_data
def load():
    preds = pd.read_csv(RESULTS / "predictions.csv")
    coefs = pd.read_csv(RESULTS / "model_coefficients.csv")
    feats = pd.read_csv(PROCESSED / "processed_filtered.csv")
    hotels = pd.read_csv(RAW / "Hotels.csv")
    fac = pd.read_csv(RAW / "facilities.csv")
    fac_names = dict(zip(fac["facility_id"].astype(str), fac["facility"]))

    feature_cols = [c for c in feats.columns if c not in ("id", "nightlyAmount", "nightlyRateWithFees")]
    numeric = [c for c in feature_cols if feats[c].dtype != bool]
    boolean = [c for c in feature_cols if feats[c].dtype == bool]

    # model_selection.ipynb zips the Lasso coefficients with X.columns, but the
    # ColumnTransformer outputs the scaled numeric columns first and the passthrough
    # (boolean) columns after them. That shifts every label past the 4th feature.
    # Map each saved label to the column it really belongs to, then keep whichever
    # labelling actually reproduces predictions.csv (so this still works if the
    # notebook is fixed and the CSV regenerated).
    shifted = dict(zip(feature_cols, numeric + boolean))
    as_saved = {c: c for c in feature_cols}

    X = feats.set_index("id").loc[preds["hotelId"]]
    mean = X[numeric].mean()
    sd = X[numeric].std(ddof=0)

    def reconstruct(mapping):
        out = np.full(len(X), coefs.loc[coefs.feature == "intercept", "coefficient"].iloc[0])
        for label, b in zip(coefs.feature, coefs.coefficient):
            if label == "intercept":
                continue
            col = mapping[str(label)]
            x = X[col].astype(float)
            if col in numeric:
                x = (x - mean[col]) / sd[col]
            out = out + b * x.values
        return out

    err = {
        name: np.abs(reconstruct(m) - preds["predictedNightlyPrice"].values).mean()
        for name, m in (("shifted", shifted), ("as_saved", as_saved))
    }
    mapping = shifted if err["shifted"] <= err["as_saved"] else as_saved

    c = coefs[coefs.feature != "intercept"].copy()
    c["column"] = c["feature"].astype(str).map(mapping)
    c["is_numeric"] = c["column"].isin(numeric)
    c["label"] = [
        NUMERIC_LABELS.get(col, fac_names.get(col, f"Facility {col}")) for col in c["column"]
    ]
    c["sd"] = [sd[col] if col in numeric else np.nan for col in c["column"]]
    c["share"] = [np.nan if col in numeric else X[col].mean() for col in c["column"]]
    c = c[["column", "label", "coefficient", "is_numeric", "sd", "share"]].reset_index(drop=True)
    intercept = coefs.loc[coefs.feature == "intercept", "coefficient"].iloc[0]

    df = preds.merge(
        hotels[["id", "name", "city", "zip", "address", "latitude", "longitude",
                "stars", "rating", "reviewCount", "chain", "main_photo"]],
        left_on="hotelId", right_on="id", how="left",
    ).merge(
        feats[["id", "total_facilities", "events_1", "events_5", "events_10"]],
        on="id", how="left",
    )
    df["residual"] = df["actualNightlyPrice"] - df["predictedNightlyPrice"]
    df["chain"] = df["chain"].fillna("Independent")
    df["city"] = df["city"].fillna("Unknown")

    meta = {"mapping": "corrected" if mapping is shifted else "as saved", "fit_err": min(err.values()),
            "intercept": intercept, "sd_total_fac": sd["total_facilities"]}
    return df, c, X, meta


df, coefs, X, meta = load()


def money(v, signed=False):
    return f"{'+' if signed and v > 0 else ''}{'-' if v < 0 else ''}${abs(v):,.0f}"


# --------------------------------------------------------------------------- header
st.markdown(
    """
    <div style="margin-bottom: 2rem;">
        <h1 style="font-size: 3.75rem; font-weight: 700; line-height: 1.1;
                   margin: 0 0 1rem 0; padding: 0 0 0.5rem 0;">
            Virginia Hotel Rates
        </h1>
        <p style="font-size: 0.95rem; opacity: 0.6; margin: 0 0 1.5rem 0;">
            Samuel Harris &amp; Eric Hoerdemann
        </p>
        <p style="font-size: 1.15rem; line-height: 1.6; opacity: 0.85;
                  max-width: 60rem; margin: 0;">
            <b><i>Goal:</i></b> For each of Virginia's 973 hotels, predict nightly price from its star rating,
            guest reviews, amenities, and nearby events.<br>
            <b><i>Nightly price</i></b>: The hotel's lowest advertised nightly rate for 2025 (one price per
            hotel, 2 adults, before taxes and fees).<br>
            <b><i>Model:</i></b> Lasso regression (α = 1).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    r"$e_i = \text{Price}_{\text{Actual}} - \text{Price}_{\text{Predicted}}$"
    "  \n"
    r"$e_i < 0 \;\Rightarrow\;$ hotel $i$ charges less than the model expects, so it's a **better value**"
    "  \n"
    r"$e_i > 0 \;\Rightarrow\;$ hotel $i$ charges more than the model expects, so it's **pricier for what it offers**"
)
st.write("")

r = df["residual"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Hotels", f"{len(df):,}")
k2.metric("Median nightly price", money(df["actualNightlyPrice"].median()))
k3.metric("Typical error (MAE)", money(r.abs().mean()))
k4.metric("R²", f"{1 - (r**2).sum() / ((df.actualNightlyPrice - df.actualNightlyPrice.mean())**2).sum():.2f}")

tab_value, tab_amen, tab_hotel, tab_model = st.tabs(
    ["Hotel value finder", "Amenity impact", "Single-hotel lookup", "Model performance"]
)

# --------------------------------------------------------------------------- value finder
with tab_value:
    f1, f2, f3 = st.columns([2, 1, 2])
    cities = sorted(df["city"].unique())
    pick_cities = f1.multiselect("City", cities, placeholder="All cities")
    star_rng = f2.slider("Stars", 0, 5, (0, 5))
    pmax = int(np.ceil(df["actualNightlyPrice"].max()))
    price_rng = f3.slider("Actual nightly price ($)", 0, pmax, (0, pmax))

    v = df[
        df["stars"].between(*star_rng)
        & df["actualNightlyPrice"].between(*price_rng)
        & (df["city"].isin(pick_cities) if pick_cities else True)
    ].copy()

    if v.empty:
        st.info("No hotels match these filters.")
    else:
        lim = float(np.nanpercentile(np.abs(df["residual"]), 95))
        v["Value"] = np.where(v["residual"] < 0, "Better value", "Pricier than expected")
        # Tile basemap (free CARTO tiles, no API key): roads, towns and labels get more
        # detailed as you zoom. Other options: "carto-voyager" (colored roads), "open-street-map".
        fig = px.scatter_map(
            v, lat="latitude", lon="longitude", color="residual",
            color_continuous_scale=[[0, BLUE], [0.5, "#efefef"], [1, RED]],
            range_color=(-lim, lim),
            hover_name="name",
            hover_data={"city": True, "actualNightlyPrice": ":$.0f", "predictedNightlyPrice": ":$.0f",
                        "residual": ":+.0f", "latitude": False, "longitude": False},
            labels={"residual": "Residual ($)", "actualNightlyPrice": "Actual",
                    "predictedNightlyPrice": "Predicted", "city": "City"},
            map_style="carto-positron",
            center=dict(lat=37.95, lon=-79.45),   # middle of Virginia
            zoom=6,                               # whole state in view at the start
            height=480,
        )
        fig.update_traces(marker=dict(size=9))
        # Tile-map markers can't have an outline, so draw a slightly larger dark dot under each
        # hotel. Without it, near-zero residuals (light gray) disappear into the light basemap.
        fig.add_trace(go.Scattermap(
            lat=v["latitude"], lon=v["longitude"], mode="markers",
            marker=dict(size=11, color="#555555"), hoverinfo="skip", showlegend=False,
        ))
        fig.data = fig.data[::-1]   # put the dark rings underneath the colored dots
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, width="stretch")

        cols = {"name": "Hotel", "city": "City", "stars": "Stars", "rating": "Rating",
                "actualNightlyPrice": "Actual", "predictedNightlyPrice": "Predicted", "residual": "Residual"}
        cfg = {
            "Actual": st.column_config.NumberColumn(format="$%d"),
            "Predicted": st.column_config.NumberColumn(format="$%.0f"),
            "Residual": st.column_config.NumberColumn(format="$%+.0f"),
            "Rating": st.column_config.NumberColumn(format="%.1f"),
        }
        n = st.slider("Hotels to list", 5, 50, 10)
        a, b = st.columns(2)
        a.subheader("Best values")
        a.caption("Priced furthest below the model's prediction")
        a.dataframe(v.nsmallest(n, "residual")[list(cols)].rename(columns=cols),
                    hide_index=True, column_config=cfg, width="stretch")
        b.subheader("Priciest for what they offer")
        b.caption("Priced furthest above the model's prediction")
        b.dataframe(v.nlargest(n, "residual")[list(cols)].rename(columns=cols),
                    hide_index=True, column_config=cfg, width="stretch")

# --------------------------------------------------------------------------- amenities
with tab_amen:
    st.markdown(
        "Lasso kept these features; every other one shrank to zero. Amenity bars show the dollar "
        "change in predicted price for having that amenity, holding everything else fixed. "
        "Numeric features were standardized, so their bars are the change for a one-standard-"
        "deviation increase."
    )
    if meta["mapping"] == "corrected":
        st.warning(
            "These labels differ from the README. In `model_selection.ipynb` the coefficients are paired "
            "with `X.columns`, but the ColumnTransformer puts the 8 scaled numeric columns first, which "
            "shifts every label after the 4th. The labels here are re-aligned; they reproduce "
            f"`predictions.csv` to within ${meta['fit_err']:.2f} on average.",
            icon="⚠️",
        )

    def bar(data, title):
        data = data.sort_values("coefficient")
        fig = go.Figure(go.Bar(
            x=data["coefficient"], y=data["label"], orientation="h",
            marker_color=np.where(data["coefficient"] >= 0, BLUE, RED),
            customdata=np.stack([data["hover"]], axis=-1),
            hovertemplate="<b>%{y}</b><br>%{x:+$.2f} per night<br>%{customdata[0]}<extra></extra>",
        ))
        fig.update_layout(title=title, height=60 + 32 * len(data), margin=dict(l=10, r=10, t=40, b=10),
                          xaxis=dict(title="Change in predicted nightly price ($)", zeroline=True,
                                     zerolinecolor=GRAY, gridcolor="rgba(0,0,0,0.06)"),
                          bargap=0.35)
        return fig

    num = coefs[coefs.is_numeric].copy()
    num["hover"] = [f"1 SD = {s:,.1f}" for s in num["sd"]]
    amen = coefs[~coefs.is_numeric].copy()
    amen["hover"] = [f"Offered by {s:.0%} of hotels" for s in amen["share"]]

    a, b = st.columns([3, 2])
    a.plotly_chart(bar(amen, "Amenities"), width="stretch")
    b.plotly_chart(bar(num, "Hotel characteristics & events (per 1 SD)"), width="stretch")

    with st.expander("Coefficient table"):
        t = coefs.assign(
            Type=np.where(coefs.is_numeric, "Numeric (per 1 SD)", "Amenity (yes/no)"),
            **{"1 SD": coefs["sd"].round(1), "% of hotels with it": (coefs["share"] * 100).round(0)},
        )[["label", "Type", "coefficient", "1 SD", "% of hotels with it"]]
        st.dataframe(t.rename(columns={"label": "Feature", "coefficient": "Coefficient ($)"})
                     .sort_values("Coefficient ($)", ascending=False),
                     hide_index=True, width="stretch",
                     column_config={"Coefficient ($)": st.column_config.NumberColumn(format="%+.2f")})
    st.caption(
        "Coefficients describe association, not cause. For example, a negative amenity may mark a "
        "type of property (budget or resort) rather than a feature that lowers prices."
    )

# --------------------------------------------------------------------------- single hotel
with tab_hotel:
    labels = (df["name"].fillna(df["hotelId"]) + " — " + df["city"]).tolist()
    order = np.argsort(labels)
    default = int(df["residual"].idxmin())
    idx = st.selectbox("Choose a hotel", [int(i) for i in order],
                       index=int(np.where(order == default)[0][0]),
                       format_func=lambda i: labels[i])
    h = df.loc[idx]

    left, right = st.columns([1, 2])
    with left:
        if isinstance(h["main_photo"], str) and h["main_photo"].startswith("http"):
            st.image(h["main_photo"], width="stretch")
        st.markdown(f"### {h['name']}")
        st.caption(f"{h['address']}, {h['city']} {h['zip']}")
        st.markdown(
            f"**{h['stars']:.0f}★** · rating **{h['rating']:.1f}**/10 · "
            f"{h['reviewCount']:,.0f} reviews · {h['total_facilities']:.0f} amenities · {h['chain']}"
        )
    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("Actual nightly price", money(h["actualNightlyPrice"]))
        m2.metric("Model predicts", money(h["predictedNightlyPrice"]))
        m3.metric("Verdict", "Better value" if h["residual"] < 0 else "Pricier than expected",
                  f"{money(h['residual'], signed=True)} vs. prediction", delta_color="inverse")
        rank = int((df["residual"] < h["residual"]).sum()) + 1
        st.caption(f"Ranks #{rank:,} of {len(df):,} Virginia hotels for value (#1 = furthest below its predicted price).")

        row = X.loc[h["hotelId"]]
        amen = coefs[~coefs.is_numeric].copy()
        amen["has"] = [bool(row[c]) for c in amen["column"]]
        # Adding an amenity also raises total_facilities by 1, which is in the model too.
        tf = coefs.loc[coefs.column == "total_facilities", "coefficient"]
        per_fac = (tf.iloc[0] / meta["sd_total_fac"]) if len(tf) else 0.0
        amen["gain"] = amen["coefficient"] + per_fac

        st.markdown("#### Amenities that would raise its predicted rate")
        missing = amen[~amen["has"] & (amen["gain"] > 0)].sort_values("gain", ascending=False)
        if missing.empty:
            st.write("It already has every amenity the model rewards.")
        else:
            st.dataframe(
                missing.assign(share=missing["share"] * 100)[["label", "gain", "share"]].rename(
                    columns={"label": "Amenity it lacks", "gain": "Est. gain / night", "share": "% of hotels with it"}),
                hide_index=True, width="stretch",
                column_config={"Est. gain / night": st.column_config.NumberColumn(format="+$%.2f"),
                               "% of hotels with it": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)},
            )
            st.caption(
                f"Estimate = the amenity's coefficient + ${per_fac:.2f} for one more total amenity. "
                "These are model associations, not guaranteed price increases."
            )
        has = amen[amen["has"]].sort_values("coefficient", ascending=False)
        if not has.empty:
            with st.expander(f"Model-tracked amenities it already has ({len(has)})"):
                st.dataframe(has[["label", "coefficient"]].rename(columns={"label": "Amenity", "coefficient": "Coefficient"}),
                             hide_index=True, width="stretch",
                             column_config={"Coefficient": st.column_config.NumberColumn(format="%+.2f")})

# --------------------------------------------------------------------------- model
with tab_model:
    a, b = st.columns(2)
    hi = float(max(df.actualNightlyPrice.max(), df.predictedNightlyPrice.max())) * 1.03
    fig = px.scatter(df, x="actualNightlyPrice", y="predictedNightlyPrice", hover_name="name",
                     hover_data={"city": True, "actualNightlyPrice": ":$.0f", "predictedNightlyPrice": ":$.0f"},
                     labels={"actualNightlyPrice": "Actual nightly price ($)", "predictedNightlyPrice": "Predicted ($)",
                             "city": "City"},
                     opacity=0.55, color_discrete_sequence=[BLUE], title="Actual vs. predicted")
    fig.add_trace(go.Scatter(x=[0, hi], y=[0, hi], mode="lines", line=dict(color=GRAY, dash="dash", width=1.5),
                             name="Perfect prediction", hoverinfo="skip"))
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=40, b=10), showlegend=False,
                      xaxis=dict(range=[0, hi]), yaxis=dict(range=[0, hi]))
    a.plotly_chart(fig, width="stretch")

    fig = px.histogram(df, x="residual", nbins=50, color_discrete_sequence=[BLUE],
                       labels={"residual": "Residual: actual − predicted ($)"}, title="Residuals")
    fig.add_vline(x=0, line_color=GRAY, line_dash="dash")
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="Hotels", bargap=0.08)
    b.plotly_chart(fig, width="stretch")

    a, b = st.columns(2)
    fig = px.histogram(df, x="actualNightlyPrice", nbins=45, color_discrete_sequence=[BLUE],
                       labels={"actualNightlyPrice": "Average lowest nightly price, 2025 ($)"},
                       title="Nightly price distribution")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="Hotels", bargap=0.08)
    a.plotly_chart(fig, width="stretch")

    s = df.dropna(subset=["stars"]).groupby("stars")["actualNightlyPrice"].agg(["median", "count"]).reset_index()
    fig = px.bar(s, x="stars", y="median", text="count", color_discrete_sequence=[BLUE],
                 labels={"stars": "Star rating", "median": "Median nightly price ($)", "count": "Hotels"},
                 title="Median price by star rating (bar label = hotel count)")
    fig.update_traces(texttemplate="n=%{text}", textposition="outside")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10), bargap=0.4)
    b.plotly_chart(fig, width="stretch")

    ##### Cleaned up text at the bottom for better formatting
    st.divider()
    st.subheader("About the model")

    st.markdown(
        f"""
- **Models compared:** Linear regression with RFE, Lasso, Ridge, and Elastic Net (L1 = 0.25 / 0.5 / 0.75), in `model_selection.ipynb`.
- **How they were compared:** 5-fold cross-validation on an 80% training split of `processed_filtered.csv` (amenities offered by at least 10% of hotels).
- **Model chosen:** Lasso (α = 1), with {len(coefs)} non-zero features. Its CV error is close to the best Elastic Net while being much simpler to interpret.
- **About these metrics:** They cover all {len(df):,} hotels, training and test together, because `predictions.csv` doesn't record which split each hotel was in.
- **Known weakness:** The model under-predicts expensive hotels. Its predicted range is much narrower than the actual price range.
"""
    )
