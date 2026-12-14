"""KuaiRand video recommendation dashboard.

Run from the project root:
    streamlit run dashboard/app.py

All tables are prepared with Spark in notebooks 05 and 06; this app only filters and draws them.
"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DASHBOARD_DIR = PROCESSED_DIR / "dashboard"

# ---------------------------------------------------------------------------
# Visual system
# ---------------------------------------------------------------------------
INK = "#191919"
INK_2 = "#5f5f5f"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE = "#257de0"
ORANGE = "#f47230"
NAVY = "#0e3d7e"
MUTED = "#b8c4d3"
FEED_COLORS = alt.Scale(domain=["Recommended", "Random"], range=[BLUE, ORANGE])
MODEL_ORDER = ["Random guess", "Popularity", "ALS", "Logistic Regression", "GBT"]

st.set_page_config(page_title="KuaiRand Recommendation Analytics", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1320px;}
      h1, h2, h3 {letter-spacing: -0.01em; color: #191919;}
      .page-title {font-size: 1.85rem !important; font-weight: 650; margin: 0 !important; line-height: 1.25;}
      .page-sub {color: #5f5f5f; font-size: 0.95rem !important; margin: 0.25rem 0 0 0; max-width: 880px;}
      .meta {color: #5f5f5f; font-size: 0.8rem !important; margin-top: 0.6rem;}
      .meta b {color: #191919; font-weight: 600;}
      .rule {border: none; border-top: 1px solid #dcdcd8; margin: 1.2rem 0 0.4rem 0;}
      .kpi {background: #ffffff; border: 1px solid #e3e3df; border-radius: 6px; padding: 14px 16px 12px 16px;}
      .kpi-label {font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: #5f5f5f;}
      .kpi-value {font-size: 1.55rem; font-weight: 600; color: #191919; margin-top: 4px;
                  font-variant-numeric: tabular-nums;}
      .kpi-note {font-size: 0.75rem; color: #5f5f5f; margin-top: 2px;}
      .section {font-size: 1.02rem; font-weight: 600; margin: 1.4rem 0 0.1rem 0; color: #191919;}
      .section-note {font-size: 0.82rem; color: #5f5f5f; margin: 0 0 0.4rem 0;}
      .finding {border-left: 2px solid #1b64be; padding: 2px 0 2px 12px; margin: 0 0 12px 0;
                font-size: 0.9rem; color: #191919;}
      .finding span {display: block; color: #5f5f5f; font-size: 0.8rem;}
      .stTabs [data-baseweb="tab-list"] {gap: 1.6rem; border-bottom: 1px solid #dcdcd8;}
      .stTabs [data-baseweb="tab"] {padding: 0.4rem 0; font-weight: 500;}
      section[data-testid="stSidebar"] {border-right: 1px solid #e3e3df;}
      section[data-testid="stSidebar"] .sidebar-title {font-size: 0.72rem; text-transform: uppercase;
                  letter-spacing: 0.06em; color: #5f5f5f; margin-bottom: 0.4rem;}
      #MainMenu, footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


@alt.theme.register("formal", enable=True)
def chart_theme():
    return alt.theme.ThemeConfig({
        "config": {
            "background": "#ffffff",
            "padding": {"left": 6, "right": 10, "top": 10, "bottom": 6},
            "view": {"stroke": None},
            "font": "system-ui, -apple-system, 'Segoe UI', sans-serif",
            "axis": {
                "labelColor": INK_2, "titleColor": INK_2, "labelFontSize": 11, "titleFontSize": 11,
                "titleFontWeight": 500, "gridColor": GRID, "domainColor": AXIS, "tickColor": AXIS,
            },
            "axisX": {"grid": False},
            "axisBand": {"labelOverlap": False},
            "legend": {"labelColor": INK_2, "titleColor": INK_2, "labelFontSize": 11, "titleFontSize": 11,
                       "orient": "top", "direction": "horizontal", "symbolType": "square"},
            "title": {"color": INK, "fontSize": 13, "fontWeight": 600, "anchor": "start", "offset": 10},
            "bar": {"cornerRadiusEnd": 3},
            "line": {"strokeWidth": 2},
        }
    })


def show(chart, height=280):
    st.altair_chart(chart.properties(height=height), width="stretch")


def kpi(column, label, value, note=""):
    column.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-note">{note or "&nbsp;"}</div></div>',
        unsafe_allow_html=True,
    )


def section(title, note=""):
    st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<div class="section-note">{note}</div>', unsafe_allow_html=True)


def pct(x, digits=1):
    return f"{x * 100:.{digits}f}%"


def big(n):
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e4:
        return f"{n / 1e3:.1f}K"
    return f"{n:,.0f}"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data
def load(name, folder="dashboard"):
    base = DASHBOARD_DIR if folder == "dashboard" else PROCESSED_DIR
    return pd.read_parquet(base / f"{name}.parquet")


required = [DASHBOARD_DIR / f"{n}.parquet" for n in ["activity", "active_users", "videos", "users", "user_tags"]]
required += [PROCESSED_DIR / f"{n}.parquet" for n in
             ["model_metrics", "feature_importance", "recommendations", "confusion_matrix"]]
missing = [p.name for p in required if not p.exists()]
if missing:
    st.error("Missing data files: " + ", ".join(missing) + ". Run notebooks 01 to 06 first (see README).")
    st.stop()

activity = load("activity")
activity["event_date"] = pd.to_datetime(activity["event_date"])
active_users = load("active_users")
active_users["event_date"] = pd.to_datetime(active_users["event_date"])
videos = load("videos")
users = load("users")
user_tags = load("user_tags")
metrics = load("model_metrics", "processed")
importance = load("feature_importance", "processed")
recommendations = load("recommendations", "processed")
confusion = load("confusion_matrix", "processed")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<p class="page-title">Short-Video Recommendation Analytics</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="page-sub">Analysis of user–video interactions from the Kuaishou short-video app and a '
    "click-prediction model that ranks videos for each user. Data processing and model training were done "
    "with Apache Spark (PySpark).</p>",
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="meta"><b>Dataset</b> KuaiRand-Pure (Gao et al., CIKM 2022) &nbsp;·&nbsp; '
    "<b>Period</b> 9 Apr – 8 May 2022 &nbsp;·&nbsp; <b>Scale</b> 2.6M interactions, 27,285 users, 7,583 videos"
    " &nbsp;·&nbsp; <b>Model</b> Gradient-Boosted Trees, Spark MLlib</p>",
    unsafe_allow_html=True,
)
st.markdown('<hr class="rule">', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar filters (Overview page)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-title">Overview filters</div>', unsafe_allow_html=True)
    min_day, max_day = activity["event_date"].min().date(), activity["event_date"].max().date()
    date_range = st.date_input("Date range", value=(min_day, max_day), min_value=min_day, max_value=max_day)
    feeds = st.multiselect("Feed", ["Recommended", "Random"], default=["Recommended", "Random"],
                           help="Recommended: videos chosen by the app. Random: videos shown at random.")
    tab_options = sorted(activity["tab"].unique())
    tabs_selected = st.multiselect("App tab", tab_options, default=[], placeholder="All tabs")
    degree_options = sorted(activity["user_active_degree"].unique())
    degrees_selected = st.multiselect("User activity level", degree_options, default=[], placeholder="All levels")
    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    st.caption("Filters apply to the Overview page. Other pages have their own controls above the charts.")


def filter_overview(df):
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        df = df[(df["event_date"] >= start) & (df["event_date"] <= end)]
    df = df[df["feed"].isin(feeds)]
    if tabs_selected:
        df = df[df["tab"].isin(tabs_selected)]
    if degrees_selected:
        df = df[df["user_active_degree"].isin(degrees_selected)]
    return df


page_overview, page_videos, page_users, page_model, page_recs, page_findings = st.tabs(
    ["Overview", "Videos", "Users", "Model performance", "Recommendations", "Key findings"]
)

# ---------------------------------------------------------------------------
# Page 1: Overview
# ---------------------------------------------------------------------------
with page_overview:
    act = filter_overview(activity)
    au = filter_overview(active_users)

    if act.empty:
        st.info("No interactions match the selected filters.")
    else:
        imp, clk = act["impressions"].sum(), act["clicks"].sum()
        c = st.columns(6)
        kpi(c[0], "Impressions", big(imp), "videos shown")
        kpi(c[1], "Active users", f"{au['user_id'].nunique():,}", "distinct users")
        kpi(c[2], "Click rate", pct(clk / imp), f"{big(clk)} clicks")
        kpi(c[3], "Long-view rate", pct(act["long_views"].sum() / imp), "watched 18 s or to the end")
        kpi(c[4], "Like rate", pct(act["likes"].sum() / imp, 2), f"{big(act['likes'].sum())} likes")
        kpi(c[5], "Avg. watch ratio", f"{act['watch_ratio_sum'].sum() / act['watch_ratio_n'].sum():.2f}",
            "play time ÷ video length")

        daily = (act.groupby(["event_date", "feed"], as_index=False)[["impressions", "clicks"]].sum()
                 .assign(click_rate=lambda d: d["clicks"] / d["impressions"]))
        left, right = st.columns(2)
        with left:
            section("Daily impressions", "Number of videos shown per day.")
            show(alt.Chart(daily).mark_line(point=alt.OverlayMarkDef(size=28)).encode(
                x=alt.X("event_date:T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0, tickCount=8)),
                y=alt.Y("impressions:Q", title="Impressions", axis=alt.Axis(format="~s")),
                color=alt.Color("feed:N", scale=FEED_COLORS, title="Feed"),
                tooltip=[alt.Tooltip("event_date:T", title="Date", format="%d %b %Y"), "feed:N",
                         alt.Tooltip("impressions:Q", title="Impressions", format=",")],
            ))
        with right:
            section("Daily click rate", "Share of shown videos that were clicked or played.")
            show(alt.Chart(daily).mark_line(point=alt.OverlayMarkDef(size=28)).encode(
                x=alt.X("event_date:T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0, tickCount=8)),
                y=alt.Y("click_rate:Q", title="Click rate", axis=alt.Axis(format=".0%"),
                        scale=alt.Scale(zero=True)),
                color=alt.Color("feed:N", scale=FEED_COLORS, title="Feed"),
                tooltip=[alt.Tooltip("event_date:T", title="Date", format="%d %b %Y"), "feed:N",
                         alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            ))

        hourly = (act.groupby(["hour", "feed"], as_index=False)[["impressions", "clicks"]].sum()
                  .assign(click_rate=lambda d: d["clicks"] / d["impressions"]))
        by_tab = (act.groupby("tab", as_index=False)[["impressions", "clicks"]].sum()
                  .assign(click_rate=lambda d: d["clicks"] / d["impressions"],
                          tab_label=lambda d: "Tab " + d["tab"].astype(str)))
        left, right = st.columns(2)
        with left:
            section("Activity by hour of day", "Impressions per hour, all selected days combined.")
            show(alt.Chart(hourly).mark_bar(width={"band": 0.75}).encode(
                x=alt.X("hour:O", title="Hour of day", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("impressions:Q", title="Impressions", axis=alt.Axis(format="~s"), stack=True),
                color=alt.Color("feed:N", scale=FEED_COLORS, title="Feed"),
                tooltip=["hour:O", "feed:N", alt.Tooltip("impressions:Q", format=","),
                         alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            ))
        with right:
            section("Click rate by app tab",
                    "In single-column tabs a 'click' is a valid play, so rates differ by layout.")
            show(alt.Chart(by_tab[by_tab["impressions"] >= 100]).mark_bar(color=BLUE).encode(
                y=alt.Y("tab_label:N", title=None, sort="-x"),
                x=alt.X("click_rate:Q", title="Click rate", axis=alt.Axis(format=".0%")),
                tooltip=[alt.Tooltip("tab_label:N", title="Tab"),
                         alt.Tooltip("impressions:Q", format=","),
                         alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            ))
        st.caption("Tabs with fewer than 100 impressions under the current filters are hidden.")

# ---------------------------------------------------------------------------
# Page 2: Videos
# ---------------------------------------------------------------------------
with page_videos:
    f = st.columns([1, 1.4, 1.4, 1])
    v_feed = f[0].selectbox("Feed", ["Recommended", "Random"], key="v_feed")
    upload_options = sorted(videos["upload_type"].dropna().unique())
    v_upload = f[1].multiselect("Upload type", upload_options, placeholder="All upload types")
    duration_order = ["Under 15 s", "15-60 s", "1-3 min", "Over 3 min"]
    v_duration = f[2].multiselect("Video length", duration_order, placeholder="All lengths")
    v_min = f[3].number_input("Min. impressions per video", 0, 1000, 20, step=10)

    vid = videos[videos["feed"] == v_feed]
    if v_upload:
        vid = vid[vid["upload_type"].isin(v_upload)]
    if v_duration:
        vid = vid[vid["duration_group"].isin(v_duration)]

    if vid.empty:
        st.info("No videos match the selected filters.")
    else:
        ranked = vid.sort_values("impressions", ascending=False).reset_index(drop=True)
        total = ranked["impressions"].sum()
        top1 = ranked["impressions"].head(max(1, int(len(ranked) * 0.01))).sum() / total
        c = st.columns(4)
        kpi(c[0], "Videos", f"{len(ranked):,}", f"{v_feed.lower()} feed")
        kpi(c[1], "Impressions", big(total))
        kpi(c[2], "Click rate", pct(ranked["clicks"].sum() / total))
        kpi(c[3], "Share of top 1% videos", pct(top1), "of all impressions")

        ranked["video_share"] = (ranked.index + 1) / len(ranked)
        ranked["impression_share"] = ranked["impressions"].cumsum() / total
        curve = ranked.iloc[:: max(1, len(ranked) // 400)]

        left, right = st.columns(2)
        with left:
            section("Concentration of attention",
                    "Cumulative share of impressions taken by the most-shown videos.")
            line = alt.Chart(curve).mark_line(color=BLUE).encode(
                x=alt.X("video_share:Q", title="Share of videos (most shown first)", axis=alt.Axis(format=".0%")),
                y=alt.Y("impression_share:Q", title="Share of impressions", axis=alt.Axis(format=".0%")),
                tooltip=[alt.Tooltip("video_share:Q", title="Top videos", format=".1%"),
                         alt.Tooltip("impression_share:Q", title="Impressions", format=".1%")],
            )
            diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                color=AXIS, strokeDash=[4, 4], strokeWidth=1).encode(x="x:Q", y="y:Q")
            show(diagonal + line)
        with right:
            section("Click rate by video length")
            by_len = (vid.groupby("duration_group", as_index=False)[["impressions", "clicks"]].sum()
                      .assign(click_rate=lambda d: d["clicks"] / d["impressions"]))
            show(alt.Chart(by_len).mark_bar(color=BLUE, width={"band": 0.6}).encode(
                x=alt.X("duration_group:N", title=None, sort=duration_order, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("click_rate:Q", title="Click rate", axis=alt.Axis(format=".0%")),
                tooltip=[alt.Tooltip("duration_group:N", title="Length"), alt.Tooltip("impressions:Q", format=","),
                         alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            ))

        left, right = st.columns(2)
        with left:
            section("Click rate by upload type", "Upload types with at least 1,000 impressions.")
            by_up = (vid.groupby("upload_type", as_index=False)[["impressions", "clicks"]].sum()
                     .assign(click_rate=lambda d: d["clicks"] / d["impressions"]))
            show(alt.Chart(by_up[by_up["impressions"] >= 1000]).mark_bar(color=BLUE).encode(
                y=alt.Y("upload_type:N", title=None, sort="-x"),
                x=alt.X("click_rate:Q", title="Click rate", axis=alt.Axis(format=".0%")),
                tooltip=["upload_type:N", alt.Tooltip("impressions:Q", format=","),
                         alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            ))
        with right:
            section("Top categories by impressions", "Category IDs are anonymised in the dataset.")
            by_tag = (vid.groupby("main_tag", as_index=False)[["impressions", "clicks"]].sum()
                      .assign(click_rate=lambda d: d["clicks"] / d["impressions"],
                              category=lambda d: "Category " + d["main_tag"].astype("Int64").astype(str))
                      .nlargest(12, "impressions"))
            show(alt.Chart(by_tag).mark_bar(color=NAVY).encode(
                y=alt.Y("category:N", title=None, sort="-x"),
                x=alt.X("impressions:Q", title="Impressions", axis=alt.Axis(format="~s")),
                tooltip=["category:N", alt.Tooltip("impressions:Q", format=","),
                         alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            ))

        section("Most-clicked videos", f"Videos with at least {v_min} impressions, ranked by click rate.")
        table = (vid[vid["impressions"] >= v_min]
                 .assign(click_rate=lambda d: d["clicks"] / d["impressions"])
                 .nlargest(15, "click_rate")
                 [["video_id", "main_tag", "upload_type", "duration_s", "impressions", "unique_users",
                   "click_rate", "avg_watch_ratio"]])
        st.dataframe(
            table, hide_index=True, width="stretch",
            column_config={
                "video_id": "Video ID", "main_tag": "Category", "upload_type": "Upload type",
                "duration_s": st.column_config.NumberColumn("Length (s)", format="%.0f"),
                "impressions": st.column_config.NumberColumn("Impressions", format="%d"),
                "unique_users": st.column_config.NumberColumn("Users", format="%d"),
                "click_rate": st.column_config.ProgressColumn("Click rate", min_value=0, max_value=1,
                                                              format="percent"),
                "avg_watch_ratio": st.column_config.NumberColumn("Avg. watch ratio", format="%.2f"),
            },
        )

# ---------------------------------------------------------------------------
# Page 3: Users
# ---------------------------------------------------------------------------
with page_users:
    f = st.columns([2, 1, 1])
    u_degree = f[0].multiselect("User activity level (platform label)", sorted(users["user_active_degree"].unique()),
                                placeholder="All levels", key="u_degree")
    u_min_days = f[1].slider("Min. active days", 1, 31, 1)
    usr = users[users["active_days"] >= u_min_days]
    if u_degree:
        usr = usr[usr["user_active_degree"].isin(u_degree)]

    if usr.empty:
        st.info("No users match the selected filters.")
    else:
        c = st.columns(4)
        kpi(c[0], "Users", f"{len(usr):,}", "recommended feed")
        kpi(c[1], "Median impressions", f"{usr['impressions'].median():,.0f}", "per user")
        kpi(c[2], "Median active days", f"{usr['active_days'].median():.0f}", "out of 31")
        kpi(c[3], "Avg. user click rate", pct(usr["click_rate"].mean()))

        bucket_order = ["1-10", "11-30", "31-100", "Over 100"]
        buckets = (usr.groupby("activity_bucket", as_index=False)
                   .agg(users=("user_id", "count"), impressions=("impressions", "sum"), clicks=("clicks", "sum"))
                   .assign(click_rate=lambda d: d["clicks"] / d["impressions"]))
        left, right = st.columns(2)
        with left:
            section("Users by number of impressions")
            show(alt.Chart(buckets).mark_bar(color=BLUE, width={"band": 0.6}).encode(
                x=alt.X("activity_bucket:N", title="Impressions per user", sort=bucket_order,
                        axis=alt.Axis(labelAngle=0)),
                y=alt.Y("users:Q", title="Users", axis=alt.Axis(format="~s")),
                tooltip=["activity_bucket:N", alt.Tooltip("users:Q", format=",")],
            ))
        with right:
            section("Click rate falls as users watch more", "Heavy users scroll past more videos.")
            show(alt.Chart(buckets).mark_bar(color=NAVY, width={"band": 0.6}).encode(
                x=alt.X("activity_bucket:N", title="Impressions per user", sort=bucket_order,
                        axis=alt.Axis(labelAngle=0)),
                y=alt.Y("click_rate:Q", title="Click rate", axis=alt.Axis(format=".0%")),
                tooltip=["activity_bucket:N", alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            ))

        left, right = st.columns(2)
        with left:
            section("Distribution of user click rate", "Users with at least 10 impressions.")
            show(alt.Chart(usr[usr["impressions"] >= 10]).mark_bar(color=BLUE).encode(
                x=alt.X("click_rate:Q", bin=alt.Bin(step=0.05), title="User click rate",
                        axis=alt.Axis(format=".0%")),
                y=alt.Y("count():Q", title="Users"),
                tooltip=[alt.Tooltip("count():Q", title="Users", format=",")],
            ))
        with right:
            section("Platform activity level", "Label provided by the app.")
            by_deg = (usr.groupby("user_active_degree", as_index=False)
                      .agg(users=("user_id", "count"), impressions=("impressions", "sum"), clicks=("clicks", "sum"))
                      .assign(click_rate=lambda d: d["clicks"] / d["impressions"]))
            show(alt.Chart(by_deg).mark_bar(color=NAVY).encode(
                y=alt.Y("user_active_degree:N", title=None, sort="-x"),
                x=alt.X("users:Q", title="Users", axis=alt.Axis(format="~s")),
                tooltip=["user_active_degree:N", alt.Tooltip("users:Q", format=","),
                         alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            ))

# ---------------------------------------------------------------------------
# Page 4: Model performance
# ---------------------------------------------------------------------------
with page_model:
    gbt = metrics.set_index(["test_set", "model"])
    c = st.columns(4)
    kpi(c[0], "AUC · test week", f"{gbt.loc[('test', 'GBT'), 'auc']:.3f}", "GBT · 0.741 in first version")
    kpi(c[1], "AUC · random videos", f"{gbt.loc[('random_test', 'GBT'), 'auc']:.3f}", "videos the app did not choose")
    kpi(c[2], "Accuracy · test week", pct(gbt.loc[("test", "GBT"), "accuracy"]), "55.1% if always 'no click'")
    kpi(c[3], "NDCG@10 · test week", f"{gbt.loc[('test', 'GBT'), 'ndcg_at_10']:.3f}", "ranking quality per user")

    f = st.columns([1, 1, 2])
    m_set = f[0].selectbox("Test set", ["test", "random_test"],
                           format_func=lambda s: "Test week (recommended feed)" if s == "test" else "Random videos")
    m_metric = f[1].selectbox("Metric", ["auc", "ndcg_at_10"],
                              format_func=lambda s: {"auc": "AUC", "ndcg_at_10": "NDCG@10"}[s])

    left, right = st.columns([1.1, 1])
    with left:
        section("Model comparison", "Evaluated on 2–8 May 2022, after training on earlier days only.")
        comp = metrics[metrics["test_set"] == m_set].copy()
        comp["highlight"] = comp["model"].eq("GBT").map({True: "Selected model", False: "Baseline / alternative"})
        bars = alt.Chart(comp).mark_bar().encode(
            y=alt.Y("model:N", title=None, sort=MODEL_ORDER),
            x=alt.X(f"{m_metric}:Q", title=m_metric.upper().replace("_AT_", "@"),
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("highlight:N", scale=alt.Scale(domain=["Selected model", "Baseline / alternative"],
                                                           range=[BLUE, MUTED]), legend=None),
            tooltip=["model:N", alt.Tooltip(f"{m_metric}:Q", format=".3f")],
        )
        labels = bars.mark_text(align="left", dx=5, color=INK_2, fontSize=11).encode(
            text=alt.Text(f"{m_metric}:Q", format=".3f"), color=alt.value(INK_2))
        show(bars + labels, height=240)
    with right:
        section("Confusion matrix · GBT · test week", "Threshold 0.5.")
        cm = confusion.melt(id_vars="actual", var_name="predicted", value_name="count")
        cm["actual"] = cm["actual"].str.replace("actual: ", "Actual: ")
        cm["predicted"] = cm["predicted"].str.replace("predicted: ", "Predicted: ")
        cm["share"] = cm["count"] / cm["count"].sum()
        base = alt.Chart(cm).encode(
            x=alt.X("predicted:N", title=None, sort=["Predicted: no click", "Predicted: click"],
                    axis=alt.Axis(labelAngle=0, orient="top")),
            y=alt.Y("actual:N", title=None, sort=["Actual: no click", "Actual: click"]),
        )
        heat = base.mark_rect(stroke="#ffffff", strokeWidth=2).encode(
            color=alt.Color("count:Q", scale=alt.Scale(range=["#e6f0fc", "#1b64be"]), legend=None),
            tooltip=["actual:N", "predicted:N", alt.Tooltip("count:Q", format=","),
                     alt.Tooltip("share:Q", format=".1%")])
        text = base.mark_text(fontSize=13, fontWeight=600).encode(
            text=alt.Text("count:Q", format=","),
            color=alt.condition(alt.datum.count > cm["count"].median(), alt.value("#ffffff"), alt.value(INK)))
        show(heat + text, height=210)
        values = confusion.set_index("actual")
        tp = values.loc["actual: click", "predicted: click"]
        fp = values.loc["actual: no click", "predicted: click"]
        fn = values.loc["actual: click", "predicted: no click"]
        precision, recall = tp / (tp + fp), tp / (tp + fn)
        st.caption(f"Precision {precision:.3f} · Recall {recall:.3f} · F1 {2 * precision * recall / (precision + recall):.3f}")

    left, right = st.columns([1.1, 1])
    with left:
        section("Most important features · GBT", "Relative importance in the GBT model; all features sum to 100%.")
        top_n = st.slider("Features shown", 5, 30, 15)
        top_feat = importance.nlargest(top_n, "importance").assign(
            label=lambda d: d["feature"].str.replace("_", " ").str.capitalize())
        show(alt.Chart(top_feat).mark_bar(color=NAVY).encode(
            y=alt.Y("label:N", title=None, sort="-x", axis=alt.Axis(labelLimit=240, labelOverlap=False)),
            x=alt.X("importance:Q", title="Importance", axis=alt.Axis(format=".0%")),
            tooltip=[alt.Tooltip("feature:N", title="Feature"), alt.Tooltip("importance:Q", format=".2%")],
        ), height=max(200, top_n * 22))
    with right:
        section("Improvement over the first version")
        versions = pd.DataFrame({
            "Metric (GBT)": ["Training rows", "Features", "AUC · test week", "AUC · random videos",
                             "Accuracy · test week", "NDCG@10 · test week"],
            "First version": ["122,391", "51", "0.741", "0.668", "67.4%", "0.850"],
            "Current": ["369,334", f"{len(importance)}", f"{gbt.loc[('test', 'GBT'), 'auc']:.3f}",
                        f"{gbt.loc[('random_test', 'GBT'), 'auc']:.3f}",
                        pct(gbt.loc[("test", "GBT"), "accuracy"]),
                        f"{gbt.loc[('test', 'GBT'), 'ndcg_at_10']:.3f}"],
        })
        st.dataframe(versions, hide_index=True, width="stretch")
        section("How the model was evaluated")
        st.markdown(
            """
            - **Time-based split:** trained on 15 Apr – 1 May, tested on 2 – 8 May.
            - **Point-in-time features:** each impression uses only events that happened before it.
            - **No whole-month statistics** are used, so the test week never leaks into training.
            - **AUC** is the main metric because it does not depend on the 0.5 threshold.
            """
        )

# ---------------------------------------------------------------------------
# Page 5: Recommendations
# ---------------------------------------------------------------------------
with page_recs:
    user_ids = sorted(recommendations["user_id"].unique())
    f = st.columns([1, 3])
    selected_user = f[0].selectbox("User ID", user_ids)
    f[1].markdown(
        '<div class="section-note" style="margin-top:2.0rem">Top-10 videos scored by the GBT model for '
        "200 sample users, as of 2 May 2022 (start of the test week). Videos the user had already seen "
        "are excluded.</div>", unsafe_allow_html=True)

    recs = recommendations[recommendations["user_id"] == selected_user].sort_values("rank")
    history = user_tags[user_tags["user_id"] == selected_user]
    profile = users[users["user_id"] == selected_user]

    c = st.columns(4)
    if not profile.empty:
        p = profile.iloc[0]
        kpi(c[0], "Activity level", str(p["user_active_degree"]))
        kpi(c[1], "Impressions", f"{p['impressions']:,}", "whole period, recommended feed")
        kpi(c[2], "Click rate", pct(p["click_rate"]))
    kpi(c[3], "Avg. predicted click probability", pct(recs["score"].mean()), "top-10 list")

    left, right = st.columns([1.25, 1])
    with left:
        section("Recommended videos")
        st.dataframe(
            recs[["rank", "video_id", "main_tag", "upload_type", "duration_s", "score"]],
            hide_index=True, width="stretch", height=388,
            column_config={
                "rank": st.column_config.NumberColumn("Rank", format="%d"),
                "video_id": "Video ID", "main_tag": "Category", "upload_type": "Upload type",
                "duration_s": st.column_config.NumberColumn("Length (s)", format="%.0f"),
                "score": st.column_config.ProgressColumn("Click probability", min_value=0, max_value=1,
                                                         format="percent"),
            },
        )
    with right:
        section("Taste match", "Share of the user's past clicks vs. share of the recommendations, by category.")
        past = history.groupby("main_tag", as_index=False)["clicks"].sum()
        past["share"] = past["clicks"] / max(past["clicks"].sum(), 1)
        past["source"] = "Past clicks"
        rec_share = recs.groupby("main_tag", as_index=False).size().rename(columns={"size": "count"})
        rec_share["share"] = rec_share["count"] / rec_share["count"].sum()
        rec_share["source"] = "Recommended"
        top_tags = pd.concat([past.nlargest(6, "share")["main_tag"], rec_share["main_tag"]]).unique()
        match = pd.concat([past[["main_tag", "share", "source"]], rec_share[["main_tag", "share", "source"]]])
        match = match[match["main_tag"].isin(top_tags)]
        match["category"] = "Category " + match["main_tag"].astype("Int64").astype(str)
        show(alt.Chart(match).mark_bar().encode(
            y=alt.Y("category:N", title=None, sort=alt.EncodingSortField("share", op="max", order="descending")),
            x=alt.X("share:Q", title="Share", axis=alt.Axis(format=".0%")),
            yOffset=alt.YOffset("source:N", sort=["Past clicks", "Recommended"]),
            color=alt.Color("source:N", scale=alt.Scale(domain=["Past clicks", "Recommended"],
                                                        range=[MUTED, BLUE]), title=None),
            tooltip=["category:N", "source:N", alt.Tooltip("share:Q", format=".0%")],
        ), height=330)

# ---------------------------------------------------------------------------
# Page 6: Key findings
# ---------------------------------------------------------------------------
with page_findings:
    left, right = st.columns(2)
    findings_data = [
        ("Attention is highly concentrated.",
         "The top 1% of videos receive 17.6% of all impressions and the top 20% receive 74.9%."),
        ("Most views are short.",
         "49.8% of views cover less than 10% of the video; only 15.5% reach the end."),
        ("Users click more in their favourite category.",
         "Click rate is 50.1% in a user's favourite category vs. 44.9% in other categories."),
        ("Heavy users are more selective.",
         "Click rate drops from 54.5% for users with 1–10 impressions to 41.6% for users with more than 100."),
        ("The app's own ranking matters.",
         "Click rate is 46.4% in the recommended feed vs. 17.6% for randomly shown videos."),
    ]
    model_findings = [
        ("Gradient-Boosted Trees is the best model.",
         "Test AUC 0.761 vs. 0.673 for the popularity baseline and 0.757 for logistic regression."),
        ("The model learned real taste, not only popularity.",
         "On randomly shown videos its AUC is 0.710, compared with 0.545 for popularity."),
        ("Context is the strongest signal.",
         "The user's and the video's click rate in the current app tab are the two most important features."),
        ("Recent behaviour helps.",
         "Activity in the last 24 hours and time since the previous event are among the top 10 features."),
        ("Point-in-time features improved every AUC.",
         "Test AUC rose from 0.741 to 0.761 and random-video AUC from 0.668 to 0.710."),
    ]
    with left:
        section("Data findings (exploratory analysis)")
        for title, detail in findings_data:
            st.markdown(f'<div class="finding">{title}<span>{detail}</span></div>', unsafe_allow_html=True)
    with right:
        section("Model findings")
        for title, detail in model_findings:
            st.markdown(f'<div class="finding">{title}<span>{detail}</span></div>', unsafe_allow_html=True)

    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    st.caption(
        "Source: Gao, C. et al. KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed "
        "Videos. CIKM 2022. https://kuairand.com · Licence CC BY-SA 4.0."
    )
