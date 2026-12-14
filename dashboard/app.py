"""KuaiRand video recommendation dashboard.

Run from the project root:
    streamlit run dashboard/app.py

All tables are prepared with Spark in notebooks 05 and 06; this app only filters and draws them.
"""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DASHBOARD_DIR = PROCESSED_DIR / "dashboard"

st.set_page_config(page_title="KuaiRand Recommendation Analytics", layout="wide")

# ---------------------------------------------------------------------------
# Theme: light and dark palettes (same hues, stepped for each surface)
# ---------------------------------------------------------------------------
DARK = st.context.theme.type == "dark"

PALETTES = {
    "light": {
        "bg": "#f4f5f7", "card": "#ffffff", "border": "#e3e5ea", "ink": "#16181d", "ink2": "#5d6470",
        "grid": "#eceef2", "axis": "#c6cbd3", "shadow": "rgba(16, 24, 40, 0.08)",
        "blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "violet": "#6a4ce2",
        "magenta": "#e0679a", "green": "#008a17", "muted": "#c3ccd8",
        "ramp": ["#b6d5f8", "#1b64be"], "ramp_warm": ["#fcd9c6", "#d9531a"],
    },
    "dark": {
        "bg": "#0e1117", "card": "#161a22", "border": "#262b36", "ink": "#e6e8eb", "ink2": "#9aa1ad",
        "grid": "#232834", "axis": "#3a4150", "shadow": "rgba(0, 0, 0, 0.45)",
        "blue": "#338ced", "orange": "#e76624", "aqua": "#00a888", "violet": "#9887ef",
        "magenta": "#e24d8b", "green": "#0aac23", "muted": "#3a4556",
        "ramp": ["#1b3a63", "#6aabf1"], "ramp_warm": ["#4a2414", "#f18a59"],
    },
}
P = PALETTES["dark" if DARK else "light"]
ACCENTS = [P["blue"], P["aqua"], P["orange"], P["violet"], P["magenta"], P["green"]]
FEED_SCALE = alt.Scale(domain=["Recommended", "Random"], range=[P["blue"], P["orange"]])
MODEL_ORDER = ["Random guess", "Popularity", "ALS", "Logistic Regression", "GBT"]

st.markdown(
    f"""
    <style>
      @keyframes rise {{ from {{opacity: 0; transform: translateY(10px);}} to {{opacity: 1; transform: none;}} }}
      @keyframes grow {{ from {{transform: scaleX(0);}} to {{transform: scaleX(1);}} }}
      @keyframes pulse {{ 0% {{box-shadow: 0 0 0 0 {P['aqua']}66;}} 70% {{box-shadow: 0 0 0 7px transparent;}}
                          100% {{box-shadow: 0 0 0 0 transparent;}} }}

      .block-container {{padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1360px;}}
      #MainMenu, footer {{visibility: hidden;}}

      .hero {{position: relative; background: {P['card']}; border: 1px solid {P['border']}; border-radius: 10px;
              padding: 22px 26px 18px 26px; overflow: hidden; animation: rise .55s ease both;
              box-shadow: 0 1px 2px {P['shadow']};}}
      .hero:before {{content: ""; position: absolute; left: 0; top: 0; height: 3px; width: 100%;
                     background: linear-gradient(90deg, {P['blue']} 0%, {P['blue']} 55%, {P['aqua']} 100%);
                     transform-origin: left; animation: grow .9s ease .1s both;}}
      .hero-kicker {{font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; color: {P['blue']};
                     font-weight: 600; display: flex; align-items: center; gap: 8px;}}
      .live-dot {{width: 7px; height: 7px; border-radius: 50%; background: {P['aqua']};
                  animation: pulse 2.2s infinite;}}
      .hero-title {{font-size: 1.9rem !important; font-weight: 700; color: {P['ink']}; margin: 6px 0 4px 0 !important;
                    letter-spacing: -.015em; line-height: 1.2;}}
      .hero-sub {{color: {P['ink2']}; font-size: .95rem !important; max-width: 900px; margin: 0 !important;}}
      .chips {{display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px;}}
      .chip {{font-size: .76rem; color: {P['ink2']}; border: 1px solid {P['border']}; border-radius: 999px;
              padding: 3px 11px; background: {P['bg']};}}
      .chip b {{color: {P['ink']}; font-weight: 600;}}

      .kpi {{position: relative; background: {P['card']}; border: 1px solid {P['border']}; border-radius: 8px;
             padding: 14px 16px 12px 18px; animation: rise .5s ease both; overflow: hidden;
             transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease;}}
      .kpi:before {{content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: var(--accent);}}
      .kpi:hover {{transform: translateY(-3px); box-shadow: 0 8px 22px {P['shadow']}; border-color: var(--accent);}}
      .kpi-label {{font-size: .7rem; text-transform: uppercase; letter-spacing: .07em; color: {P['ink2']};}}
      .kpi-value {{font-size: 1.6rem; font-weight: 650; color: {P['ink']}; margin-top: 4px;
                   font-variant-numeric: tabular-nums;}}
      .kpi-note {{font-size: .74rem; color: {P['ink2']}; margin-top: 2px; line-height: 1.3;
                  min-height: 1.95em;}}

      [data-testid="stVerticalBlockBorderWrapper"] {{background: {P['card']}; border-color: {P['border']} !important;
              border-radius: 10px !important; animation: rise .6s ease both;
              transition: box-shadow .2s ease, border-color .2s ease;}}
      [data-testid="stVerticalBlockBorderWrapper"]:hover {{box-shadow: 0 6px 20px {P['shadow']};}}
      .card-title {{font-size: 1rem; font-weight: 600; color: {P['ink']}; margin: 0;}}
      .card-note {{font-size: .8rem; color: {P['ink2']}; margin: 2px 0 4px 0;}}

      .stTabs [data-baseweb="tab-list"] {{gap: 1.8rem; border-bottom: 1px solid {P['border']};}}
      .stTabs [data-baseweb="tab"] {{padding: .55rem 0; font-weight: 500; color: {P['ink2']};
                                     transition: color .15s ease;}}
      .stTabs [data-baseweb="tab"]:hover {{color: {P['ink']};}}
      .stTabs [aria-selected="true"] {{color: {P['ink']} !important;}}
      .stTabs [data-baseweb="tab-panel"] {{animation: rise .4s ease both;}}

      .finding {{display: flex; gap: 14px; background: {P['card']}; border: 1px solid {P['border']};
                 border-radius: 8px; padding: 14px 16px; margin-bottom: 10px; animation: rise .5s ease both;
                 transition: transform .18s ease, border-color .18s ease;}}
      .finding:hover {{transform: translateX(4px); border-color: var(--accent);}}
      .finding-num {{flex: 0 0 28px; height: 28px; border-radius: 50%; background: var(--accent); color: #fff;
                     font-size: .8rem; font-weight: 700; display: flex; align-items: center; justify-content: center;}}
      .finding-title {{font-weight: 600; color: {P['ink']}; font-size: .92rem;}}
      .finding-text {{color: {P['ink2']}; font-size: .82rem; margin-top: 2px;}}

      .side-title {{font-size: .7rem; text-transform: uppercase; letter-spacing: .08em; color: {P['ink2']};
                    margin: .2rem 0 .3rem 0;}}
      .footer-note {{color: {P['ink2']}; font-size: .76rem; margin-top: 1.6rem;}}
    </style>
    """,
    unsafe_allow_html=True,
)


@alt.theme.register("dashboard", enable=True)
def dashboard_theme():
    return alt.theme.ThemeConfig({
        "config": {
            "background": "transparent",
            "padding": {"left": 4, "right": 10, "top": 8, "bottom": 4},
            "view": {"stroke": None},
            "font": "system-ui, -apple-system, 'Segoe UI', sans-serif",
            "axis": {
                "labelColor": P["ink2"], "titleColor": P["ink2"], "labelFontSize": 11, "titleFontSize": 11,
                "titleFontWeight": 500, "gridColor": P["grid"], "domainColor": P["axis"], "tickColor": P["axis"],
            },
            "axisX": {"grid": False},
            "axisBand": {"labelOverlap": False},
            "legend": {"labelColor": P["ink2"], "titleColor": P["ink2"], "labelFontSize": 11, "titleFontSize": 11,
                       "orient": "top", "direction": "horizontal", "symbolType": "circle"},
            "bar": {"cornerRadiusEnd": 3},
            "line": {"strokeWidth": 2.2},
        }
    })


alt.theme.enable("dashboard")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def show(chart, height=270):
    st.altair_chart(chart.properties(height=height), width="stretch")


def kpi(column, label, value, note="", i=0):
    accent = ACCENTS[i % len(ACCENTS)]
    column.markdown(
        f'<div class="kpi" style="--accent:{accent}; animation-delay:{i * 0.06:.2f}s">'
        f'<div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
        f'<div class="kpi-note">{note or "&nbsp;"}</div></div>',
        unsafe_allow_html=True,
    )


def card_header(title, note=""):
    st.markdown(f'<p class="card-title">{title}</p>', unsafe_allow_html=True)
    st.markdown(f'<p class="card-note">{note or "&nbsp;"}</p>', unsafe_allow_html=True)


def pct(x, digits=1):
    return f"{x * 100:.{digits}f}%"


def big(n):
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e4:
        return f"{n / 1e3:.1f}K"
    return f"{n:,.0f}"


def line_chart(df, x, y, y_title, y_format, tooltip, color="feed"):
    """Lines with a hover crosshair, legend click to isolate a series, and drag-to-zoom on x."""
    hover = alt.selection_point(fields=[x], nearest=True, on="pointerover", clear="pointerout", empty=False)
    legend = alt.selection_point(fields=[color], bind="legend")
    zoom = alt.selection_interval(bind="scales", encodings=["x"])
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0, tickCount=8)),
        y=alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(format=y_format), scale=alt.Scale(zero=True)),
        color=alt.Color(f"{color}:N", scale=FEED_SCALE, title=None),
    )
    lines = base.mark_line(interpolate="monotone").encode(
        opacity=alt.condition(legend, alt.value(1), alt.value(0.12))).add_params(legend, zoom)
    points = base.mark_circle(size=70, stroke=P["card"], strokeWidth=2).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)), tooltip=tooltip)
    rule = alt.Chart(df).mark_rule(color=P["axis"], strokeDash=[3, 3]).encode(
        x=f"{x}:T", opacity=alt.condition(hover, alt.value(1), alt.value(0))).add_params(hover)
    return lines + rule + points


def hover_bars(chart, field):
    """Dim the other bars while one bar is hovered."""
    hover = alt.selection_point(fields=[field], on="pointerover", clear="pointerout")
    return chart.encode(opacity=alt.condition(hover, alt.value(1), alt.value(0.4))).add_params(hover)


def set_theme(name):
    """Switch Streamlit's own light/dark theme (stored by Streamlit in localStorage) and reload."""
    st.html(
        "<script>localStorage.setItem('stActiveTheme-' + window.location.pathname + '-v2', "
        f"{json.dumps(json.dumps(name))}); window.location.reload();</script>",
        unsafe_allow_javascript=True,
    )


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
gbt = metrics.set_index(["test_set", "model"])

# ---------------------------------------------------------------------------
# Sidebar: appearance and Overview filters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-title">Appearance</div>', unsafe_allow_html=True)
    dark_choice = st.toggle("Dark mode", value=DARK)
    if dark_choice != DARK:
        set_theme("Dark" if dark_choice else "Light")

    st.divider()
    st.markdown('<div class="side-title">Overview filters</div>', unsafe_allow_html=True)
    min_day, max_day = activity["event_date"].min().date(), activity["event_date"].max().date()
    date_range = st.date_input("Date range", value=(min_day, max_day), min_value=min_day, max_value=max_day)
    feeds = st.multiselect("Feed", ["Recommended", "Random"], default=["Recommended", "Random"],
                           help="Recommended: videos chosen by the app. Random: videos shown at random.")
    tabs_selected = st.multiselect("App tab", sorted(activity["tab"].unique()), placeholder="All tabs")
    degrees_selected = st.multiselect("User activity level", sorted(activity["user_active_degree"].unique()),
                                      placeholder="All levels")
    st.caption("These filters apply to the Overview page. Other pages have their own controls.")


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


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero">
      <div class="hero-kicker"><span class="live-dot"></span>Big Data Analytics · Apache Spark</div>
      <p class="hero-title">Short-Video Recommendation Analytics</p>
      <p class="hero-sub">How users interact with short videos on the Kuaishou app, and a click-prediction model
      that ranks videos for each user. All data processing and model training were done with PySpark.</p>
      <div class="chips">
        <span class="chip"><b>Dataset</b> KuaiRand-Pure</span>
        <span class="chip"><b>Period</b> 9 Apr – 8 May 2022</span>
        <span class="chip"><b>Interactions</b> 2.6M</span>
        <span class="chip"><b>Users</b> 27,285</span>
        <span class="chip"><b>Videos</b> 7,583</span>
        <span class="chip"><b>Model</b> Gradient-Boosted Trees · test AUC {gbt.loc[('test', 'GBT'), 'auc']:.3f}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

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
        kpi(c[0], "Impressions", big(imp), "videos shown", 0)
        kpi(c[1], "Active users", f"{au['user_id'].nunique():,}", "distinct users", 1)
        kpi(c[2], "Click rate", pct(clk / imp), f"{big(clk)} clicks", 2)
        kpi(c[3], "Long-view rate", pct(act["long_views"].sum() / imp), "watched 18 s or to the end", 3)
        kpi(c[4], "Like rate", pct(act["likes"].sum() / imp, 2), f"{big(act['likes'].sum())} likes", 4)
        kpi(c[5], "Avg. watch ratio", f"{act['watch_ratio_sum'].sum() / act['watch_ratio_n'].sum():.2f}",
            "play time ÷ video length", 5)
        st.write("")

        daily = (act.groupby(["event_date", "feed"], as_index=False)[["impressions", "clicks"]].sum()
                 .assign(click_rate=lambda d: d["clicks"] / d["impressions"]))
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_header("Daily impressions", "Hover for values · click the legend to isolate a feed · drag to zoom")
            show(line_chart(daily, "event_date", "impressions", "Impressions", "~s",
                            [alt.Tooltip("event_date:T", title="Date", format="%d %b %Y"),
                             alt.Tooltip("feed:N", title="Feed"),
                             alt.Tooltip("impressions:Q", title="Impressions", format=",")]))
        with right, st.container(border=True):
            card_header("Daily click rate", "Share of shown videos that were clicked or played")
            show(line_chart(daily, "event_date", "click_rate", "Click rate", ".0%",
                            [alt.Tooltip("event_date:T", title="Date", format="%d %b %Y"),
                             alt.Tooltip("feed:N", title="Feed"),
                             alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")]))

        hourly = (act.groupby(["hour", "feed"], as_index=False)[["impressions", "clicks"]].sum()
                  .assign(click_rate=lambda d: d["clicks"] / d["impressions"]))
        by_tab = (act.groupby("tab", as_index=False)[["impressions", "clicks"]].sum()
                  .assign(click_rate=lambda d: d["clicks"] / d["impressions"],
                          tab_label=lambda d: "Tab " + d["tab"].astype(str)))
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_header("Activity by hour of day", "Impressions per hour, all selected days combined")
            chart = alt.Chart(hourly).mark_bar(width={"band": 0.78}).encode(
                x=alt.X("hour:O", title="Hour of day", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("impressions:Q", title="Impressions", axis=alt.Axis(format="~s"), stack=True),
                color=alt.Color("feed:N", scale=FEED_SCALE, title=None),
                tooltip=[alt.Tooltip("hour:O", title="Hour"), alt.Tooltip("feed:N", title="Feed"),
                         alt.Tooltip("impressions:Q", format=","),
                         alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            )
            show(hover_bars(chart, "hour"))
        with right, st.container(border=True):
            card_header("Click rate by app tab", "In single-column tabs a 'click' is a valid play, so rates differ")
            chart = alt.Chart(by_tab[by_tab["impressions"] >= 100]).mark_bar().encode(
                y=alt.Y("tab_label:N", title=None, sort="-x"),
                x=alt.X("click_rate:Q", title="Click rate", axis=alt.Axis(format=".0%")),
                color=alt.Color("click_rate:Q", scale=alt.Scale(range=P["ramp"]), legend=None),
                tooltip=[alt.Tooltip("tab_label:N", title="Tab"), alt.Tooltip("impressions:Q", format=","),
                         alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            )
            show(hover_bars(chart, "tab_label"))

# ---------------------------------------------------------------------------
# Page 2: Videos
# ---------------------------------------------------------------------------
with page_videos:
    f = st.columns([1, 1.4, 1.4, 1])
    v_feed = f[0].selectbox("Feed", ["Recommended", "Random"], key="v_feed")
    v_upload = f[1].multiselect("Upload type", sorted(videos["upload_type"].dropna().unique()),
                                placeholder="All upload types")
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
        kpi(c[0], "Videos", f"{len(ranked):,}", f"{v_feed.lower()} feed", 0)
        kpi(c[1], "Impressions", big(total), "", 1)
        kpi(c[2], "Click rate", pct(ranked["clicks"].sum() / total), "", 2)
        kpi(c[3], "Share of top 1% videos", pct(top1), "of all impressions", 3)
        st.write("")

        ranked["video_share"] = (ranked.index + 1) / len(ranked)
        ranked["impression_share"] = ranked["impressions"].cumsum() / total
        curve = ranked.iloc[:: max(1, len(ranked) // 400)]

        left, right = st.columns(2)
        with left, st.container(border=True):
            card_header("Concentration of attention", "Cumulative share of impressions taken by the most-shown videos")
            hover = alt.selection_point(fields=["video_share"], nearest=True, on="pointerover",
                                        clear="pointerout", empty=False)
            base = alt.Chart(curve).encode(
                x=alt.X("video_share:Q", title="Share of videos (most shown first)", axis=alt.Axis(format=".0%")),
                y=alt.Y("impression_share:Q", title="Share of impressions", axis=alt.Axis(format=".0%")))
            area = base.mark_area(color=P["blue"], opacity=0.12, interpolate="monotone")
            line = base.mark_line(color=P["blue"], interpolate="monotone")
            point = base.mark_circle(size=70, color=P["blue"], stroke=P["card"], strokeWidth=2).encode(
                opacity=alt.condition(hover, alt.value(1), alt.value(0)),
                tooltip=[alt.Tooltip("video_share:Q", title="Top videos", format=".1%"),
                         alt.Tooltip("impression_share:Q", title="Share of impressions", format=".1%")],
            ).add_params(hover)
            diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                color=P["axis"], strokeDash=[4, 4], strokeWidth=1).encode(x="x:Q", y="y:Q")
            show(diagonal + area + line + point)
        with right, st.container(border=True):
            card_header("Click rate by video length", "Darker bars mean a higher click rate")
            by_len = (vid.groupby("duration_group", as_index=False)[["impressions", "clicks"]].sum()
                      .assign(click_rate=lambda d: d["clicks"] / d["impressions"]))
            chart = alt.Chart(by_len).mark_bar(width={"band": 0.6}).encode(
                x=alt.X("duration_group:N", title=None, sort=duration_order, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("click_rate:Q", title="Click rate", axis=alt.Axis(format=".0%")),
                color=alt.Color("click_rate:Q", scale=alt.Scale(range=P["ramp"]), legend=None),
                tooltip=[alt.Tooltip("duration_group:N", title="Length"), alt.Tooltip("impressions:Q", format=","),
                         alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            )
            show(hover_bars(chart, "duration_group"))

        left, right = st.columns(2)
        with left, st.container(border=True):
            card_header("Click rate by upload type", "Upload types with at least 1,000 impressions")
            by_up = (vid.groupby("upload_type", as_index=False)[["impressions", "clicks"]].sum()
                     .assign(click_rate=lambda d: d["clicks"] / d["impressions"]))
            chart = alt.Chart(by_up[by_up["impressions"] >= 1000]).mark_bar().encode(
                y=alt.Y("upload_type:N", title=None, sort="-x"),
                x=alt.X("click_rate:Q", title="Click rate", axis=alt.Axis(format=".0%")),
                color=alt.Color("click_rate:Q", scale=alt.Scale(range=P["ramp"]), legend=None),
                tooltip=[alt.Tooltip("upload_type:N", title="Upload type"), alt.Tooltip("impressions:Q", format=","),
                         alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            )
            show(hover_bars(chart, "upload_type"))
        with right, st.container(border=True):
            card_header("Top categories by impressions", "Category IDs are anonymised in the dataset")
            by_tag = (vid.groupby("main_tag", as_index=False)[["impressions", "clicks"]].sum()
                      .assign(click_rate=lambda d: d["clicks"] / d["impressions"],
                              category=lambda d: "Category " + d["main_tag"].astype("Int64").astype(str))
                      .nlargest(12, "impressions"))
            chart = alt.Chart(by_tag).mark_bar(color=P["aqua"]).encode(
                y=alt.Y("category:N", title=None, sort="-x"),
                x=alt.X("impressions:Q", title="Impressions", axis=alt.Axis(format="~s")),
                tooltip=[alt.Tooltip("category:N", title="Category"), alt.Tooltip("impressions:Q", format=","),
                         alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            )
            show(hover_bars(chart, "category"))

        with st.container(border=True):
            card_header("Most-clicked videos", f"Videos with at least {v_min} impressions, ranked by click rate")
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
    u_min_days = f[1].slider("Min. active days", 1, 30, 1)
    usr = users[users["active_days"] >= u_min_days]
    if u_degree:
        usr = usr[usr["user_active_degree"].isin(u_degree)]

    if usr.empty:
        st.info("No users match the selected filters.")
    else:
        c = st.columns(4)
        kpi(c[0], "Users", f"{len(usr):,}", "recommended feed", 0)
        kpi(c[1], "Median impressions", f"{usr['impressions'].median():,.0f}", "per user", 1)
        kpi(c[2], "Median active days", f"{usr['active_days'].median():.0f}", "out of 30", 2)
        kpi(c[3], "Avg. user click rate", pct(usr["click_rate"].mean()), "", 3)
        st.write("")

        bucket_order = ["1-10", "11-30", "31-100", "Over 100"]
        buckets = (usr.groupby("activity_bucket", as_index=False)
                   .agg(users=("user_id", "count"), impressions=("impressions", "sum"), clicks=("clicks", "sum"))
                   .assign(click_rate=lambda d: d["clicks"] / d["impressions"]))
        left, right = st.columns(2)
        with left, st.container(border=True):
            card_header("Users by number of impressions", "How many videos each user was shown")
            chart = alt.Chart(buckets).mark_bar(color=P["blue"], width={"band": 0.6}).encode(
                x=alt.X("activity_bucket:N", title="Impressions per user", sort=bucket_order,
                        axis=alt.Axis(labelAngle=0)),
                y=alt.Y("users:Q", title="Users", axis=alt.Axis(format="~s")),
                tooltip=[alt.Tooltip("activity_bucket:N", title="Impressions"), alt.Tooltip("users:Q", format=",")],
            )
            show(hover_bars(chart, "activity_bucket"))
        with right, st.container(border=True):
            card_header("Click rate falls as users watch more", "Heavy users scroll past more videos")
            chart = alt.Chart(buckets).mark_bar(width={"band": 0.6}).encode(
                x=alt.X("activity_bucket:N", title="Impressions per user", sort=bucket_order,
                        axis=alt.Axis(labelAngle=0)),
                y=alt.Y("click_rate:Q", title="Click rate", axis=alt.Axis(format=".0%")),
                color=alt.Color("click_rate:Q", scale=alt.Scale(range=P["ramp_warm"]), legend=None),
                tooltip=[alt.Tooltip("activity_bucket:N", title="Impressions"),
                         alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            )
            show(hover_bars(chart, "activity_bucket"))

        left, right = st.columns(2)
        with left, st.container(border=True):
            card_header("Distribution of user click rate", "Users with at least 10 impressions")
            show(alt.Chart(usr[usr["impressions"] >= 10]).mark_bar(color=P["violet"], opacity=0.9).encode(
                x=alt.X("click_rate:Q", bin=alt.Bin(step=0.05), title="User click rate", axis=alt.Axis(format=".0%")),
                y=alt.Y("count():Q", title="Users"),
                tooltip=[alt.Tooltip("count():Q", title="Users", format=",")],
            ))
        with right, st.container(border=True):
            card_header("Platform activity level", "Label provided by the app")
            by_deg = (usr.groupby("user_active_degree", as_index=False)
                      .agg(users=("user_id", "count"), impressions=("impressions", "sum"), clicks=("clicks", "sum"))
                      .assign(click_rate=lambda d: d["clicks"] / d["impressions"]))
            chart = alt.Chart(by_deg).mark_bar(color=P["aqua"]).encode(
                y=alt.Y("user_active_degree:N", title=None, sort="-x"),
                x=alt.X("users:Q", title="Users", axis=alt.Axis(format="~s")),
                tooltip=[alt.Tooltip("user_active_degree:N", title="Level"), alt.Tooltip("users:Q", format=","),
                         alt.Tooltip("click_rate:Q", title="Click rate", format=".1%")],
            )
            show(hover_bars(chart, "user_active_degree"))

# ---------------------------------------------------------------------------
# Page 4: Model performance
# ---------------------------------------------------------------------------
with page_model:
    c = st.columns(4)
    kpi(c[0], "AUC · test week", f"{gbt.loc[('test', 'GBT'), 'auc']:.3f}", "GBT · 0.741 in the first version", 0)
    kpi(c[1], "AUC · random videos", f"{gbt.loc[('random_test', 'GBT'), 'auc']:.3f}",
        "videos the app did not choose", 1)
    kpi(c[2], "Accuracy · test week", pct(gbt.loc[("test", "GBT"), "accuracy"]), "55.1% if always 'no click'", 2)
    kpi(c[3], "NDCG@10 · test week", f"{gbt.loc[('test', 'GBT'), 'ndcg_at_10']:.3f}", "ranking quality per user", 3)
    st.write("")

    left, right = st.columns([1.1, 1])
    with left, st.container(border=True):
        card_header("Model comparison", "Evaluated on 2–8 May 2022, after training on earlier days only")
        f = st.columns(2)
        m_set = f[0].selectbox("Test set", ["test", "random_test"],
                               format_func=lambda s: "Test week (recommended feed)" if s == "test" else "Random videos")
        m_metric = f[1].selectbox("Metric", ["auc", "ndcg_at_10"],
                                  format_func=lambda s: {"auc": "AUC", "ndcg_at_10": "NDCG@10"}[s])
        comp = metrics[metrics["test_set"] == m_set].copy()
        comp["role"] = comp["model"].map(lambda m: "Selected model" if m == "GBT"
                                         else "Machine learning" if m == "Logistic Regression" else "Baseline")
        bars = alt.Chart(comp).mark_bar(height={"band": 0.62}).encode(
            y=alt.Y("model:N", title=None, sort=MODEL_ORDER),
            x=alt.X(f"{m_metric}:Q", title={"auc": "AUC", "ndcg_at_10": "NDCG@10"}[m_metric],
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("role:N", title=None, scale=alt.Scale(
                domain=["Selected model", "Machine learning", "Baseline"], range=[P["blue"], P["aqua"], P["muted"]])),
            tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip(f"{m_metric}:Q", title="Score", format=".3f")],
        )
        labels = alt.Chart(comp).mark_text(align="left", dx=6, fontSize=11, fontWeight=600, color=P["ink2"]).encode(
            y=alt.Y("model:N", sort=MODEL_ORDER), x=f"{m_metric}:Q", text=alt.Text(f"{m_metric}:Q", format=".3f"))
        show(hover_bars(bars, "model") + labels, height=230)
    with right, st.container(border=True):
        card_header("Confusion matrix · GBT · test week", "Blue cells are correct, orange cells are errors (threshold 0.5)")
        cm = confusion.melt(id_vars="actual", var_name="predicted", value_name="count")
        cm["kind"] = (cm["actual"].str.replace("actual: ", "") == cm["predicted"].str.replace("predicted: ", "")).map(
            {True: "Correct", False: "Error"})
        cm["actual"] = cm["actual"].str.replace("actual: ", "Actual: ")
        cm["predicted"] = cm["predicted"].str.replace("predicted: ", "Predicted: ")
        cm["share"] = cm["count"] / cm["count"].sum()
        base = alt.Chart(cm).encode(
            x=alt.X("predicted:N", title=None, sort=["Predicted: no click", "Predicted: click"],
                    axis=alt.Axis(labelAngle=0, orient="top")),
            y=alt.Y("actual:N", title=None, sort=["Actual: no click", "Actual: click"]),
        )
        heat = base.mark_rect(cornerRadius=6, stroke=P["card"], strokeWidth=4).encode(
            color=alt.Color("kind:N", scale=alt.Scale(domain=["Correct", "Error"], range=[P["blue"], P["orange"]]),
                            legend=None),
            opacity=alt.Opacity("count:Q", scale=alt.Scale(range=[0.55, 1]), legend=None),
            tooltip=[alt.Tooltip("actual:N", title="Actual"), alt.Tooltip("predicted:N", title="Predicted"),
                     alt.Tooltip("count:Q", title="Rows", format=","), alt.Tooltip("share:Q", format=".1%")])
        text = base.mark_text(fontSize=15, fontWeight=700, color="#ffffff", dy=-6).encode(
            text=alt.Text("count:Q", format=","))
        sub = base.mark_text(fontSize=11, dy=12, color="#ffffff").encode(text=alt.Text("share:Q", format=".1%"))
        show(heat + text + sub, height=230)
        values = confusion.set_index("actual")
        tp = values.loc["actual: click", "predicted: click"]
        fp = values.loc["actual: no click", "predicted: click"]
        fn = values.loc["actual: click", "predicted: no click"]
        precision, recall = tp / (tp + fp), tp / (tp + fn)
        m = st.columns(3)
        m[0].metric("Precision", f"{precision:.3f}")
        m[1].metric("Recall", f"{recall:.3f}")
        m[2].metric("F1 score", f"{2 * precision * recall / (precision + recall):.3f}")

    left, right = st.columns([1.1, 1])
    with left, st.container(border=True):
        card_header("Most important features · GBT", "Relative importance in the model; all features sum to 100%")
        top_n = st.slider("Features shown", 5, 30, 15)
        top_feat = importance.nlargest(top_n, "importance").assign(
            label=lambda d: d["feature"].str.replace("_", " ").str.capitalize())
        chart = alt.Chart(top_feat).mark_bar().encode(
            y=alt.Y("label:N", title=None, sort="-x", axis=alt.Axis(labelLimit=240)),
            x=alt.X("importance:Q", title="Importance", axis=alt.Axis(format=".0%")),
            color=alt.Color("importance:Q", scale=alt.Scale(range=P["ramp"]), legend=None),
            tooltip=[alt.Tooltip("feature:N", title="Feature"), alt.Tooltip("importance:Q", format=".2%")],
        )
        show(hover_bars(chart, "label"), height=max(200, top_n * 22))
    with right, st.container(border=True):
        card_header("Improvement over the first version", "Same test week, same metrics")
        versions = pd.DataFrame({
            "Metric (GBT)": ["Training rows", "Features", "AUC · test week", "AUC · random videos",
                             "Accuracy · test week", "NDCG@10 · test week"],
            "First version": ["122,391", "51", "0.741", "0.668", "67.4%", "0.850"],
            "Current": ["369,334", f"{len(importance)}", f"{gbt.loc[('test', 'GBT'), 'auc']:.3f}",
                        f"{gbt.loc[('random_test', 'GBT'), 'auc']:.3f}",
                        pct(gbt.loc[("test", "GBT"), "accuracy"]), f"{gbt.loc[('test', 'GBT'), 'ndcg_at_10']:.3f}"],
        })
        st.dataframe(versions, hide_index=True, width="stretch")
        card_header("How the model was evaluated")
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
    f = st.columns([1, 3])
    selected_user = f[0].selectbox("User ID", sorted(recommendations["user_id"].unique()))
    f[1].markdown(
        '<p class="card-note" style="margin-top:2.1rem">Top-10 videos scored by the GBT model for 200 sample users, '
        "as of 2 May 2022 (start of the test week). Videos the user had already seen are excluded.</p>",
        unsafe_allow_html=True)

    recs = recommendations[recommendations["user_id"] == selected_user].sort_values("rank")
    history = user_tags[user_tags["user_id"] == selected_user]
    profile = users[users["user_id"] == selected_user]

    c = st.columns(4)
    if not profile.empty:
        p = profile.iloc[0]
        kpi(c[0], "Activity level", str(p["user_active_degree"]).replace("_", " "), "platform label", 0)
        kpi(c[1], "Impressions", f"{p['impressions']:,}", "whole period, recommended feed", 1)
        kpi(c[2], "Click rate", pct(p["click_rate"]), "user's own history", 2)
    kpi(c[3], "Avg. predicted click probability", pct(recs["score"].mean()), "top-10 list", 3)
    st.write("")

    left, right = st.columns([1.25, 1])
    with left, st.container(border=True):
        card_header("Recommended videos", "Ranked by the predicted probability of a click")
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
    with right, st.container(border=True):
        card_header("Taste match", "Share of the user's past clicks vs. share of the recommendations, by category")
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
        legend = alt.selection_point(fields=["source"], bind="legend")
        show(alt.Chart(match).mark_bar().encode(
            y=alt.Y("category:N", title=None, sort=alt.EncodingSortField("share", op="max", order="descending")),
            x=alt.X("share:Q", title="Share", axis=alt.Axis(format=".0%")),
            yOffset=alt.YOffset("source:N", sort=["Past clicks", "Recommended"]),
            color=alt.Color("source:N", scale=alt.Scale(domain=["Past clicks", "Recommended"],
                                                        range=[P["aqua"], P["blue"]]), title=None),
            opacity=alt.condition(legend, alt.value(1), alt.value(0.15)),
            tooltip=[alt.Tooltip("category:N", title="Category"), alt.Tooltip("source:N", title="Series"),
                     alt.Tooltip("share:Q", format=".0%")],
        ).add_params(legend), height=330)

# ---------------------------------------------------------------------------
# Page 6: Key findings
# ---------------------------------------------------------------------------
with page_findings:
    data_findings = [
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

    def findings(items, start_accent):
        for i, (title, detail) in enumerate(items):
            accent = ACCENTS[(start_accent + i) % len(ACCENTS)]
            st.markdown(
                f'<div class="finding" style="--accent:{accent}; animation-delay:{i * 0.07:.2f}s">'
                f'<div class="finding-num">{i + 1}</div><div><div class="finding-title">{title}</div>'
                f'<div class="finding-text">{detail}</div></div></div>',
                unsafe_allow_html=True,
            )

    left, right = st.columns(2)
    with left:
        card_header("Data findings", "From the exploratory analysis (notebook 04)")
        findings(data_findings, 0)
    with right:
        card_header("Model findings", "From the recommendation model (notebook 05)")
        findings(model_findings, 3)

st.markdown(
    '<p class="footer-note">Source: Gao, C. et al. KuaiRand: An Unbiased Sequential Recommendation Dataset with '
    "Randomly Exposed Videos. CIKM 2022 · kuairand.com · Licence CC BY-SA 4.0. "
    "Processing: Apache Spark (PySpark) · Dashboard: Streamlit and Vega-Lite.</p>",
    unsafe_allow_html=True,
)
