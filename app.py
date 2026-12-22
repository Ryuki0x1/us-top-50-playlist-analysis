"""Interactive historical dashboard for Unified Mentor project 31472."""

import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from playlist import DEFAULT_CSV, DatasetError, artists, content, load_playlist, songs, with_scores

st.set_page_config(
    page_title="U.S. Top 50 Playlist",
    layout="wide",
    initial_sidebar_state="auto",
)

RANK_BANDS = ["1–10", "11–20", "21–50"]
CUTOFFS = ["Top 10", "Top 20", "Top 50"]
EXPLICIT_ORDER = ["Non-explicit", "Explicit"]
PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["select2d", "lasso2d"],
}
FILTER_KEYS = (
    "dates",
    "artist_filter",
    "song_filter",
    "rank_filter",
    "album_filter",
    "skip_unchanged",
    "include_zero",
)
TRACK_PLOT_KEYS = ("track_comparison", "chart_track_rank", "chart_track_rolling")
TRACK_STATE_KEYS = (*TRACK_PLOT_KEYS, "track_sort")
SAMPLE_LIMIT = 2_000
SAMPLE_SEED = 31472


@st.cache_data(show_spinner="Loading playlist snapshots…")
def cached_playlist(path: str, modified_ns: int, size: int):
    return load_playlist(Path(path))


def clear_track_plots() -> None:
    for key in TRACK_PLOT_KEYS:
        st.session_state.pop(key, None)


def reset_filters() -> None:
    for key in (*FILTER_KEYS, *TRACK_STATE_KEYS):
        st.session_state.pop(key, None)


def iso_dates(dates) -> str:
    return ", ".join(pd.Timestamp(day).strftime("%Y-%m-%d") for day in dates) or "none"


def date_presets(eligible_dates: list[date]) -> dict[str, tuple[date, date]]:
    if not eligible_dates:
        return {}
    first, last = eligible_dates[0], eligible_dates[-1]
    presets: dict[str, tuple[date, date]] = {}
    seen: set[tuple[date, date]] = set()

    def add(label: str, start: date, end: date) -> None:
        endpoints = (start, end)
        if endpoints in seen:
            return
        seen.add(endpoints)
        presets[label] = endpoints

    add("Full span", first, last)
    trailing_start = next(day for day in eligible_dates if day >= last - timedelta(days=89))
    add("Last 90 calendar days", trailing_start, last)
    for year in sorted({day.year for day in eligible_dates}):
        year_dates = [day for day in eligible_dates if day.year == year]
        add(f"{year} (source-labeled)", year_dates[0], year_dates[-1])
    return presets


def sample_rows(frame: pd.DataFrame, limit: int = SAMPLE_LIMIT) -> pd.DataFrame:
    return frame.sample(min(len(frame), limit), random_state=SAMPLE_SEED)


def missing_score_message(scope: str) -> str:
    return (
        f"No popularity scores are available for {scope} under the selected filters "
        "and sensitivity settings."
    )


def monthly_artist_share(frame: pd.DataFrame, artist_names: dict[str, str]):
    top_keys = frame.groupby("artist_key").size().nlargest(5).index
    monthly = frame.assign(month=frame["date"].dt.to_period("M").dt.to_timestamp())
    months = pd.date_range(monthly["month"].min(), monthly["month"].max(), freq="MS")
    totals = monthly.groupby("month").size().reindex(months)
    by_artist = monthly.groupby(["month", "artist_key"]).size().reset_index(name="slots")
    by_artist = by_artist.loc[by_artist["artist_key"].isin(top_keys)]
    grid = pd.MultiIndex.from_product([months, top_keys], names=["month", "artist_key"]).to_frame(
        index=False
    )
    by_artist = grid.merge(by_artist, on=["month", "artist_key"], how="left")
    by_artist["slots"] = by_artist["slots"].fillna(0).astype(int)
    by_artist["artist"] = by_artist["artist_key"].map(artist_names)
    by_artist["share"] = 100 * by_artist["slots"] / by_artist["month"].map(totals)
    return by_artist, months, top_keys


def provenance_caption(data) -> str:
    raw_start = data.raw["date"].min().strftime("%Y-%m-%d")
    raw_end = data.raw["date"].max().strftime("%Y-%m-%d")
    eligible = data.daily["date"].nunique()
    conflicts = iso_dates(data.conflicting_dates)
    missing = iso_dates(data.missing_dates)
    return (
        "Source date labels as exported (upstream calendar provenance unverified) · "
        f"source span {raw_start} to {raw_end} · {eligible:,} eligible dates · "
        f"excluded colliding dates: {conflicts} · missing dates: {missing}"
    )


def coverage_panel(data) -> None:
    raw_start = data.raw["date"].min().strftime("%Y-%m-%d")
    raw_end = data.raw["date"].max().strftime("%Y-%m-%d")
    with st.expander("Coverage, provenance and conflicting rows"):
        st.write(
            "Source date labels are shown as exported; their upstream calendar provenance "
            "is unverified. Dates with two full snapshots are excluded from daily measures. "
            "Rank movement, entries and exits require adjacent eligible calendar dates."
        )
        st.write(f"Raw source range: {raw_start} to {raw_end} ({len(data.raw):,} source rows).")
        if data.daily.empty:
            st.write("Eligible date range: none (0 eligible dates).")
        else:
            eligible_start = data.daily["date"].min().strftime("%Y-%m-%d")
            eligible_end = data.daily["date"].max().strftime("%Y-%m-%d")
            st.write(
                f"Eligible date range: {eligible_start} to {eligible_end} "
                f"({data.daily['date'].nunique():,} eligible dates)."
            )
        st.write("Missing dates:", iso_dates(data.missing_dates))
        st.write("Excluded colliding dates:", iso_dates(data.conflicting_dates))
        st.write(
            "Track proxies pair normalized full song titles with whole artist credits; "
            "collaborations remain intact. Artist slot share is the percentage of matching "
            "chart slots. Rank volatility is sample standard deviation and requires two "
            "observations. Popularity is a supplied 0–100 index; zero scores and unchanged "
            "adjacent rankings remain in the default view. Rolling popularity averages "
            "observed supplied scores over seven calendar days."
        )
        if data.conflicting_dates:
            st.caption(
                "Both colliding snapshots are shown below as source evidence; colliding "
                "dates are excluded from all daily measures."
            )
            conflict = data.raw.loc[
                data.raw["conflict"],
                [
                    "date",
                    "source_row",
                    "snapshot_seq",
                    "position",
                    "song",
                    "artist",
                    "popularity",
                    "duration_ms",
                    "album_type",
                    "is_explicit",
                ],
            ]
            table(
                conflict,
                alt=(
                    f"Table of {len(conflict):,} conflicting source rows showing source row, "
                    "snapshot sequence, rank, song, artist, supplied popularity score, duration "
                    "in milliseconds, album type and explicit flag."
                ),
                column_config={
                    "date": st.column_config.DateColumn(
                        "Source date", format="YYYY-MM-DD", pinned=True
                    ),
                    "source_row": st.column_config.NumberColumn("Source row", format="%d"),
                    "snapshot_seq": st.column_config.NumberColumn("Snapshot", format="%d"),
                    "position": st.column_config.NumberColumn("Rank", format="%d"),
                    "song": st.column_config.TextColumn("Song"),
                    "artist": st.column_config.TextColumn("Artist credit"),
                    "popularity": st.column_config.NumberColumn("Popularity score", format="%d"),
                    "duration_ms": st.column_config.NumberColumn("Duration (ms)", format="%d"),
                    "album_type": st.column_config.TextColumn("Album type"),
                    "is_explicit": st.column_config.CheckboxColumn("Explicit"),
                },
            )
        else:
            st.caption("No colliding snapshot dates were found in the source.")


def filter_summary(
    interval,
    low_rank: int,
    high_rank: int,
    artist_keys: list[str],
    tracks: list[int],
    album_types,
    skip_unchanged: bool,
    include_zero: bool,
) -> str:
    if len(interval) == 2:
        dates = f"{interval[0]:%Y-%m-%d} to {interval[1]:%Y-%m-%d}"
    elif len(interval) == 1:
        dates = f"incomplete ({interval[0]:%Y-%m-%d})"
    else:
        dates = "incomplete"
    artists_text = f"{len(artist_keys)} selected" if artist_keys else "all"
    songs_text = f"{len(tracks)} selected" if tracks else "all"
    albums_text = (
        ", ".join(sorted(album.title() for album in album_types)) if album_types else "all"
    )
    zero_text = "included" if include_zero else "excluded"
    repeat_text = "excluded" if skip_unchanged else "included"
    return (
        f"Active filters — Dates {dates} · Rank {low_rank}–{high_rank} · "
        f"Artists {artists_text} · Songs {songs_text} · Albums {albums_text} · "
        f"Zero scores {zero_text} · Repeated rankings {repeat_text}"
    )


def table(frame: pd.DataFrame, *, alt: str, column_config=None) -> None:
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config=column_config,
        placeholder="—",
        alt=alt,
    )


def chart(
    figure,
    *,
    alt: str,
    key: str,
    height: int = 350,
    show_legend: bool = True,
    hovermode: str = "closest",
    line_chart: bool = False,
) -> None:
    if line_chart:
        figure.update_traces(connectgaps=False, mode="lines+markers", marker={"size": 4})
        for trace in figure.data:
            line_color = getattr(getattr(trace, "line", None), "color", None)
            if line_color:
                trace.marker.color = line_color
    figure.update_layout(
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "title_text": "",
        },
        margin={"l": 12, "r": 12, "t": 48, "b": 36},
        hovermode=hovermode,
        showlegend=show_legend,
    )
    st.plotly_chart(
        figure,
        width="stretch",
        height=height,
        theme="streamlit",
        key=key,
        alt=alt,
        config=PLOTLY_CONFIG,
    )


def invert_rank_axis(figure, low_rank: int, high_rank: int) -> None:
    figure.update_yaxes(
        autorange="reversed",
        range=[high_rank + 0.5, low_rank - 0.5],
        title_text="Rank (1 = best)",
    )


def render_timeline(frame: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp) -> None:
    events = frame.assign(
        Entries=frame["entered"].astype(float).where(frame["prior_day_valid"]),
        Exits=frame["exits_next_day"].astype(float).where(frame["next_day_valid"]),
    )
    counts = events.groupby("date")[["Entries", "Exits"]].sum(min_count=1)
    counts["Top 10 slots"] = frame.groupby("date")["position"].apply(
        lambda ranks: ranks.le(10).sum()
    )
    rates = counts.reindex(pd.date_range(lo, hi)).rename_axis("date").reset_index()
    activity = px.line(
        rates,
        x="date",
        y=["Entries", "Exits", "Top 10 slots"],
        labels={"date": "Source date", "value": "Chart slots", "variable": "Measure"},
        render_mode="svg",
    )
    chart(
        activity,
        alt=(
            "Line chart of daily entries, exits and Top 10 chart slots across the selected "
            "range; missing and excluded dates are not bridged."
        ),
        key="chart_timeline_activity",
        hovermode="x unified",
        line_chart=True,
    )
    st.caption("Exit counts are shown on the last observed chart date before an eligible exit.")
    st.subheader("Daily rank distribution")
    heatmap_frame = frame.assign(
        rank_band=pd.cut(frame["position"], [0, 10, 20, 50], labels=["1–10", "11–20", "21–50"])
    )
    bands = (
        heatmap_frame.groupby(["date", "rank_band"], observed=True).size().reset_index(name="slots")
    )
    band_figure = px.bar(
        bands,
        x="date",
        y="slots",
        color="rank_band",
        category_orders={"rank_band": RANK_BANDS},
        labels={"date": "Source date", "slots": "Chart slots", "rank_band": "Rank band"},
    )
    chart(
        band_figure,
        alt=(
            f"Stacked bar chart of daily chart slots by rank band (1–10, 11–20, 21–50) "
            f"across {bands['date'].nunique()} observed dates in the selection."
        ),
        key="chart_timeline_bands",
    )

    movers = frame.dropna(subset=["rank_gain"])
    st.subheader("Largest daily moves")
    if movers.empty:
        st.info("No comparable rank movements are available for the selected filters.")
    else:
        best = (
            movers.loc[movers["rank_gain"].gt(0)].nlargest(10, "rank_gain").assign(direction="Rise")
        )
        worst = (
            movers.loc[movers["rank_gain"].lt(0)]
            .nsmallest(10, "rank_gain")
            .assign(direction="Decline")
        )
        moves = pd.concat([best, worst])[
            ["date", "song", "artist", "previous_rank", "position", "rank_gain", "direction"]
        ]
        if moves.empty:
            st.info("No rank rises or declines are available for the selected filters.")
        else:
            table(
                moves,
                alt=(
                    f"Table of up to 20 largest one-day rank rises and declines from "
                    f"{len(movers):,} comparable observations."
                ),
                column_config={
                    "date": st.column_config.DateColumn(
                        "Source date", format="YYYY-MM-DD", pinned=True
                    ),
                    "song": st.column_config.TextColumn("Song", pinned=True),
                    "artist": st.column_config.TextColumn("Artist credit"),
                    "previous_rank": st.column_config.NumberColumn("Previous rank", format="%d"),
                    "position": st.column_config.NumberColumn("Rank", format="%d"),
                    "rank_gain": st.column_config.NumberColumn("Rank gain (places)", format="%d"),
                    "direction": st.column_config.TextColumn("Direction"),
                },
            )
        histogram = px.histogram(
            movers,
            x="rank_gain",
            nbins=99,
            labels={"rank_gain": "Places gained in one day", "count": "Observations"},
        )
        chart(
            histogram,
            alt=(
                f"Histogram of one-day rank changes across {len(movers):,} comparable "
                "observations; positive values are gains and negative values are declines."
            ),
            key="chart_timeline_move_hist",
            show_legend=False,
        )

    st.subheader("Fast risers and slow decliners")
    st.caption(
        "A fast rise gains at least 10 places in one day. A slow decline loses 1–5 "
        "places on each of three consecutive eligible days."
    )
    left, right = st.columns(2)
    fast = movers.loc[movers["rank_gain"].ge(10)].nlargest(10, "rank_gain")[
        ["date", "song", "artist", "rank_gain"]
    ]
    slow = frame.dropna(subset=["slow_decline_loss"]).nlargest(10, "slow_decline_loss")[
        ["date", "song", "artist", "slow_decline_loss"]
    ]
    with left:
        st.subheader("Fast risers (≥10 places)")
        if fast.empty:
            st.info(
                "No fast risers (gain of 10 or more places in one day) match the selected filters."
            )
        else:
            table(
                fast,
                alt="Table of up to 10 fast risers gaining at least 10 places in one day.",
                column_config={
                    "date": st.column_config.DateColumn(
                        "Source date", format="YYYY-MM-DD", pinned=True
                    ),
                    "song": st.column_config.TextColumn("Song", pinned=True),
                    "artist": st.column_config.TextColumn("Artist credit"),
                    "rank_gain": st.column_config.NumberColumn("Places gained", format="%d"),
                },
            )
    with right:
        st.subheader("Slow decliners (1–5 loss × 3 days)")
        if slow.empty:
            st.info(
                "No slow decliners (loss of 1–5 places on each of three consecutive eligible "
                "days) match the selected filters."
            )
        else:
            table(
                slow,
                alt="Table of up to 10 slow decliners losing 1–5 places on each of three consecutive eligible days.",
                column_config={
                    "date": st.column_config.DateColumn(
                        "Source date", format="YYYY-MM-DD", pinned=True
                    ),
                    "song": st.column_config.TextColumn("Song", pinned=True),
                    "artist": st.column_config.TextColumn("Artist credit"),
                    "slow_decline_loss": st.column_config.NumberColumn(
                        "Places lost over 3 days", format="%d"
                    ),
                },
            )


def render_tracks(
    frame: pd.DataFrame,
    summary: pd.DataFrame,
    labels: dict[int, str],
    lo: pd.Timestamp,
    hi: pd.Timestamp,
    low_rank: int,
    high_rank: int,
) -> None:
    ranked = summary.sort_values(["days", "average_rank"], ascending=[False, True])
    available = ranked["track_id"].tolist()
    comparison = st.multiselect(
        "Tracks to plot",
        available,
        default=available[:3],
        max_selections=8,
        format_func=labels.get,
        key="track_comparison",
        placeholder="Select tracks",
        help="Compare up to eight tracks in the rank and rolling popularity charts.",
    )
    if comparison:
        plot_rows = []
        for track in comparison:
            history = frame.loc[frame["track_id"].eq(track)].set_index("date")
            history = history[["position", "score"]].reindex(pd.date_range(lo, hi))
            history["rolling_score"] = (
                history["score"].rolling("7D", min_periods=1).mean().where(history["score"].notna())
            )
            history["track"] = labels[track]
            plot_rows.append(history.rename_axis("date").reset_index())
        plot_frame = pd.concat(plot_rows, ignore_index=True)
        track_order = [labels[track] for track in comparison]
        rank_figure = px.line(
            plot_frame,
            x="date",
            y="position",
            color="track",
            category_orders={"track": track_order},
            labels={"date": "Source date", "position": "Rank (1 = best)", "track": "Track"},
            render_mode="svg",
        )
        invert_rank_axis(rank_figure, low_rank, high_rank)
        chart(
            rank_figure,
            alt=(
                f"Line chart of daily chart rank for {len(comparison)} selected tracks "
                f"from {lo:%Y-%m-%d} to {hi:%Y-%m-%d}; rank 1 is at the top and gaps on "
                "missing or excluded dates are not bridged."
            ),
            key="chart_track_rank",
            hovermode="x unified",
            line_chart=True,
        )
        if plot_frame["rolling_score"].notna().any():
            rolling_figure = px.line(
                plot_frame,
                x="date",
                y="rolling_score",
                color="track",
                category_orders={"track": track_order},
                labels={
                    "date": "Source date",
                    "rolling_score": "Seven-day mean popularity score",
                    "track": "Track",
                },
                render_mode="svg",
            )
            chart(
                rolling_figure,
                alt=(
                    f"Line chart of the seven-day rolling mean supplied popularity score for "
                    f"{len(comparison)} selected tracks; gaps on missing or excluded dates are "
                    "not bridged."
                ),
                key="chart_track_rolling",
                hovermode="x unified",
                line_chart=True,
            )
        else:
            st.info(missing_score_message("the rolling trend of the selected tracks"))
    else:
        st.info("Select one or more tracks above to plot trends.")

    sort_labels = {
        "days": "Observed days",
        "average_popularity": "Mean popularity score",
        "best_rank": "Best rank",
        "rank_volatility": "Rank SD (sample)",
    }
    sort = st.selectbox(
        "Sort tracks",
        ["days", "average_popularity", "best_rank", "rank_volatility"],
        format_func=sort_labels.get,
        key="track_sort",
        help="Sort the track summary table by the chosen measure.",
    )
    track_table = summary.sort_values(sort, ascending=sort == "best_rank").drop(columns="track_id")
    table(
        track_table,
        alt=(
            f"Table of {len(track_table):,} tracks with observed days, average rank, best "
            "rank, sample rank SD, mean popularity score and sample popularity SD."
        ),
        column_config={
            "song": st.column_config.TextColumn("Song", pinned=True),
            "artist": st.column_config.TextColumn("Artist credit"),
            "days": st.column_config.NumberColumn(
                "Observed days",
                format="%d",
                help="Eligible dates on which the track appears in the selection.",
            ),
            "average_rank": st.column_config.NumberColumn(
                "Average rank",
                format="%.1f",
                help="Mean ordinal rank across selected observations (1 = best).",
            ),
            "best_rank": st.column_config.NumberColumn(
                "Best rank",
                format="%d",
                help="Lowest ordinal rank reached in the selection (1 = best).",
            ),
            "rank_volatility": st.column_config.NumberColumn(
                "Rank SD (sample)",
                format="%.2f",
                help="Sample standard deviation of rank across selected observations.",
            ),
            "average_popularity": st.column_config.NumberColumn(
                "Mean popularity score",
                format="%.2f",
                help="Mean supplied 0–100 popularity score across observed days with a score.",
            ),
            "popularity_volatility": st.column_config.NumberColumn(
                "Popularity SD (sample)",
                format="%.2f",
                help="Sample standard deviation of supplied popularity scores.",
            ),
        },
    )
    reach_points = sample_rows(summary)
    reach = px.scatter(
        reach_points,
        x="best_rank",
        y="days",
        hover_name="song",
        hover_data=["artist"],
        render_mode="svg",
        labels={"best_rank": "Best rank (1 = best)", "days": "Observed days on chart"},
    )
    chart(
        reach,
        alt=(
            f"Scatter plot of best rank (1 is best) against observed days on chart for "
            f"{len(reach_points):,} of {len(summary):,} tracks in the selection (deterministic "
            "sample of at most 2,000 tracks); summaries use all matching tracks."
        ),
        key="chart_track_reach",
        show_legend=False,
    )
    st.caption(
        f"Scatter shows {len(reach_points):,} of {len(summary):,} tracks in the selection "
        "(sampled at most 2,000 tracks); the track table uses all matching tracks."
    )


def render_artists(frame: pd.DataFrame, artist_names: dict[str, str]) -> None:
    leaderboard = artists(frame)
    table(
        leaderboard,
        alt=(
            f"Table of {len(leaderboard):,} artist credits ranked by matching chart slots, "
            "showing songs, active days, slots, mean rank and slot share percentage."
        ),
        column_config={
            "artist": st.column_config.TextColumn("Artist credit", pinned=True),
            "songs": st.column_config.NumberColumn("Songs", format="%d"),
            "active_days": st.column_config.NumberColumn("Active days", format="%d"),
            "slots": st.column_config.NumberColumn("Chart slots", format="%d"),
            "mean_rank": st.column_config.NumberColumn("Mean rank", format="%.1f"),
            "slot_share_pct": st.column_config.NumberColumn(
                "Slot share (%)",
                format="%.1f%%",
                help="Percentage of matching chart slots; denominator is all matching slots.",
            ),
        },
    )
    st.caption(
        "Slot share is the percentage of all matching chart slots under the current filters; "
        "whole artist credits are never split."
    )
    by_artist, months, top_keys = monthly_artist_share(frame, artist_names)
    share_figure = px.line(
        by_artist,
        x="month",
        y="share",
        color="artist",
        category_orders={"artist": [artist_names[key] for key in top_keys]},
        labels={
            "month": "Month",
            "share": "Monthly share of matching slots (%)",
            "artist": "Artist credit",
        },
        render_mode="svg",
    )
    chart(
        share_figure,
        alt=(
            f"Line chart of monthly slot share for up to five leading artist credits across "
            f"{len(months)} calendar months; share is the percentage of matching chart slots "
            "in each month and months without matching slots are not bridged."
        ),
        key="chart_artist_share",
        hovermode="x unified",
        line_chart=True,
    )
    st.caption(
        "Monthly share denominator: matching chart slots in each calendar month. A leading "
        "credit absent from a month with matching slots has a 0% share; months with no matching "
        "chart slots are shown as gaps. Boundary months include only selected dates."
    )


def render_popularity(
    frame: pd.DataFrame,
    scored: pd.DataFrame,
    summary: pd.DataFrame,
    include_zero: bool,
) -> None:
    excluded_zero = int(frame["zero_score"].sum())
    if not include_zero and excluded_zero:
        st.caption(
            f"{excluded_zero:,} zero-score rows are excluded from popularity summaries "
            "under the current sensitivity setting."
        )
    if scored.empty:
        st.info("No popularity scores are available under the selected filters.")
    else:
        correlation = scored["position"].corr(scored["score"], method="pearson")
        if pd.notna(correlation):
            st.metric(
                "Rank–popularity correlation",
                f"{correlation:.2f}",
                help=(
                    "Pearson correlation between rank and the supplied 0–100 popularity "
                    "score across matching scored rows (descriptive, not causal)."
                ),
            )
        else:
            st.caption("Correlation requires variation in rank and popularity.")
        points = sample_rows(scored)
        scatter = px.scatter(
            points,
            x="position",
            y="score",
            hover_name="song",
            hover_data=["artist", "date", "album_type", "is_explicit"],
            opacity=0.35,
            render_mode="svg",
            labels={
                "position": "Rank (1 = best)",
                "score": "Supplied popularity score (0–100)",
                "artist": "Artist credit",
                "date": "Source date",
                "album_type": "Album type",
                "is_explicit": "Explicit",
            },
        )
        chart(
            scatter,
            alt=(
                f"Scatter plot of supplied popularity score (0–100) against rank (1 is best) "
                f"for {len(points):,} sampled observations from {len(scored):,} scored rows "
                "(deterministic sample of at most 2,000 points); summary statistics use all "
                "matching rows."
            ),
            key="chart_popularity_scatter",
            height=380,
            show_legend=False,
        )
        st.caption(
            f"Scatter shows {len(points):,} of {len(scored):,} scored rows (sampled at most "
            "2,000 points); summary statistics use all matching rows."
        )
        tiers = [
            scored.loc[scored["position"].le(limit)].assign(cutoff=f"Top {limit}")
            for limit in (10, 20, 50)
        ]
        cutoff_figure = px.box(
            pd.concat(tiers),
            x="cutoff",
            y="score",
            category_orders={"cutoff": CUTOFFS},
            labels={
                "cutoff": "Cumulative rank cutoff",
                "score": "Supplied popularity score (0–100)",
            },
        )
        chart(
            cutoff_figure,
            alt=(
                f"Box plot of supplied popularity scores for cumulative Top 10, Top 20 and "
                f"Top 50 rank cutoffs across {len(scored):,} scored rows."
            ),
            key="chart_popularity_cutoffs",
            height=380,
            show_legend=False,
        )
        st.caption(
            "The Top 10, Top 20 and Top 50 cutoffs are cumulative: each includes every "
            "scored row ranked at or above that cutoff."
        )
        stable = summary.dropna(subset=["rank_volatility", "popularity_volatility"])
        if stable.empty:
            st.info(
                "No tracks have both rank and popularity volatility under the selected filters."
            )
        else:
            stability_points = sample_rows(stable)
            stability = px.scatter(
                stability_points,
                x="rank_volatility",
                y="popularity_volatility",
                hover_name="song",
                hover_data=["artist"],
                render_mode="svg",
                labels={
                    "rank_volatility": "Rank SD (sample, rank places)",
                    "popularity_volatility": "Popularity SD (sample, score points)",
                    "artist": "Artist credit",
                },
            )
            chart(
                stability,
                alt=(
                    f"Scatter plot of sample popularity SD against sample rank SD for "
                    f"{len(stability_points):,} of {len(stable):,} tracks with at least two "
                    "scored observations (deterministic sample of at most 2,000 tracks); "
                    "volatility summaries use all matching tracks."
                ),
                key="chart_popularity_stability",
                show_legend=False,
            )
            st.caption(
                f"Scatter shows {len(stability_points):,} of {len(stable):,} tracks "
                "(sampled at most 2,000 tracks); volatility summaries use all matching tracks."
            )


def render_attributes(
    frame: pd.DataFrame,
    scored: pd.DataFrame,
    low_rank: int,
    high_rank: int,
    include_zero: bool,
) -> None:
    st.subheader("Explicit and non-explicit tracks")
    explicit = content(frame, "is_explicit").copy()
    explicit["slot_share_pct"] = 100 * explicit["slots"] / len(frame)
    explicit["is_explicit"] = explicit["is_explicit"].map({False: "Non-explicit", True: "Explicit"})
    explicit = explicit[
        ["is_explicit", "slots", "slot_share_pct", "tracks", "mean_rank", "mean_score"]
    ]
    table(
        explicit,
        alt=(
            f"Table comparing non-explicit and explicit chart slots: slots, slot share "
            f"percentage, tracks, mean rank and mean popularity score; slot share "
            f"denominator is all {len(frame):,} matching chart slots."
        ),
        column_config={
            "is_explicit": st.column_config.TextColumn("Explicit flag", pinned=True),
            "slots": st.column_config.NumberColumn("Chart slots", format="%d"),
            "slot_share_pct": st.column_config.NumberColumn(
                "Slot share (%)",
                format="%.1f%%",
                help="Percentage of matching chart slots flagged explicit.",
            ),
            "tracks": st.column_config.NumberColumn("Tracks", format="%d"),
            "mean_rank": st.column_config.NumberColumn("Mean rank", format="%.1f"),
            "mean_score": st.column_config.NumberColumn("Mean popularity score", format="%.2f"),
        },
    )
    st.caption(
        "Explicit share uses all matching chart slots as its denominator. These comparisons "
        "are descriptive."
    )
    explicit_figure = px.box(
        frame.assign(explicit=frame["is_explicit"].map({False: "Non-explicit", True: "Explicit"})),
        x="explicit",
        y="position",
        category_orders={"explicit": EXPLICIT_ORDER},
        labels={"explicit": "Explicit flag", "position": "Rank (1 = best)"},
    )
    invert_rank_axis(explicit_figure, low_rank, high_rank)
    chart(
        explicit_figure,
        alt=(
            f"Box plot of chart rank by explicit flag (non-explicit versus explicit) across "
            f"{len(frame):,} matching chart slots; rank 1 is at the top of the axis."
        ),
        key="chart_explicit_rank",
        show_legend=False,
    )
    st.subheader("Album type and track attributes")
    album = content(frame, "album_type")
    table(
        album,
        alt=(
            f"Table comparing {len(album):,} album types on chart slots, tracks, mean rank "
            "and mean popularity score; comparisons are descriptive."
        ),
        column_config={
            "album_type": st.column_config.TextColumn("Album type", pinned=True),
            "slots": st.column_config.NumberColumn("Chart slots", format="%d"),
            "tracks": st.column_config.NumberColumn("Tracks", format="%d"),
            "mean_rank": st.column_config.NumberColumn("Mean rank", format="%.1f"),
            "mean_score": st.column_config.NumberColumn("Mean popularity score", format="%.2f"),
        },
    )
    st.caption(
        "Album type, duration and album-size comparisons are descriptive and not causal. "
        "Album size uses a linear track-count scale and spans a wide range."
    )
    excluded_zero = int(frame["zero_score"].sum())
    if not include_zero and excluded_zero:
        st.caption(
            f"{excluded_zero:,} zero-score rows have no plotted score under the current "
            "sensitivity setting."
        )
    album_order = sorted(frame["album_type"].unique())
    album_points = sample_rows(frame)
    duration_points = sample_rows(scored)
    album_figure = px.scatter(
        album_points,
        x="total_tracks",
        y="position",
        color="album_type",
        hover_name="song",
        hover_data=["artist", "date"],
        render_mode="svg",
        category_orders={"album_type": album_order},
        labels={
            "total_tracks": "Album size (tracks)",
            "position": "Rank (1 = best)",
            "album_type": "Album type",
            "artist": "Artist credit",
            "date": "Source date",
        },
    )
    invert_rank_axis(album_figure, low_rank, high_rank)
    left, right = st.columns(2)
    with left:
        if duration_points.empty:
            st.info(missing_score_message("the duration-versus-score chart"))
        else:
            duration_figure = px.scatter(
                duration_points,
                x="duration_min",
                y="score",
                color="album_type",
                hover_name="song",
                hover_data=["artist", "date"],
                render_mode="svg",
                category_orders={"album_type": album_order},
                labels={
                    "duration_min": "Track duration (minutes)",
                    "score": "Supplied popularity score (0–100)",
                    "album_type": "Album type",
                    "artist": "Artist credit",
                    "date": "Source date",
                },
            )
            chart(
                duration_figure,
                alt=(
                    "Scatter plot of supplied popularity score against track duration in "
                    "minutes, colored by album type, for "
                    f"{len(duration_points):,} of {len(scored):,} scored chart slots "
                    "(deterministic sample of at most 2,000 points); summary statistics use "
                    "all matching rows."
                ),
                key="chart_duration_score",
                height=360,
            )
            st.caption(
                f"Duration–score scatter shows {len(duration_points):,} of {len(scored):,} "
                "scored chart slots (sampled at most 2,000 points); summary statistics use all "
                "matching rows."
            )
    with right:
        chart(
            album_figure,
            alt=(
                "Scatter plot of chart rank (1 at the top) against album size in tracks, "
                "colored by album type, for "
                f"{len(album_points):,} of {len(frame):,} matching chart slots (deterministic "
                "sample of at most 2,000 points); album size spans a wide linear range."
            ),
            key="chart_album_size_rank",
            height=360,
        )
        st.caption(
            f"Album-size scatter shows {len(album_points):,} of {len(frame):,} matching chart "
            "slots (sampled at most 2,000 points); summaries use all matching rows."
        )


def show_dashboard() -> None:
    st.title("U.S. Top 50 Playlist")
    path = Path(os.environ.get("PLAYLIST_DATA_PATH", str(DEFAULT_CSV)))
    try:
        stat = path.stat()
        data = cached_playlist(str(path), stat.st_mtime_ns, stat.st_size)
    except DatasetError as exc:
        st.error(str(exc))
        st.info(
            "Expected CSV format: 10 portal columns, dates as DD-MM-YYYY, and complete ranks 1–50."
        )
        return
    except OSError:
        st.error("The playlist CSV is unavailable.")
        st.info("Set PLAYLIST_DATA_PATH to the authorized CSV or place it in data/raw.")
        return

    st.caption(provenance_caption(data))
    if data.daily.empty:
        st.warning("All available dates have conflicting snapshots.")
        coverage_panel(data)
        return

    coverage_panel(data)

    raw_start = data.raw["date"].min().date()
    raw_end = data.raw["date"].max().date()
    eligible_dates = [
        day.date() for day in pd.DatetimeIndex(data.daily["date"].unique()).sort_values()
    ]
    default_dates = (eligible_dates[0], eligible_dates[-1])
    presets = date_presets(eligible_dates)
    repeated_dates = int(data.daily.loc[data.daily["unchanged"], "date"].nunique())
    zero_rows = int(data.daily["zero_score"].sum())
    repeated_noun = "date" if repeated_dates == 1 else "dates"
    zero_noun = "row" if zero_rows == 1 else "rows"
    artist_names = data.daily.groupby("artist_key")["artist"].first().to_dict()
    track_labels = data.daily.drop_duplicates("track_id").set_index("track_id")[["song", "artist"]]
    labels = (track_labels["song"] + " · " + track_labels["artist"]).to_dict()
    album_options = sorted(data.daily["album_type"].unique())

    with st.sidebar:
        st.header("Filters")
        interval = st.date_input(
            "Date range",
            value=default_dates,
            min_value=raw_start,
            max_value=raw_end,
            format="YYYY-MM-DD",
            enabled_dates=eligible_dates,
            quick_select_options=presets,
            key="dates",
            help=(
                "Source date labels as exported. Only eligible dates are selectable; "
                "colliding and missing dates are excluded and listed in the coverage panel."
            ),
            on_change=clear_track_plots,
        )
        artist_keys = st.multiselect(
            "Artist credits",
            sorted(artist_names, key=lambda key: artist_names[key].casefold()),
            format_func=artist_names.get,
            key="artist_filter",
            placeholder="All artist credits",
            help="Filter to whole artist credits; collaborations are kept intact.",
            on_change=clear_track_plots,
        )
        tracks = st.multiselect(
            "Songs",
            sorted(labels, key=lambda key: labels[key].casefold()),
            format_func=labels.get,
            key="song_filter",
            placeholder="All songs",
            help="Filter to normalized song titles paired with the full artist credit.",
            on_change=clear_track_plots,
        )
        low_rank, high_rank = st.slider(
            "Rank range",
            1,
            50,
            (1, 50),
            key="rank_filter",
            help="Filter matching chart slots to ranks between 1 (top) and 50 (lowest).",
            on_change=clear_track_plots,
        )
        album_types = st.segmented_control(
            "Album types",
            album_options,
            selection_mode="multi",
            format_func=str.title,
            key="album_filter",
            help="Filter matching chart slots by album type. Leave unselected to include all.",
            on_change=clear_track_plots,
        )
        skip_unchanged = st.checkbox(
            "Exclude repeated rankings",
            key="skip_unchanged",
            help=(
                "Exclude rows on dates whose chart order repeats the previous eligible date "
                f"({repeated_dates:,} repeated-ranking {repeated_noun} in the loaded eligible data)."
            ),
            on_change=clear_track_plots,
        )
        include_zero = st.checkbox(
            "Include zero popularity scores",
            value=True,
            key="include_zero",
            help=(
                "Include supplied zero popularity scores in averages and charts "
                f"({zero_rows:,} zero-score {zero_noun} in the loaded eligible data). "
                "Uncheck for sensitivity checks."
            ),
            on_change=clear_track_plots,
        )
        st.button("Reset filters", key="reset_filters", on_click=reset_filters)

    st.caption(
        filter_summary(
            interval,
            low_rank,
            high_rank,
            artist_keys,
            tracks,
            album_types,
            skip_unchanged,
            include_zero,
        )
    )
    if len(interval) != 2:
        st.info("Select both a start date and an end date to apply filters.")
        return

    lo, hi = map(pd.Timestamp, interval)
    frame = data.daily
    selected = frame["date"].between(lo, hi) & frame["position"].between(low_rank, high_rank)
    if artist_keys:
        selected &= frame["artist_key"].isin(artist_keys)
    if tracks:
        selected &= frame["track_id"].isin(tracks)
    if album_types:
        selected &= frame["album_type"].isin(album_types)
    if skip_unchanged:
        selected &= ~frame["unchanged"]
    frame = with_scores(frame.loc[selected].copy(), include_zero)

    if frame.empty:
        st.warning("No chart observations match the selected filters.")
        st.button("Reset filters", key="reset_filters_main", on_click=reset_filters)
        return

    summary = songs(frame)
    scored = frame.dropna(subset=["score"])
    mean_popularity = f"{scored['score'].mean():.1f}" if not scored.empty else "N/A"

    with st.container(horizontal=True, wrap=True, gap="small"):
        st.metric(
            "Chart slots",
            f"{len(frame):,}",
            border=True,
            help="Total matching rank-day chart observations in the current selection (at most 50 per eligible date).",
        )
        st.metric(
            "Unique tracks",
            f"{frame['track_id'].nunique():,}",
            border=True,
            help="Distinct normalized (song title, full artist credit) track proxies in the current selection.",
        )
        st.metric(
            "Artist credits",
            f"{frame['artist_key'].nunique():,}",
            border=True,
            help="Distinct whole artist credits in the current selection; collaborations remain intact.",
        )
        st.metric(
            "Average rank",
            f"{frame['position'].mean():.1f}",
            border=True,
            help="Arithmetic mean of ordinal chart positions in the current selection (1 = top, 50 = bottom).",
        )
        st.metric(
            "Mean popularity",
            mean_popularity,
            border=True,
            help="Arithmetic mean of supplied 0–100 popularity scores over scored rows in the selection; zero scores can be excluded with the sensitivity toggle.",
        )
        st.metric(
            "Explicit share",
            f"{100 * frame['is_explicit'].mean():.1f}%",
            border=True,
            help="Percentage of matching chart slots flagged explicit; the denominator is all matching slots.",
        )

    timeline, track_tab, artist_tab, popularity, attributes = st.tabs(
        [
            "Playlist timeline",
            "Song rankings",
            "Artist leaderboard",
            "Popularity",
            "Explicit & format",
        ]
    )
    with timeline:
        render_timeline(frame, lo, hi)
    with track_tab:
        render_tracks(frame, summary, labels, lo, hi, low_rank, high_rank)
    with artist_tab:
        render_artists(frame, artist_names)
    with popularity:
        render_popularity(frame, scored, summary, include_zero)
    with attributes:
        render_attributes(frame, scored, low_rank, high_rank, include_zero)


show_dashboard()
