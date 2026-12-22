"""Deterministic JSON reporting for Project 31472."""

import argparse
import json
import math
import numbers
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from playlist import DatasetError, Playlist, artists, content, load_playlist, songs, with_scores


def _iso_dates(dates: Sequence[pd.Timestamp]) -> list[str]:
    return [pd.Timestamp(day).strftime("%Y-%m-%d") for day in dates]


def coverage(data: Playlist) -> dict[str, Any]:
    return {
        "raw_rows": len(data.raw),
        "eligible_rows": len(data.daily),
        "labeled_dates": int(data.raw["date"].nunique()),
        "eligible_dates": int(data.daily["date"].nunique()),
        "date_start": data.raw["date"].min().strftime("%Y-%m-%d"),
        "date_end": data.raw["date"].max().strftime("%Y-%m-%d"),
        "conflicting_dates": _iso_dates(data.conflicting_dates),
        "missing_dates": _iso_dates(data.missing_dates),
        "normalized_tracks": int(data.daily["track_id"].nunique()),
        "normalized_artist_credits": int(data.daily["artist_key"].nunique()),
    }


def _comparable_transitions(frame: pd.DataFrame) -> int:
    dates = set(frame["date"].unique())
    one_day = pd.Timedelta(days=1)
    return sum((day - one_day) in dates for day in dates)


def _move_examples(frame: pd.DataFrame, limit: int = 5) -> list[dict[str, Any]]:
    moves = frame.loc[frame["rank_gain"].notna()].copy()
    moves["abs_gain"] = moves["rank_gain"].abs()
    moves = moves.sort_values(
        ["abs_gain", "date", "position", "song", "artist"],
        ascending=[False, True, True, True, True],
        kind="mergesort",
    ).head(limit)
    return [
        {
            "date": row.date.strftime("%Y-%m-%d"),
            "song": row.song,
            "artist": row.artist,
            "previous_rank": int(row.previous_rank),
            "position": int(row.position),
            "rank_gain": int(row.rank_gain),
        }
        for row in moves.itertuples(index=False)
    ]


def movement(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "comparable_transitions": _comparable_transitions(frame),
        "comparable_rows": int(frame["rank_gain"].notna().sum()),
        "entries": int(frame["entered"].sum()),
        "exits": int(frame["exits_next_day"].sum()),
        "fast_rises": int(frame["rank_gain"].ge(10).sum()),
        "slow_decline_windows": int(frame["slow_decline_loss"].notna().sum()),
        "largest_moves": _move_examples(frame),
    }


def pearson(x: pd.Series, y: pd.Series) -> float | None:
    pairs = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(pairs) < 2:
        return None
    value = pairs["x"].corr(pairs["y"], method="pearson")
    if pd.isna(value) or not math.isfinite(float(value)):
        return None
    return float(value)


def songs_report(frame: pd.DataFrame) -> dict[str, Any]:
    table = songs(frame)
    eligible_dates = int(frame["date"].nunique())
    if table.empty:
        return {
            "eligible_tracks": 0,
            "eligible_dates": eligible_dates,
            "longest": [],
            "highest_average_score": [],
            "best_rank_days_pearson": None,
        }
    longest = table.sort_values(
        ["days", "average_rank", "song", "artist"],
        ascending=[False, True, True, True],
        kind="mergesort",
    ).head(5)
    highest = table.sort_values(
        ["average_popularity", "days", "song", "artist"],
        ascending=[False, False, True, True],
        kind="mergesort",
    ).head(5)
    return {
        "eligible_tracks": len(table),
        "eligible_dates": eligible_dates,
        "longest": [
            {
                "song": row.song,
                "artist": row.artist,
                "days": int(row.days),
                "average_rank": float(row.average_rank),
                "best_rank": int(row.best_rank),
                "denominator": eligible_dates,
            }
            for row in longest.itertuples(index=False)
        ],
        "highest_average_score": [
            {
                "song": row.song,
                "artist": row.artist,
                "average_score": float(row.average_popularity),
                "days": int(row.days),
                "denominator": int(row.days),
            }
            for row in highest.itertuples(index=False)
        ],
        "best_rank_days_pearson": pearson(table["best_rank"], table["days"]),
    }


def artists_report(frame: pd.DataFrame) -> dict[str, Any]:
    total_slots = len(frame)
    if frame.empty:
        return {"total_slots": 0, "top": [], "monthly_top": []}
    table = artists(frame)
    top = table.sort_values(
        ["slots", "songs", "active_days", "artist"],
        ascending=[False, False, False, True],
        kind="mergesort",
    ).head(5)
    artist_names = frame.groupby("artist_key", sort=False)["artist"].first()
    monthly = frame.assign(month=frame["date"].dt.strftime("%Y-%m"))
    totals = monthly.groupby("month", sort=True).size()
    leaders = (
        monthly.groupby(["month", "artist_key"], sort=True)
        .size()
        .reset_index(name="slots")
        .assign(artist=lambda table: table["artist_key"].map(artist_names))
        .sort_values(
            ["month", "slots", "artist_key"],
            ascending=[True, False, True],
            kind="mergesort",
        )
        .drop_duplicates("month", keep="first")
    )
    return {
        "total_slots": total_slots,
        "top": [
            {
                "artist": row.artist,
                "songs": int(row.songs),
                "active_days": int(row.active_days),
                "slots": int(row.slots),
                "share_pct": float(row.slot_share_pct),
            }
            for row in top.itertuples(index=False)
        ],
        "monthly_top": [
            {
                "month": row.month,
                "artist": row.artist,
                "slots": int(row.slots),
                "denominator": int(totals[row.month]),
                "share_pct": float(100 * row.slots / totals[row.month]),
            }
            for row in leaders.itertuples(index=False)
        ],
    }


def _cutoff_summary(frame: pd.DataFrame, limit: int) -> dict[str, Any]:
    scores = frame.loc[frame["position"].le(limit), "score"].dropna()
    count = len(scores)
    return {
        "cutoff": limit,
        "count": count,
        "mean": float(scores.mean()) if count else None,
        "median": float(scores.median()) if count else None,
    }


def popularity_report(frame: pd.DataFrame, nonzero: pd.DataFrame) -> dict[str, Any]:
    cutoffs = (
        [_cutoff_summary(frame, limit) for limit in (10, 20, 50)]
        if not frame.empty
        else [{"cutoff": limit, "count": 0, "mean": None, "median": None} for limit in (10, 20, 50)]
    )
    table = songs(frame)
    stable = table.dropna(subset=["rank_volatility", "popularity_volatility"])
    return {
        "pearson_rank_score": {
            "all": pearson(frame["position"], frame["score"]),
            "excluding_zero": pearson(nonzero["position"], nonzero["score"]),
        },
        "cutoffs": cutoffs,
        "volatility_relation": {
            "tracks": len(stable),
            "pearson": pearson(stable["rank_volatility"], stable["popularity_volatility"]),
        },
    }


def _strata(
    frame: pd.DataFrame, attribute: str, labels: dict[Any, str] | None = None
) -> list[dict[str, Any]]:
    table = content(frame, attribute).sort_values(attribute, kind="mergesort")
    total = len(frame)
    entries = []
    for row in table.itertuples(index=False):
        raw_value = getattr(row, attribute)
        value = labels.get(raw_value, raw_value) if labels is not None else raw_value
        entries.append(
            {
                "value": value,
                "slots": int(row.slots),
                "tracks": int(row.tracks),
                "mean_rank": float(row.mean_rank),
                "mean_score": float(row.mean_score),
                "share_pct": float(100 * row.slots / total) if total else None,
            }
        )
    return entries


def attributes_report(frame: pd.DataFrame) -> dict[str, Any]:
    correlations = {
        "duration_rank": pearson(frame["duration_min"], frame["position"]),
        "duration_score": pearson(frame["duration_min"], frame["score"]),
        "album_size_rank": pearson(frame["total_tracks"], frame["position"]),
        "album_size_score": pearson(frame["total_tracks"], frame["score"]),
    }
    if frame.empty:
        return {"explicit": [], "album_type": [], "correlations": correlations}
    return {
        "explicit": _strata(frame, "is_explicit", {False: "No", True: "Yes"}),
        "album_type": _strata(frame, "album_type"),
        "correlations": correlations,
    }


def build_report(data: Playlist) -> dict[str, Any]:
    scored = with_scores(data.daily)
    nonzero = with_scores(data.daily, include_zero=False)
    return {
        "coverage": coverage(data),
        "movement": movement(data.daily),
        "songs": songs_report(scored),
        "artists": artists_report(scored),
        "popularity": popularity_report(scored, nonzero),
        "attributes": attributes_report(scored),
    }


def clean_json(value: Any, digits: int = 6) -> Any:
    if isinstance(value, dict):
        return {str(key): clean_json(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item, digits) for item in value]
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            return None
        rounded = round(number, digits)
        return 0.0 if rounded == 0 else rounded
    if pd.isna(value):
        return None
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def render_report(report: dict[str, Any]) -> str:
    cleaned = clean_json(report)
    return json.dumps(cleaned, ensure_ascii=True, allow_nan=False, indent=2, sort_keys=True) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write deterministic playlist metrics as JSON.")
    parser.add_argument("csv_path", type=Path, help="Path to the source playlist CSV.")
    args = parser.parse_args(argv)
    try:
        data = load_playlist(args.csv_path)
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(render_report(build_report(data)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
