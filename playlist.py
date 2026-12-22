"""Validation and shared descriptive metrics for Project 31472."""

import csv
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DEFAULT_CSV = Path(__file__).resolve().parent / "data" / "raw" / "Atlantic_United_States.csv"
COLUMNS = [
    "date",
    "position",
    "song",
    "artist",
    "popularity",
    "duration_ms",
    "album_type",
    "total_tracks",
    "is_explicit",
    "album_cover_url",
]
RANKS = set(range(1, 51))
ALBUM_TYPES = {"album", "single", "compilation"}

# csv.reader accepts bare quotes in unquoted fields even in strict mode.
_CSV_FIELD = r'(?:"(?:[^"]|"{2})*+"|[^",\r\n]*+)'
_CSV_RECORD = re.compile(rf"{_CSV_FIELD}(?:,{_CSV_FIELD})*+(?:\r\n|[\r\n])?")


class DatasetError(ValueError):
    """A source file cannot support the snapshot contract."""


@dataclass(frozen=True)
class Playlist:
    raw: pd.DataFrame
    daily: pd.DataFrame
    missing_dates: pd.DatetimeIndex
    conflicting_dates: tuple[pd.Timestamp, ...]


def normalized(value: str) -> str:
    text = unicodedata.normalize("NFKC", value)
    text = text.translate(str.maketrans("’‘“”–—", "''\"\"--"))
    return " ".join(text.casefold().split())


def _read_records(path: Path) -> tuple[list[list[str]], list[int]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            lines: list[str] = []

            def capture_lines():
                for line in handle:
                    lines.append(line)
                    yield line

            reader = csv.reader(capture_lines(), strict=True)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise DatasetError("Supply a readable UTF-8 playlist CSV.") from exc
            except csv.Error as exc:
                raise DatasetError(f"Malformed CSV quoting near line 1: {exc}.") from exc
            if not _CSV_RECORD.fullmatch("".join(lines)):
                raise DatasetError("Malformed CSV quoting starting at line 1.")
            if header != COLUMNS:
                raise DatasetError(
                    "The CSV needs the ten portal columns and at least one snapshot."
                )
            records: list[list[str]] = []
            source_rows: list[int] = []
            while True:
                record_start = reader.line_num + 1
                lines.clear()
                try:
                    record = next(reader)
                except StopIteration:
                    break
                except csv.Error as exc:
                    raise DatasetError(
                        f"Malformed CSV quoting starting at line {record_start}: {exc}."
                    ) from exc
                if not _CSV_RECORD.fullmatch("".join(lines)):
                    raise DatasetError(f"Malformed CSV quoting starting at line {record_start}.")
                if len(record) != len(COLUMNS):
                    raise DatasetError(
                        f"CSV record starting at line {record_start} has {len(record)} fields; "
                        f"expected {len(COLUMNS)}."
                    )
                records.append(record)
                source_rows.append(record_start)
    except (OSError, UnicodeError) as exc:
        raise DatasetError("Supply a readable UTF-8 playlist CSV.") from exc
    return records, source_rows


def load_playlist(path: Path) -> Playlist:
    records, source_rows = _read_records(path)
    if not records:
        raise DatasetError("The CSV needs the ten portal columns and at least one snapshot.")
    source = pd.DataFrame(records, columns=COLUMNS, dtype=str)
    if source.apply(lambda column: column.str.strip().eq("")).any().any():
        raise DatasetError("The CSV contains blank required values.")

    source["source_row"] = source_rows
    source["labeled_date"] = source["date"]
    source["date"] = pd.to_datetime(source["date"], format="%d-%m-%Y", errors="coerce")
    if (
        source["date"].isna().any()
        or not source["labeled_date"].str.fullmatch(r"\d{2}-\d{2}-\d{4}").all()
    ):
        raise DatasetError("Snapshot dates must use DD-MM-YYYY.")
    for name, minimum, maximum in [
        ("position", 1, 50),
        ("popularity", 0, 100),
        ("duration_ms", 1, None),
        ("total_tracks", 1, None),
    ]:
        raw = source[name]
        if not raw.str.fullmatch(r"\d{1,10}").all():
            raise DatasetError(f"{name} must contain whole numbers.")
        values = raw.astype("int64")
        if values.lt(minimum).any() or (maximum is not None and values.gt(maximum).any()):
            raise DatasetError(f"{name} is outside the supported range.")
        source[name] = values

    if not source["is_explicit"].isin(["TRUE", "FALSE"]).all():
        raise DatasetError("Explicit flags must be TRUE or FALSE.")
    source["is_explicit"] = source["is_explicit"].eq("TRUE")
    source["album_type"] = source["album_type"].str.strip().str.lower()
    if not source["album_type"].isin(ALBUM_TYPES).all():
        raise DatasetError("album_type must be album, single or compilation.")
    source["duration_min"] = source["duration_ms"] / 60_000
    source["song_key"] = source["song"].map(normalized)
    source["artist_key"] = source["artist"].map(normalized)
    track_keys = pd.MultiIndex.from_frame(source[["song_key", "artist_key"]])
    source["track_id"], _ = pd.factorize(track_keys)
    source["snapshot_seq"] = 0
    conflicts = []

    for day, rows in source.groupby("date", sort=True):
        if len(rows) % 50 or any(
            set(rows["position"].iloc[start : start + 50]) != RANKS
            or rows["track_id"].iloc[start : start + 50].duplicated().any()
            for start in range(0, len(rows), 50)
        ):
            raise DatasetError(f"{day.date()} has an incomplete or invalid Top 50 snapshot.")
        source.loc[rows.index, "snapshot_seq"] = [index // 50 + 1 for index in range(len(rows))]
        if len(rows) > 50:
            conflicts.append(day)

    source["conflict"] = source["date"].isin(conflicts)
    valid = source.loc[~source["conflict"]].sort_values(["date", "position"]).copy()
    dates = pd.DatetimeIndex(source["date"].unique()).sort_values()
    gaps = pd.date_range(dates.min(), dates.max()).difference(dates)
    source["zero_score"] = source["popularity"].eq(0)
    valid["zero_score"] = valid["popularity"].eq(0)
    if valid.empty:
        valid["unchanged"] = False
        valid["rank_gain"] = float("nan")
        valid["entered"] = False
        valid["slow_decline_loss"] = float("nan")
        valid["prior_day_valid"] = False
        valid["next_day_valid"] = False
        valid["exits_next_day"] = False
        return Playlist(source, valid, gaps, tuple(conflicts))

    one_day = pd.Timedelta(days=1)
    signatures = valid.groupby("date")["track_id"].agg(tuple)
    unchanged = [
        day for day, signature in signatures.items() if signatures.get(day - one_day) == signature
    ]
    valid["unchanged"] = valid["date"].isin(unchanged)
    reference = valid[["date", "track_id", "position"]]
    previous = reference.assign(date=reference["date"] + one_day).rename(
        columns={"position": "previous_rank"}
    )
    following = reference.assign(date=reference["date"] - one_day).rename(
        columns={"position": "next_rank"}
    )
    valid = valid.merge(previous, on=["date", "track_id"], how="left", validate="one_to_one")
    valid = valid.merge(following, on=["date", "track_id"], how="left", validate="one_to_one")
    valid["rank_gain"] = valid["previous_rank"] - valid["position"]
    valid["prior_day_valid"] = (valid["date"] - one_day).isin(signatures.index)
    valid["next_day_valid"] = (valid["date"] + one_day).isin(signatures.index)
    valid["entered"] = valid["prior_day_valid"] & valid["previous_rank"].isna()
    valid["exits_next_day"] = valid["next_day_valid"] & valid["next_rank"].isna()
    loss = -valid["rank_gain"]
    valid["slow_decline_loss"] = (
        loss.where(loss.between(1, 5))
        .groupby(valid["track_id"], sort=False)
        .transform(lambda deltas: deltas.rolling(3, min_periods=3).sum())
    )
    return Playlist(source, valid, gaps, tuple(conflicts))


def songs(frame: pd.DataFrame) -> pd.DataFrame:
    tracks = frame.groupby("track_id", sort=False)
    return tracks.agg(
        song=("song", "first"),
        artist=("artist", "first"),
        days=("date", "nunique"),
        average_rank=("position", "mean"),
        best_rank=("position", "min"),
        rank_volatility=("position", "std"),
        average_popularity=("score", "mean"),
        popularity_volatility=("score", "std"),
    ).reset_index()


def artists(frame: pd.DataFrame) -> pd.DataFrame:
    table = frame.groupby("artist_key", sort=False).agg(
        artist=("artist", "first"),
        songs=("track_id", "nunique"),
        active_days=("date", "nunique"),
        slots=("track_id", "size"),
        mean_rank=("position", "mean"),
    )
    table["slot_share_pct"] = 100 * table["slots"] / len(frame)
    return table.sort_values("slots", ascending=False).reset_index(drop=True)


def content(frame: pd.DataFrame, attribute: str) -> pd.DataFrame:
    return (
        frame.groupby(attribute, observed=True)
        .agg(
            slots=("track_id", "size"),
            tracks=("track_id", "nunique"),
            mean_rank=("position", "mean"),
            mean_score=("score", "mean"),
        )
        .reset_index()
    )


def with_scores(frame: pd.DataFrame, include_zero: bool = True) -> pd.DataFrame:
    score = frame["popularity"]
    return frame.assign(score=score if include_zero else score.mask(frame["zero_score"]))
