import csv
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

from playlist import COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SPECIAL_SLOTS = {1, 5, 6, 7, 8, 20, 25, 40}
FILLER_RANKS = [rank for rank in range(1, 51) if rank not in SPECIAL_SLOTS]
RANK_TO_FILLER = {rank: f"Filler {index:02d}" for index, rank in enumerate(FILLER_RANKS, start=1)}
VARIED_POPULARITY = {
    "Slider": (68, 70, 72, 74),
    "Anchor": (80, 82, 84, 86),
    "Echo": (72, 75, 78, 81),
}
DAY_SPECIALS = {
    date(2025, 3, 30): {
        "Café Zero": 1,
        "Slider": 5,
        "Ghost": 6,
        "Steady": 7,
        "Anchor": 8,
        "Echo": 20,
        "Spark": 25,
        "Riser": 40,
    },
    date(2025, 3, 31): {
        "Café Zero": 1,
        "Debut": 5,
        "Slider": 6,
        "Steady": 7,
        "Anchor": 8,
        "Echo": 20,
        "Riser": 25,
        "Spark": 40,
    },
    date(2025, 4, 1): {
        "Café Zero": 1,
        "Debut": 5,
        "Steady": 6,
        "Slider": 7,
        "Anchor": 8,
        "Riser": 20,
        "Echo": 25,
        "Spark": 40,
    },
    date(2025, 4, 2): {
        "Café Zero": 1,
        "Debut": 5,
        "Steady": 6,
        "Anchor": 7,
        "Slider": 8,
        "Riser": 20,
        "Echo": 25,
        "Spark": 40,
    },
}
CATALOG = {
    f"Filler {index:02d}": {
        "artist": (
            "Artist Alpha" if index <= 17 else "Artist Beta" if index <= 34 else "Artist Gamma"
        ),
        "popularity": 50 + index,
        "duration_ms": 120_000 + 1_000 * index,
        "album_type": "single" if index % 2 else "album",
        "total_tracks": index % 5 + 1,
        "is_explicit": "TRUE" if index % 3 == 0 else "FALSE",
    }
    for index in range(1, 43)
}
CATALOG.update(
    {
        "Café Zero": {
            "artist": "Artist Alpha",
            "popularity": 0,
            "duration_ms": 180_000,
            "album_type": "single",
            "total_tracks": 1,
            "is_explicit": "FALSE",
        },
        "Slider": {
            "artist": "Artist Alpha",
            "popularity": 70,
            "duration_ms": 200_000,
            "album_type": "album",
            "total_tracks": 8,
            "is_explicit": "FALSE",
        },
        "Riser": {
            "artist": "Artist Beta",
            "popularity": 80,
            "duration_ms": 210_000,
            "album_type": "album",
            "total_tracks": 10,
            "is_explicit": "TRUE",
        },
        "Ghost": {
            "artist": "Artist Beta",
            "popularity": 60,
            "duration_ms": 150_000,
            "album_type": "single",
            "total_tracks": 1,
            "is_explicit": "FALSE",
        },
        "Debut": {
            "artist": "Artist Gamma",
            "popularity": 90,
            "duration_ms": 190_000,
            "album_type": "single",
            "total_tracks": 2,
            "is_explicit": "TRUE",
        },
        "Steady": {
            "artist": "Artist Gamma",
            "popularity": 60,
            "duration_ms": 160_000,
            "album_type": "album",
            "total_tracks": 6,
            "is_explicit": "FALSE",
        },
        "Anchor": {
            "artist": "Artist Alpha",
            "popularity": 85,
            "duration_ms": 170_000,
            "album_type": "album",
            "total_tracks": 7,
            "is_explicit": "TRUE",
        },
        "Echo": {
            "artist": "Artist Beta",
            "popularity": 75,
            "duration_ms": 220_000,
            "album_type": "compilation",
            "total_tracks": 12,
            "is_explicit": "FALSE",
        },
        "Spark": {
            "artist": "Artist Gamma",
            "popularity": 65,
            "duration_ms": 140_000,
            "album_type": "single",
            "total_tracks": 1,
            "is_explicit": "FALSE",
        },
    }
)


def snapshot_rows(day: date, specials: dict[str, int], day_index: int):
    special_ranks = {rank: name for name, rank in specials.items()}
    for rank in range(1, 51):
        name = special_ranks.get(rank, RANK_TO_FILLER.get(rank))
        attributes = CATALOG[name]
        popularity = (
            VARIED_POPULARITY[name][day_index]
            if name in VARIED_POPULARITY
            else attributes["popularity"]
        )
        yield [
            day.strftime("%d-%m-%Y"),
            rank,
            name,
            attributes["artist"],
            popularity,
            attributes["duration_ms"],
            attributes["album_type"],
            attributes["total_tracks"],
            attributes["is_explicit"],
            f"https://example.test/cover/{name.replace(' ', '-')}",
        ]


def conflict_rows(day: date, prefix: str):
    for rank in range(1, 51):
        yield [
            day.strftime("%d-%m-%Y"),
            rank,
            f"{prefix} Song {rank}",
            "Artist Conflict",
            0 if rank == 1 else 80,
            180_000,
            "single",
            1,
            "TRUE" if rank == 1 else "FALSE",
            f"https://example.test/conflict/{prefix}-{rank}",
        ]


def write_csv(path: Path, rows) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    return path


@pytest.fixture
def synthetic_csv(tmp_path):
    rows = []
    for day_index, (day, specials) in enumerate(DAY_SPECIALS.items()):
        rows.extend(snapshot_rows(day, specials, day_index))
    conflict_day = date(2025, 4, 5)
    rows.extend(conflict_rows(conflict_day, "First"))
    rows.extend(conflict_rows(conflict_day, "Second"))
    return write_csv(tmp_path / "playlist.csv", rows)


def run_cli(csv_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "reporting", str(csv_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def load_report(csv_path: Path) -> dict:
    result = run_cli(csv_path)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    return json.loads(result.stdout)


def test_cli_reports_coverage(synthetic_csv):
    result = run_cli(synthetic_csv)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    report = json.loads(result.stdout)
    assert report["coverage"] == {
        "raw_rows": 300,
        "eligible_rows": 200,
        "labeled_dates": 5,
        "eligible_dates": 4,
        "date_start": "2025-03-30",
        "date_end": "2025-04-05",
        "conflicting_dates": ["2025-04-05"],
        "missing_dates": ["2025-04-03", "2025-04-04"],
        "normalized_tracks": 51,
        "normalized_artist_credits": 3,
    }


def test_cli_reports_movement(synthetic_csv):
    report = load_report(synthetic_csv)
    assert report["movement"] == {
        "comparable_transitions": 3,
        "comparable_rows": 149,
        "entries": 1,
        "exits": 1,
        "fast_rises": 1,
        "slow_decline_windows": 1,
        "largest_moves": [
            {
                "date": "2025-03-31",
                "song": "Riser",
                "artist": "Artist Beta",
                "previous_rank": 40,
                "position": 25,
                "rank_gain": 15,
            },
            {
                "date": "2025-03-31",
                "song": "Spark",
                "artist": "Artist Gamma",
                "previous_rank": 25,
                "position": 40,
                "rank_gain": -15,
            },
            {
                "date": "2025-04-01",
                "song": "Riser",
                "artist": "Artist Beta",
                "previous_rank": 25,
                "position": 20,
                "rank_gain": 5,
            },
            {
                "date": "2025-04-01",
                "song": "Echo",
                "artist": "Artist Beta",
                "previous_rank": 20,
                "position": 25,
                "rank_gain": -5,
            },
            {
                "date": "2025-03-31",
                "song": "Slider",
                "artist": "Artist Alpha",
                "previous_rank": 5,
                "position": 6,
                "rank_gain": -1,
            },
        ],
    }


def test_cli_reports_songs(synthetic_csv):
    report = load_report(synthetic_csv)
    assert report["songs"] == {
        "eligible_tracks": 51,
        "eligible_dates": 4,
        "longest": [
            {
                "song": "Café Zero",
                "artist": "Artist Alpha",
                "days": 4,
                "average_rank": 1.0,
                "best_rank": 1,
                "denominator": 4,
            },
            {
                "song": "Filler 01",
                "artist": "Artist Alpha",
                "days": 4,
                "average_rank": 2.0,
                "best_rank": 2,
                "denominator": 4,
            },
            {
                "song": "Filler 02",
                "artist": "Artist Alpha",
                "days": 4,
                "average_rank": 3.0,
                "best_rank": 3,
                "denominator": 4,
            },
            {
                "song": "Filler 03",
                "artist": "Artist Alpha",
                "days": 4,
                "average_rank": 4.0,
                "best_rank": 4,
                "denominator": 4,
            },
            {
                "song": "Slider",
                "artist": "Artist Alpha",
                "days": 4,
                "average_rank": 6.5,
                "best_rank": 5,
                "denominator": 4,
            },
        ],
        "highest_average_score": [
            {
                "song": "Filler 42",
                "artist": "Artist Gamma",
                "average_score": 92.0,
                "days": 4,
                "denominator": 4,
            },
            {
                "song": "Filler 41",
                "artist": "Artist Gamma",
                "average_score": 91.0,
                "days": 4,
                "denominator": 4,
            },
            {
                "song": "Filler 40",
                "artist": "Artist Gamma",
                "average_score": 90.0,
                "days": 4,
                "denominator": 4,
            },
            {
                "song": "Debut",
                "artist": "Artist Gamma",
                "average_score": 90.0,
                "days": 3,
                "denominator": 3,
            },
            {
                "song": "Filler 39",
                "artist": "Artist Gamma",
                "average_score": 89.0,
                "days": 4,
                "denominator": 4,
            },
        ],
        "best_rank_days_pearson": 0.235131,
    }


def test_cli_reports_artists(synthetic_csv):
    report = load_report(synthetic_csv)
    assert report["artists"] == {
        "total_slots": 200,
        "top": [
            {
                "artist": "Artist Alpha",
                "songs": 20,
                "active_days": 4,
                "slots": 80,
                "share_pct": 40.0,
            },
            {
                "artist": "Artist Beta",
                "songs": 20,
                "active_days": 4,
                "slots": 77,
                "share_pct": 38.5,
            },
            {
                "artist": "Artist Gamma",
                "songs": 11,
                "active_days": 4,
                "slots": 43,
                "share_pct": 21.5,
            },
        ],
        "monthly_top": [
            {
                "month": "2025-03",
                "artist": "Artist Alpha",
                "slots": 40,
                "denominator": 100,
                "share_pct": 40.0,
            },
            {
                "month": "2025-04",
                "artist": "Artist Alpha",
                "slots": 40,
                "denominator": 100,
                "share_pct": 40.0,
            },
        ],
    }


def test_cli_reports_popularity(synthetic_csv):
    report = load_report(synthetic_csv)
    assert report["popularity"] == {
        "pearson_rank_score": {"all": 0.758253, "excluding_zero": 0.815256},
        "cutoffs": [
            {"cutoff": 10, "count": 40, "mean": 56.15, "median": 54.5},
            {"cutoff": 20, "count": 80, "mean": 58.9125, "median": 59.5},
            {"cutoff": 50, "count": 200, "mean": 70.42, "median": 72.0},
        ],
        "volatility_relation": {"tracks": 50, "pearson": 0.188464},
    }


def test_cli_reports_attributes(synthetic_csv):
    report = load_report(synthetic_csv)
    assert report["attributes"] == {
        "explicit": [
            {
                "value": "No",
                "slots": 133,
                "tracks": 34,
                "mean_rank": 25.090226,
                "mean_score": 68.43609,
                "share_pct": 66.5,
            },
            {
                "value": "Yes",
                "slots": 67,
                "tracks": 17,
                "mean_rank": 26.313433,
                "mean_score": 74.358209,
                "share_pct": 33.5,
            },
        ],
        "album_type": [
            {
                "value": "album",
                "slots": 100,
                "tracks": 25,
                "mean_rank": 25.64,
                "mean_score": 72.24,
                "share_pct": 50.0,
            },
            {
                "value": "compilation",
                "slots": 4,
                "tracks": 1,
                "mean_rank": 22.5,
                "mean_score": 76.5,
                "share_pct": 2.0,
            },
            {
                "value": "single",
                "slots": 96,
                "tracks": 25,
                "mean_rank": 25.479167,
                "mean_score": 68.270833,
                "share_pct": 48.0,
            },
        ],
        "correlations": {
            "duration_rank": 0.200067,
            "duration_score": 0.333396,
            "album_size_rank": -0.131332,
            "album_size_score": 0.15024,
        },
    }


def test_cli_output_is_deterministic_and_leak_free(synthetic_csv, tmp_path):
    first = run_cli(synthetic_csv)
    second = run_cli(synthetic_csv)
    assert first.returncode == second.returncode == 0
    assert first.stderr == second.stderr == ""
    assert first.stdout == second.stdout
    report = json.loads(first.stdout)
    assert set(report) == {
        "coverage",
        "movement",
        "songs",
        "artists",
        "popularity",
        "attributes",
    }
    output = first.stdout
    assert output.isascii()
    assert "Caf\\u00e9 Zero" in output
    assert "Café" not in output
    assert str(tmp_path) not in output
    assert "example.test" not in output
    assert "https://" not in output
    assert "album_cover_url" not in output
    assert "NaN" not in output
    assert "Infinity" not in output


def test_cli_emits_null_for_undefined_metrics(tmp_path):
    day = date(2025, 5, 1)
    specials = DAY_SPECIALS[date(2025, 3, 30)]
    path = write_csv(tmp_path / "single.csv", list(snapshot_rows(day, specials, 0)))
    result = run_cli(path)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["movement"]["comparable_transitions"] == 0
    assert report["movement"]["largest_moves"] == []
    assert report["songs"]["best_rank_days_pearson"] is None
    assert report["popularity"]["volatility_relation"] == {"tracks": 0, "pearson": None}
    assert "null" in result.stdout
    assert "NaN" not in result.stdout
    assert "Infinity" not in result.stdout


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("missing.csv", None, "Supply a readable UTF-8 playlist CSV."),
        ("bad.csv", "date,position\n", "ten portal columns"),
    ],
)
def test_cli_rejects_invalid_input(tmp_path, filename, content, message):
    path = tmp_path / filename
    if content is not None:
        path.write_text(content, encoding="utf-8")
    result = run_cli(path)
    assert result.returncode == 2
    assert result.stdout == ""
    assert message in result.stderr
    assert str(tmp_path) not in result.stderr


def test_cli_rejects_malformed_record_width_quoting_and_unknown_enum(tmp_path):
    day = date(2025, 5, 1)
    specials = DAY_SPECIALS[date(2025, 3, 30)]
    rows = list(snapshot_rows(day, specials, 0))

    extra = tmp_path / "extra.csv"
    write_csv(extra, [["extra", *row] for row in rows])
    result = run_cli(extra)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "starting at line 2 has 11 fields" in result.stderr
    assert str(tmp_path) not in result.stderr

    missing = tmp_path / "missing_field.csv"
    write_csv(missing, [row[:-1] for row in rows])
    result = run_cli(missing)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "starting at line 2 has 9 fields" in result.stderr
    assert str(tmp_path) not in result.stderr

    bad_type = tmp_path / "bad_type.csv"
    write_csv(bad_type, [row[:6] + ["typo"] + row[7:] for row in rows])
    result = run_cli(bad_type)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "album_type must be album, single or compilation" in result.stderr
    assert str(tmp_path) not in result.stderr

    malformed_quote = tmp_path / "malformed_quote.csv"
    malformed_quote.write_text(
        ",".join(COLUMNS)
        + "\n"
        + '01-05-2025,1,"Unclosed,Artist,80,150000,single,1,FALSE,https://example.test/c\n',
        encoding="utf-8",
    )
    result = run_cli(malformed_quote)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "Malformed CSV quoting starting at line 2" in result.stderr
    assert str(tmp_path) not in result.stderr
