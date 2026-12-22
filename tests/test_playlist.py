import base64
import csv
import json
import math
import re
import struct
import tomllib
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from streamlit import config as streamlit_config
from streamlit.testing.v1 import AppTest

from playlist import COLUMNS, DatasetError, artists, load_playlist, with_scores


def snapshot(day: date, *, prefix: str = "", album_type: str = "single"):
    for position in range(1, 51):
        yield [
            day.strftime("%d-%m-%Y"),
            position,
            f"{prefix}Song {position}",
            "Artist, Name",
            0 if position == 1 else 80,
            150000,
            album_type,
            1,
            "TRUE" if position == 1 else "FALSE",
            "https://example.test/cover",
        ]


def csv_file(tmp_path, rows):
    path = tmp_path / "playlist.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    return path


def test_preserves_conflict_and_uses_only_valid_adjacent_days(tmp_path):
    first = date(2025, 3, 1)
    rows = [
        *snapshot(first),
        *snapshot(first + timedelta(days=1), prefix="New "),
        *snapshot(first + timedelta(days=3)),
        *snapshot(first + timedelta(days=3), prefix="Conflicting "),
        *snapshot(first + timedelta(days=4)),
    ]
    result = load_playlist(csv_file(tmp_path, rows))
    assert len(result.raw) == 250
    assert len(result.daily) == 150
    assert result.conflicting_dates == (pd.Timestamp("2025-03-04"),)
    assert list(result.missing_dates) == [pd.Timestamp("2025-03-03")]
    assert result.raw.loc[result.raw["conflict"], "snapshot_seq"].value_counts().to_dict() == {
        1: 50,
        2: 50,
    }
    assert result.daily["entered"].sum() == result.daily["exits_next_day"].sum() == 50
    assert not result.daily.loc[result.daily["date"].eq("2025-03-05"), "prior_day_valid"].any()
    assert with_scores(result.daily, include_zero=False)["score"].isna().sum() == 3
    assert artists(result.daily)["slot_share_pct"].tolist() == [100.0]


def test_rejects_malformed_rank_block(tmp_path):
    rows = list(snapshot(date(2025, 3, 1)))
    rows[1][1] = rows[0][1]
    with pytest.raises(DatasetError, match="invalid Top 50"):
        load_playlist(csv_file(tmp_path, rows))


def test_rejects_extra_and_missing_fields_without_inferring_index(tmp_path):
    start = date(2025, 3, 1)
    prefixed = [["extra", *row] for row in snapshot(start)]
    with pytest.raises(DatasetError, match=r"starting at line 2 has 11 fields"):
        load_playlist(csv_file(tmp_path, prefixed))

    extra_later = list(snapshot(start))
    extra_later[2] = [*extra_later[2], "extra"]
    with pytest.raises(DatasetError, match=r"starting at line 4 has 11 fields"):
        load_playlist(csv_file(tmp_path, extra_later))

    missing = list(snapshot(start))
    missing[0] = missing[0][:-1]
    with pytest.raises(DatasetError, match=r"starting at line 2 has 9 fields"):
        load_playlist(csv_file(tmp_path, missing))


def test_preserves_quoted_commas_newlines_and_record_start_lines(tmp_path):
    start = date(2025, 3, 1)
    rows = list(snapshot(start))
    rows[0][2] = "Song, with comma\nand newline"
    rows[0][3] = "Artist, With Comma"
    result = load_playlist(csv_file(tmp_path, rows))
    first = result.daily.loc[result.daily["position"].eq(1)].iloc[0]
    assert first["song"] == "Song, with comma\nand newline"
    assert first["artist"] == "Artist, With Comma"
    assert result.raw["source_row"].iloc[:3].tolist() == [2, 4, 5]


def test_rejects_malformed_quoting_with_record_start_line(tmp_path):
    header = ",".join(COLUMNS)
    valid = "01-03-2025,1,Song 1,Artist,80,150000,single,1,FALSE,https://example.test/cover"
    malformed = '01-03-2025,2,"Unclosed,Artist,80,150000,single,1,FALSE,https://example.test/cover'
    path = tmp_path / "malformed.csv"
    path.write_text(f"{header}\n{valid}\n{malformed}\n", encoding="utf-8", newline="")
    with pytest.raises(DatasetError, match="Malformed CSV quoting starting at line 3"):
        load_playlist(path)


def test_rejects_non_utf8_and_inexact_header(tmp_path):
    header = ",".join(COLUMNS).encode("utf-8")
    row = b"01-03-2025,1,Song,Artist,80,150000,single,1,FALSE,https://example.test/\xff"
    encoded = tmp_path / "encoded.csv"
    encoded.write_bytes(header + b"\n" + row + b"\n")
    with pytest.raises(DatasetError, match="readable UTF-8 playlist CSV"):
        load_playlist(encoded)

    header_path = tmp_path / "header.csv"
    header_path.write_text(",".join(COLUMNS[:-1]) + ",extra\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="ten portal columns"):
        load_playlist(header_path)


def test_rejects_unknown_album_type_and_normalizes_known_value(tmp_path):
    day = date(2025, 3, 1)
    with pytest.raises(DatasetError, match="album_type must be album, single or compilation"):
        load_playlist(csv_file(tmp_path, list(snapshot(day, album_type="typo"))))

    result = load_playlist(csv_file(tmp_path, list(snapshot(day, album_type=" Album "))))
    assert set(result.daily["album_type"]) == {"album"}


def test_dashboard_controls_use_a_shared_filter(tmp_path, monkeypatch):
    start = date(2025, 3, 1)
    path = csv_file(
        tmp_path, [*snapshot(start), *snapshot(start + timedelta(days=1), album_type="album")]
    )
    monkeypatch.setenv("PLAYLIST_DATA_PATH", str(path))
    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py", default_timeout=30
    ).run()
    assert not app.exception
    assert len(app.tabs) == 5
    assert app.metric[0].value == "100"
    app.slider[0].set_value((1, 10)).run()
    assert not app.exception
    assert app.metric[0].value == "20"
    app.multiselect(key="artist_filter").set_value(["artist, name"]).run()
    assert app.metric[0].value == "20"
    app.multiselect(key="song_filter").set_value([0]).run()
    assert app.metric[0].value == "2"


def test_dashboard_handles_missing_input(tmp_path, monkeypatch):
    monkeypatch.setenv("PLAYLIST_DATA_PATH", str(tmp_path / "missing.csv"))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    assert not app.exception
    assert app.error[0].value == "The playlist CSV is unavailable."


def test_dashboard_reports_invalid_schema(tmp_path, monkeypatch):
    path = tmp_path / "invalid.csv"
    path.write_text("date,position\n01-01-2025,1\n", encoding="utf-8")
    monkeypatch.setenv("PLAYLIST_DATA_PATH", str(path))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    assert not app.exception
    assert app.error[0].value == "The CSV needs the ten portal columns and at least one snapshot."
    assert "DD-MM-YYYY" in app.info[0].value


def test_dashboard_charts_share_config_and_invert_rank_axes(tmp_path, monkeypatch):
    start = date(2025, 3, 1)
    rows = [*snapshot(start), *snapshot(start + timedelta(days=1))]
    app = dashboard_app(tmp_path, monkeypatch, rows)
    assert not app.exception
    charts = app.get("plotly_chart")
    keys = {chart.proto.id.rsplit("-", 1)[-1] for chart in charts}
    assert keys == {
        "chart_timeline_activity",
        "chart_timeline_bands",
        "chart_timeline_move_hist",
        "chart_track_rank",
        "chart_track_rolling",
        "chart_track_reach",
        "chart_artist_share",
        "chart_popularity_scatter",
        "chart_popularity_cutoffs",
        "chart_popularity_stability",
        "chart_explicit_rank",
        "chart_duration_score",
        "chart_album_size_rank",
    }
    assert len(charts) == len(keys)
    for chart in charts:
        config = json.loads(chart.proto.config)
        figure = json.loads(chart.proto.spec)
        layout = figure["layout"]
        assert chart.proto.theme == "streamlit"
        assert chart.proto.alt
        assert config["displaylogo"] is False
        assert config["responsive"] is True
        assert set(config["modeBarButtonsToRemove"]) == {"select2d", "lasso2d"}
        assert layout["legend"]["orientation"] == "h"
        assert layout["legend"]["y"] == 1.02
        assert layout["margin"] == {"l": 12, "r": 12, "t": 48, "b": 36}
        if chart.proto.id.endswith(
            (
                "chart_timeline_activity",
                "chart_track_rank",
                "chart_track_rolling",
                "chart_artist_share",
            )
        ):
            assert all(trace["connectgaps"] is False for trace in figure["data"])
    for suffix in ("chart_track_rank", "chart_explicit_rank", "chart_album_size_rank"):
        chart = next(chart for chart in charts if chart.proto.id.endswith(suffix))
        y_axis = json.loads(chart.proto.spec)["layout"]["yaxis"]
        assert y_axis["autorange"] == "reversed"
        assert y_axis["range"] == [50.5, 0.5]


def dashboard_app(tmp_path, monkeypatch, rows):
    path = csv_file(tmp_path, rows)
    monkeypatch.setenv("PLAYLIST_DATA_PATH", str(path))
    return AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py", default_timeout=30
    ).run()


def decode_trace_values(trace, axis):
    values = trace.get(axis)
    if isinstance(values, dict) and "bdata" in values:
        formats = {
            "f8": "d",
            "f4": "f",
            "i8": "q",
            "i4": "i",
            "i2": "h",
            "i1": "b",
            "u8": "Q",
            "u4": "I",
            "u2": "H",
            "u1": "B",
        }
        fmt = formats[values["dtype"]]
        raw = base64.b64decode(values["bdata"])
        return list(struct.unpack(f"<{len(raw) // struct.calcsize(fmt)}{fmt}", raw))
    return values


def figure_for(app, key):
    chart = next(chart for chart in app.get("plotly_chart") if chart.proto.id.endswith(key))
    return json.loads(chart.proto.spec)


def chart_keys(app):
    return {chart.proto.id.rsplit("-", 1)[-1] for chart in app.get("plotly_chart")}


def test_dashboard_date_presets_use_only_eligible_endpoints(tmp_path, monkeypatch):
    days = [
        date(2024, 6, 1),
        date(2024, 11, 1),
        date(2025, 1, 10),
        date(2025, 2, 1),
        date(2025, 4, 10),
    ]
    rows = [row for day in days for row in snapshot(day)]
    app = dashboard_app(tmp_path, monkeypatch, rows)
    assert not app.exception
    widget = app.date_input(key="dates")
    assert widget.proto.quick_select_mode != 0
    options = {option.label: tuple(option.dates) for option in widget.proto.quick_select_options}
    assert options == {
        "Full span": ("2024-06-01", "2025-04-10"),
        "Last 90 calendar days": ("2025-02-01", "2025-04-10"),
        "2024 (source-labeled)": ("2024-06-01", "2024-11-01"),
        "2025 (source-labeled)": ("2025-01-10", "2025-04-10"),
    }
    eligible = {day.isoformat() for day in days}
    assert all(endpoint in eligible for pair in options.values() for endpoint in pair)


def test_dashboard_date_presets_skip_duplicate_endpoints(tmp_path, monkeypatch):
    start = date(2025, 3, 1)
    rows = [*snapshot(start), *snapshot(start + timedelta(days=1))]
    app = dashboard_app(tmp_path, monkeypatch, rows)
    assert not app.exception
    options = {
        option.label: tuple(option.dates)
        for option in app.date_input(key="dates").proto.quick_select_options
    }
    assert options == {"Full span": ("2025-03-01", "2025-03-02")}


def test_dashboard_one_day_interval_renders_line_markers(tmp_path, monkeypatch):
    start = date(2025, 3, 1)
    rows = [*snapshot(start), *snapshot(start + timedelta(days=1), prefix="New ")]
    app = dashboard_app(tmp_path, monkeypatch, rows)
    app.date_input(key="dates").set_value((start, start)).run()
    assert not app.exception
    line_keys = [
        "chart_timeline_activity",
        "chart_track_rank",
        "chart_track_rolling",
        "chart_artist_share",
    ]
    assert set(line_keys) <= chart_keys(app)
    for key in line_keys:
        figure = figure_for(app, key)
        finite_found = False
        for trace in figure["data"]:
            assert trace.get("connectgaps") is False
            assert "lines" in trace.get("mode", "")
            assert "markers" in trace.get("mode", "")
            assert trace.get("marker", {}).get("size", 0) > 0
            values = decode_trace_values(trace, "y")
            if any(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in values
            ):
                finite_found = True
        assert finite_found, key


def test_dashboard_monthly_artist_share_zero_and_no_data_months(tmp_path, monkeypatch):
    january = date(2025, 1, 30)
    march = date(2025, 3, 1)
    rows = []
    for row in snapshot(january, prefix="Leader "):
        row[3] = "Leader Credit"
        rows.append(row)
    for row in snapshot(march, prefix="Other "):
        row[3] = "Other Credit"
        rows.append(row)
    app = dashboard_app(tmp_path, monkeypatch, rows)
    assert not app.exception
    figure = figure_for(app, "chart_artist_share")
    traces = {trace["name"]: decode_trace_values(trace, "y") for trace in figure["data"]}
    assert set(traces) == {"Leader Credit", "Other Credit"}
    assert traces["Leader Credit"][0] == pytest.approx(100.0)
    assert traces["Other Credit"][0] == 0
    assert math.isnan(traces["Leader Credit"][1])
    assert math.isnan(traces["Other Credit"][1])
    assert traces["Leader Credit"][2] == 0
    assert traces["Other Credit"][2] == pytest.approx(100.0)


def test_dashboard_guards_masked_score_charts_but_keeps_rank_views(tmp_path, monkeypatch):
    start = date(2025, 3, 1)
    rows = [*snapshot(start), *snapshot(start + timedelta(days=1), prefix="New ")]
    app = dashboard_app(tmp_path, monkeypatch, rows)
    app.date_input(key="dates").set_value((start, start)).run()
    app.slider(key="rank_filter").set_value((1, 1)).run()
    app.checkbox(key="include_zero").uncheck().run()
    assert not app.exception
    keys = chart_keys(app)
    assert "chart_track_rank" in keys
    assert "chart_album_size_rank" in keys
    assert "chart_track_rolling" not in keys
    assert "chart_duration_score" not in keys
    infos = [item.value for item in app.info]
    assert any("rolling trend" in text and "No popularity scores" in text for text in infos)
    assert any("duration-versus-score" in text and "No popularity scores" in text for text in infos)
    assert "No popularity scores are available under the selected filters." in infos


def test_dashboard_duration_scatter_uses_only_finite_score_points(tmp_path, monkeypatch):
    start = date(2025, 3, 1)
    rows = [*snapshot(start), *snapshot(start + timedelta(days=1))]
    app = dashboard_app(tmp_path, monkeypatch, rows)
    app.checkbox(key="include_zero").uncheck().run()
    assert not app.exception
    assert "chart_duration_score" in chart_keys(app)
    figure = figure_for(app, "chart_duration_score")
    ys = [value for trace in figure["data"] for value in decode_trace_values(trace, "y")]
    assert len(ys) == 98
    assert all(isinstance(value, (int, float)) and math.isfinite(value) for value in ys)
    album_figure = figure_for(app, "chart_album_size_rank")
    album_y = [value for trace in album_figure["data"] for value in decode_trace_values(trace, "y")]
    assert len(album_y) == 100
    captions = " ".join(item.value for item in app.caption)
    assert "98 of 98 scored chart slots" in captions
    assert "100 of 100 matching chart slots" in captions


def test_dashboard_scatter_samples_are_bounded_deterministic_and_svg(tmp_path, monkeypatch):
    start = date(2025, 1, 1)
    rows = [row for offset in range(41) for row in snapshot(start + timedelta(days=offset))]
    app = dashboard_app(tmp_path, monkeypatch, rows)
    assert not app.exception
    assert app.metric[0].value == "2,050"
    scatter_keys = [
        "chart_track_reach",
        "chart_popularity_scatter",
        "chart_popularity_stability",
        "chart_duration_score",
        "chart_album_size_rank",
    ]
    assert set(scatter_keys) <= chart_keys(app)
    for key in scatter_keys:
        figure = figure_for(app, key)
        for trace in figure["data"]:
            assert trace["type"] == "scatter"
            assert len(decode_trace_values(trace, "x")) <= 2_000
            assert len(decode_trace_values(trace, "y")) <= 2_000
    for key in ("chart_popularity_scatter", "chart_duration_score", "chart_album_size_rank"):
        figure = figure_for(app, key)
        assert sum(len(decode_trace_values(t, "y")) for t in figure["data"]) == 2_000
    for chart in app.get("plotly_chart"):
        figure = json.loads(chart.proto.spec)
        assert all(
            trace["type"] not in {"scattergl", "scatter3d", "splom"} for trace in figure["data"]
        )
    captions = " ".join(item.value for item in app.caption)
    assert "2,000 of 2,050 scored rows" in captions
    assert "2,000 of 2,050 matching chart slots" in captions
    first_scatter = figure_for(app, "chart_popularity_scatter")
    app.run()
    assert not app.exception
    assert figure_for(app, "chart_popularity_scatter") == first_scatter


def test_dashboard_reset_restores_filters_and_sensitivity(tmp_path, monkeypatch):
    start = date(2025, 3, 1)
    rows = [
        *snapshot(start),
        *snapshot(start + timedelta(days=1), prefix="New ", album_type="album"),
    ]
    app = dashboard_app(tmp_path, monkeypatch, rows)
    assert not app.exception
    app.slider(key="rank_filter").set_value((1, 10)).run()
    app.multiselect(key="artist_filter").set_value(["artist, name"]).run()
    app.segmented_control(key="album_filter").set_value(["album"]).run()
    app.multiselect(key="song_filter").set_value([51]).run()
    app.checkbox(key="skip_unchanged").check().run()
    app.checkbox(key="include_zero").uncheck().run()
    app.multiselect(key="track_comparison").set_value([]).run()
    assert not app.exception
    assert [metric.value for metric in app.metric[:6]] == ["1", "1", "1", "2.0", "80.0", "0.0%"]
    assert any("Select one or more tracks above to plot trends." in item.value for item in app.info)
    app.multiselect(key="song_filter").set_value([50]).run()
    assert not app.exception
    assert list(app.multiselect(key="track_comparison").value) == [50]
    app.button(key="reset_filters").click().run()
    assert not app.exception
    assert app.date_input(key="dates").value == (start, start + timedelta(days=1))
    assert app.slider(key="rank_filter").value == (1, 50)
    assert app.multiselect(key="artist_filter").value == []
    assert app.multiselect(key="song_filter").value == []
    assert not app.segmented_control(key="album_filter").value
    assert app.checkbox(key="skip_unchanged").value is False
    assert app.checkbox(key="include_zero").value is True
    assert [metric.value for metric in app.metric[:6]] == [
        "100",
        "100",
        "1",
        "25.5",
        "78.4",
        "2.0%",
    ]
    assert not any(
        "Select one or more tracks above to plot trends." in item.value for item in app.info
    )
    assert len(app.multiselect(key="track_comparison").value) == 3


def test_dashboard_all_conflicting_dates_shows_conflict_evidence(tmp_path, monkeypatch):
    day = date(2025, 3, 1)
    rows = [*snapshot(day, prefix="First "), *snapshot(day, prefix="Second ")]
    app = dashboard_app(tmp_path, monkeypatch, rows)
    assert not app.exception
    assert app.warning[0].value == "All available dates have conflicting snapshots."
    assert len(app.metric) == 0
    assert len(app.expander) == 1
    assert "Coverage, provenance" in app.expander[0].label
    captions = " ".join(item.value for item in app.caption)
    assert "2025-03-01" in captions
    assert "0 eligible dates" in captions
    conflicts = [
        frame.value
        for frame in app.dataframe
        if {"snapshot_seq", "source_row"} <= set(frame.value.columns)
    ]
    assert len(conflicts) == 1
    conflict = conflicts[0]
    assert len(conflict) == 100
    assert set(conflict["snapshot_seq"]) == {1, 2}
    assert {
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
    } <= set(conflict.columns)


def test_dashboard_keeps_provenance_and_conflicts_when_range_incomplete(tmp_path, monkeypatch):
    start = date(2025, 3, 1)
    rows = [
        *snapshot(start),
        *snapshot(start + timedelta(days=1)),
        *snapshot(start + timedelta(days=3)),
        *snapshot(start + timedelta(days=3), prefix="Conflicting "),
        *snapshot(start + timedelta(days=4)),
    ]
    app = dashboard_app(tmp_path, monkeypatch, rows)
    assert not app.exception
    captions = " ".join(item.value for item in app.caption)
    assert "2025-03-01 to 2025-03-05" in captions
    assert "3 eligible dates" in captions
    assert "2025-03-04" in captions
    assert "2025-03-03" in captions
    assert app.metric[0].value == "150"
    assert any(len(frame.value) == 100 for frame in app.dataframe)
    app.date_input(key="dates").set_value((start,)).run()
    assert not app.exception
    assert app.info[0].value == "Select both a start date and an end date to apply filters."
    assert len(app.metric) == 0
    assert len(app.expander) == 1
    assert any(len(frame.value) == 100 for frame in app.dataframe)
    captions = " ".join(item.value for item in app.caption)
    assert "2025-03-01 to 2025-03-05" in captions
    assert "2025-03-03" in captions
    app.date_input(key="dates").set_value((start, start + timedelta(days=1))).run()
    assert not app.exception
    assert app.metric[0].value == "100"
    captions = [item.value for item in app.caption]
    assert any(
        "2025-03-01 to 2025-03-05" in text and "2025-03-04" in text and "2025-03-03" in text
        for text in captions
    )
    assert any("2025-03-01 to 2025-03-02" in text for text in captions)


def test_dashboard_empty_filter_reset_and_targeted_empty_states(tmp_path, monkeypatch):
    start = date(2025, 3, 1)
    rows = [*snapshot(start), *snapshot(start + timedelta(days=1), prefix="New ")]
    app = dashboard_app(tmp_path, monkeypatch, rows)
    app.date_input(key="dates").set_value(
        (start + timedelta(days=1), start + timedelta(days=1))
    ).run()
    app.multiselect(key="song_filter").set_value([0]).run()
    assert not app.exception
    assert app.warning[0].value == "No chart observations match the selected filters."
    assert any(button.key == "reset_filters_main" for button in app.button)
    app.button(key="reset_filters_main").click().run()
    assert not app.exception
    assert app.metric[0].value == "100"
    assert app.date_input(key="dates").value == (start, start + timedelta(days=1))
    assert app.multiselect(key="song_filter").value == []
    app.date_input(key="dates").set_value((start, start)).run()
    app.slider(key="rank_filter").set_value((1, 1)).run()
    app.checkbox(key="include_zero").uncheck().run()
    assert not app.exception
    assert app.metric[0].value == "1"
    assert app.metric[4].value == "N/A"
    infos = [item.value for item in app.info]
    assert any("No comparable rank movements" in text for text in infos)
    assert any("No fast risers" in text for text in infos)
    assert any("No slow decliners" in text for text in infos)
    assert "No popularity scores are available under the selected filters." in infos
    app.slider(key="rank_filter").set_value((1, 2)).run()
    assert not app.exception
    assert app.metric[4].value == "80.0"
    assert any(
        "No tracks have both rank and popularity volatility" in item.value for item in app.info
    )


def test_dashboard_sensitivity_toggles_filter_rows(tmp_path, monkeypatch):
    start = date(2025, 3, 1)
    rows = [*snapshot(start), *snapshot(start + timedelta(days=1))]
    app = dashboard_app(tmp_path, monkeypatch, rows)
    assert app.metric[0].value == "100"
    repeat_help = app.checkbox(key="skip_unchanged").help
    zero_help = app.checkbox(key="include_zero").help
    assert "1 repeated-ranking date in the loaded eligible data" in repeat_help
    assert "2 zero-score rows in the loaded eligible data" in zero_help
    assert "58" not in repeat_help
    assert "189" not in zero_help
    app.checkbox(key="skip_unchanged").check().run()
    assert not app.exception
    assert app.metric[0].value == "50"
    app.checkbox(key="skip_unchanged").uncheck().run()
    app.slider(key="rank_filter").set_value((1, 10)).run()
    assert app.metric[4].value == "72.0"
    app.checkbox(key="include_zero").uncheck().run()
    assert app.metric[4].value == "80.0"


def test_streamlit_theme_config_uses_supported_native_tokens():
    config_path = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    with config_path.open("rb") as handle:
        settings = tomllib.load(handle)
    assert settings["browser"]["gatherUsageStats"] is False
    theme = settings["theme"]
    assert theme["base"] == "light"
    assert theme["font"] == "sans-serif"
    assert theme["headingFont"] == "serif"
    assert theme["codeFont"] == "monospace"
    assert theme["baseRadius"] == "6px"
    assert theme["buttonRadius"] == "6px"
    assert theme["metricValueFontSize"] == "1.65rem"
    assert theme["metricValueFontWeight"] == 600
    hex_color = re.compile(r"^#[0-9A-Fa-f]{6}$")

    def assert_palette(colors, length):
        assert len(colors) == length
        assert len(set(colors)) == length
        assert all(hex_color.fullmatch(color) for color in colors)

    assert_palette(theme["chartCategoricalColors"], 7)
    assert_palette(theme["chartSequentialColors"], 10)
    assert_palette(theme["chartDivergingColors"], 10)
    assert_palette(theme["dark"]["chartCategoricalColors"], 7)

    def luminance(color):
        channels = [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
        linear = [
            channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4
            for channel in channels
        ]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    assert all(
        luminance(dark) > luminance(light)
        for light, dark in zip(
            theme["chartCategoricalColors"], theme["dark"]["chartCategoricalColors"]
        )
    )
    assert theme["light"]["backgroundColor"] == "#F7F5F0"
    assert theme["light"]["textColor"] == "#1A1D21"
    assert theme["light"]["primaryColor"] == "#0F5C6E"
    assert theme["light"]["sidebar"]["backgroundColor"] == "#EFECE5"
    assert theme["dark"]["backgroundColor"] == "#111518"
    assert theme["dark"]["textColor"] == "#ECEAE4"
    assert theme["dark"]["primaryColor"] == "#5BB4C6"
    assert theme["dark"]["sidebar"]["backgroundColor"] == "#0D1013"

    def option_paths(table, prefix=""):
        for key, value in table.items():
            name = f"{prefix}{key}"
            if isinstance(value, dict):
                yield from option_paths(value, f"{name}.")
            else:
                yield name

    supported = set(streamlit_config.get_config_options())
    assert set(option_paths(settings)) <= supported


def test_accepts_utf8_signature_and_escaped_quotes(tmp_path):
    rows = list(snapshot(date(2025, 3, 1)))
    rows[0][2] = 'A "quoted",\nmultiline title'
    path = csv_file(tmp_path, rows)
    path.write_bytes(bytes.fromhex("efbbbf") + path.read_bytes())
    result = load_playlist(path)
    assert result.daily.iloc[0]["song"] == rows[0][2]
    assert result.daily.iloc[1]["source_row"] == 4


def test_rejects_bare_quote_inside_unquoted_field(tmp_path):
    path = csv_file(tmp_path, snapshot(date(2025, 3, 1)))
    path.write_bytes(path.read_bytes().replace(b"Song 1,", b'So"ng 1,', 1))
    with pytest.raises(DatasetError, match="Malformed CSV quoting starting at line 2"):
        load_playlist(path)
