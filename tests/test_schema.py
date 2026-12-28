import pytest

from chhoo.schema import Axis, GraphRecord, Value, record_from_dict, record_to_dict


def record(**changes):
    base = dict(
        id="book-p001-g1", source_link="https://example.org/book.pdf", page=1,
        graph_type="bar", title="Rain", x_axis=Axis("Month"), y_axis=Axis("Rain", "mm", (0, 10)),
        series=("Rain",), categories=("Jan",),
        values=(Value("Rain", "Jan", 5, "not_checked", "Not checked yet"),),
        status="not_checked", reason="Not checked yet", is_mock=True,
    )
    return GraphRecord(**{**base, **changes})


def test_record_survives_a_round_trip():
    assert record_from_dict(record_to_dict(record())) == record()


def test_not_reliable_value_must_not_carry_a_number():
    with pytest.raises(ValueError, match="must be empty"):
        Value("Rain", "Jan", 5, "not_reliable", "Covered by ink")


def test_not_reliable_value_needs_a_reason():
    with pytest.raises(ValueError, match="reason"):
        Value("Rain", "Jan", None, "not_reliable", "")


def test_accepted_value_needs_a_number():
    with pytest.raises(ValueError, match="number"):
        Value("Rain", "Jan", None, "accepted", "")


def test_unknown_status_is_rejected():
    with pytest.raises(ValueError, match="status"):
        Value("Rain", "Jan", 5, "maybe", "")


def test_only_bar_and_line_graphs_are_allowed():
    with pytest.raises(ValueError, match="graph type"):
        record(graph_type="pie")


def test_values_must_cover_every_series_and_category_once():
    with pytest.raises(ValueError, match="exactly one value"):
        record(categories=("Jan", "Feb"))


def test_failed_graph_has_a_reason_and_no_values():
    failed = record(graph_type=None, series=(), categories=(), values=(), status="failed", reason="Bad JSON")
    assert failed.status == "failed"
    with pytest.raises(ValueError):
        record(status="failed", reason="Bad JSON")


@pytest.mark.parametrize("bad", ["junk", float("nan"), float("inf"), True])
def test_value_must_be_a_real_number(bad):
    with pytest.raises(ValueError, match="number"):
        Value("Rain", "Jan", bad, "accepted", "")


def test_repeated_series_is_rejected():
    value = Value("Rain", "Jan", 5, "not_checked", "")
    with pytest.raises(ValueError, match="exactly one value"):
        record(series=("Rain", "Rain"), values=(value, value))


def test_checked_graph_cannot_contain_unchecked_values():
    with pytest.raises(ValueError, match="checked"):
        record(status="checked")
