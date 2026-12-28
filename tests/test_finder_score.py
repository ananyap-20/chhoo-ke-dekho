import json
import pytest
from PIL import Image

from chhoo.finder_score import label_page_html, report, score

BOX = [10, 20, 60, 80]


def page(number, group, count, *verdicts):
    return {"page": f"p{number}", "group": group, "count": count,
            "areas": [{"box": BOX, "kind": "bar", "verdict": v} for v in verdicts]}


def test_found_missed_cut_and_wrong_are_counted_per_group():
    pages = [page(1, "test", 2, "full", "wrong"), page(2, "test", 1, "cut"), page(3, "test", 0),
             page(9, "tuning", 1, "full")]
    result = score(pages)
    assert result["test"] == {"pages": 3, "graphs": 3, "found": 1, "cut_off": 1, "missed": 1, "wrong": 1, "conflicts": []}
    assert result["tuning"]["found"] == 1


def test_more_boxes_marked_as_graphs_than_counted_is_reported_not_hidden():
    result = score([page(4, "test", 1, "full", "full")])["test"]
    assert result["conflicts"] == ["p4"] and result["missed"] == 0
    assert "Check p4" in report([page(4, "test", 1, "full", "full")])


@pytest.mark.parametrize("change", [{"count": None}, {"count": -1}, {"count": True}, {"count": "2"}, {"group": "x"}])
def test_unfinished_labels_are_refused(change):
    with pytest.raises(ValueError, match="p1"):
        score([{**page(1, "test", 1, "full"), **change}])


def test_missing_verdict_is_refused():
    with pytest.raises(ValueError, match="p1"):
        score([page(1, "test", 1, None)])


def test_report_says_when_counts_were_changed_after_seeing_the_boxes():
    pages = [{**page(1, "test", 1, "full"), "count_changed": True}, page(2, "test", 0)]
    assert "Counts changed after the boxes were shown: 1" in report(pages)


def test_report_says_the_boxes_were_judged_by_eye():
    text = report([page(1, "test", 2, "full")])
    assert "by eye" in text and "1 of 2" in text and "Missed: 1" in text


def test_the_page_holds_no_box_and_no_answer():
    html = label_page_html({"d-p007": Image.new("RGB", (100, 100), "white")})
    data = html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    assert set(json.loads(data)) == {"run", "pages", "pictures"} and set(json.loads(data)["pages"][0]) == {"page", "pick"}
    assert "data:image/jpeg;base64," in html and "http" not in html.split("<body>")[1].split("base64")[0]
