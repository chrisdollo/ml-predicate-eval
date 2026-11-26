import pytest

from src.metrics import prf1


def test_perfect_match():
    assert prf1({1, 2, 3}, {1, 2, 3}) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_partial_overlap():
    # returned 4, of which 2 are right; 3 true rows, of which 2 were found
    m = prf1({1, 2, 8, 9}, {1, 2, 3})
    assert m["precision"] == pytest.approx(2 / 4)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 * (1 / 2) * (2 / 3) / (1 / 2 + 2 / 3))


def test_no_overlap():
    assert prf1({7, 8}, {1, 2}) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_returned_nothing():
    m = prf1(set(), {1, 2})
    assert (m["precision"], m["recall"], m["f1"]) == (1.0, 0.0, 0.0)


def test_both_empty():
    assert prf1(set(), set()) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_matches_sklearn():
    from sklearn.metrics import precision_recall_fscore_support

    n = 20
    returned, truth = {1, 4, 5, 9, 12, 15}, {1, 2, 4, 9, 10, 15, 19}
    y_pred = [int(i in returned) for i in range(n)]
    y_true = [int(i in truth) for i in range(n)]
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary")
    m = prf1(returned, truth)
    assert (m["precision"], m["recall"], m["f1"]) == pytest.approx((p, r, f))
