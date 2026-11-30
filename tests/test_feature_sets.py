"""Unit tests for context-dependent feature selection.

These tests use the unmodified full feature representation, never trimmed NPZ.
"""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from mars.model.feature_sets import (
    FEATURE_SET_NAMES,
    expected_full_features,
    get_feature_layout,
    get_feature_slice,
    selected_feature_count,
    select_features,
)


@pytest.mark.parametrize(
    "context,full,qv_stats,qv_compact,cov_coskew",
    [
        (5, 3421, 374, 253, 242),
        (7, 6345, 690, 465, 450),
        (10, 12411, 1344, 903, 882),
        (15, 27001, 2914, 1953, 1922),
        (20, 47191, 5084, 3403, 3362),
    ],
)
def test_feature_widths(context, full, qv_stats, qv_compact, cov_coskew):
    assert expected_full_features(context) == full
    assert selected_feature_count("full", context) == full
    assert selected_feature_count("qv-stats", context) == qv_stats
    assert selected_feature_count("qv-cov-coskew", context) == qv_compact
    assert selected_feature_count("cov-coskew", context) == cov_coskew


@pytest.mark.parametrize("context", [5, 7, 10, 15, 20])
def test_layout_is_contiguous_and_complete(context):
    layout = get_feature_layout(context)
    assert set(layout) == {
        "qv", "covariance", "coskewness", "cokurtosis", "joint_error", "seqcontext"
    }
    previous = 0
    for sl in layout.values():
        assert sl.start == previous
        assert sl.stop > sl.start
        previous = sl.stop
    assert previous == expected_full_features(context)
    assert set(FEATURE_SET_NAMES) == {
        "full", "qv-stats", "qv-cov-coskew", "cov-coskew"
    }


def test_selection_preserves_correct_original_columns_dense_and_csr():
    original = np.arange(12411, dtype=np.float32)[None, :]
    for name, sl in (
        ("full", slice(0, 12411)),
        ("qv-stats", slice(0, 1344)),
        ("qv-cov-coskew", slice(0, 903)),
        ("cov-coskew", slice(21, 903)),
    ):
        assert get_feature_slice(name, 10) == sl
        np.testing.assert_array_equal(select_features(original, name, 10), original[:, sl])
        sparse_selected = select_features(csr_matrix(original), name, 10)
        assert isinstance(sparse_selected, csr_matrix)
        np.testing.assert_array_equal(sparse_selected.toarray(), original[:, sl])


@pytest.mark.parametrize("context", [5, 10, 15])
def test_selection_rejects_wrong_context_or_pretrimmed_input(context):
    full = expected_full_features(context)
    original = np.zeros((2, full), dtype=np.float32)
    with pytest.raises(ValueError, match="Expected complete MARS NPZ"):
        select_features(original[:, :-1], "qv-cov-coskew", context)
    with pytest.raises(ValueError, match="Expected complete MARS NPZ"):
        select_features(original, "qv-cov-coskew", context + 1)


@pytest.mark.parametrize("invalid", [-1, 1.2, "10"])
def test_invalid_context_rejected(invalid):
    with pytest.raises(ValueError):
        get_feature_layout(invalid)


def test_unknown_feature_set_rejected():
    with pytest.raises(ValueError, match="Unknown feature set"):
        get_feature_slice("not-a-feature-set", 10)
