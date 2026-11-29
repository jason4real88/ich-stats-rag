"""Unit tests that run offline (no PDFs, embedding model, or API key needed)."""

import pytest

from ichrag.ingest import chunk_pages, clean_page_text
from ichrag.metrics import bootstrap_ci, hit_at_k, is_relevant, paired_bootstrap_diff, reciprocal_rank
from ichrag.retrieve import reciprocal_rank_fusion, tokenize


def test_chunks_track_pages_and_overlap():
    pages = [" ".join(f"a{i}" for i in range(10)), " ".join(f"b{i}" for i in range(10))]
    chunks = chunk_pages("doc", pages, words=8, overlap=3)
    assert chunks[0].page_start == 1 and chunks[0].page_end == 1
    assert any(c.page_start == 1 and c.page_end == 2 for c in chunks), "a chunk should span the page break"
    # consecutive chunks share `overlap` words
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-3:] == second[:3]
    # every word appears in some chunk
    covered = {w for c in chunks for w in c.text.split()}
    assert covered == set(pages[0].split()) | set(pages[1].split())


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        chunk_pages("doc", ["x y z"], words=3, overlap=3)


def test_clean_page_text_rejoins_hyphenated_words():
    assert clean_page_text("random-\nisation  of\n\n subjects") == "randomisation of\nsubjects"


def test_tokenize_drops_stopwords_and_case():
    assert tokenize("What is THE Non-Inferiority margin?") == ["non", "inferiority", "margin"]


def test_rrf_rewards_items_ranked_high_in_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert [item for item, _ in fused][:2] in (["a", "b"], ["b", "a"])
    assert fused[-1][0] in {"c", "d"}


def test_relevance_requires_doc_and_page_overlap():
    assert is_relevant("d1", 4, 6, "d1", [5])
    assert not is_relevant("d1", 4, 6, "d1", [7])
    assert not is_relevant("d2", 4, 6, "d1", [5])


def test_hit_and_reciprocal_rank():
    rel = [False, False, True, False]
    assert hit_at_k(rel, 2) == 0.0 and hit_at_k(rel, 3) == 1.0
    assert reciprocal_rank(rel) == pytest.approx(1 / 3)
    assert reciprocal_rank([False, False]) == 0.0


def test_bootstrap_ci_brackets_mean():
    vals = [1.0] * 30 + [0.0] * 10
    lo, hi = bootstrap_ci(vals, seed=1)
    assert lo < 0.75 < hi
    mean, dlo, dhi = paired_bootstrap_diff(vals, vals, seed=1)
    assert mean == 0.0 and dlo == 0.0 and dhi == 0.0
