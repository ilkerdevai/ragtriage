from ragtriage.bm25 import BM25


def test_exact_term_ranks_first():
    docs = ["general error handling", "ACM-4291 storage quota reached", "token expired error"]
    bm25 = BM25(docs)
    assert bm25.rank_of("what does ACM-4291 mean", 1) == 1


def test_unmatched_document_ranks_after_matches():
    docs = ["workspace billing", "workspace members", "data centers relocation"]
    bm25 = BM25(docs)
    assert bm25.rank_of("move my workspace", 2) == 3


def test_empty_index():
    assert BM25([]).scores("anything") == []
