import torch


def _binary_rows(keys, rows, query):
    n = keys.numel()
    left = torch.zeros_like(query)
    right = torch.full_like(query, n)
    for _ in range((n - 1).bit_length()):
        mid = (left + right) // 2
        less = keys[mid] < query
        left = torch.where(less, mid + 1, left)
        right = torch.where(less, right, mid)
    index = left.clamp_max(n - 1)
    return torch.where(keys[index] == query, rows[index], torch.zeros_like(query))


def _searchsorted_rows(keys, rows, query):
    index = torch.searchsorted(keys, query.clamp_min(0)).clamp_max(keys.numel() - 1)
    return torch.where(keys[index] == query, rows[index], torch.zeros_like(query))


def ngram_last(ngram, tail, bounds, token, boundary, backend="searchsorted"):
    vocab = ngram.V
    current = token[:, 0]
    previous = tail[:, 1]
    previous2 = tail[:, 0]
    none = torch.full_like(current, -1)
    bigram_query = torch.where(~boundary[:, 0], previous * vocab + current, none)
    trigram_ok = ~(boundary[:, 0] | bounds[:, 1])
    trigram_query = torch.where(
        trigram_ok, (previous2 * vocab + previous) * vocab + current, none
    )
    lookup = _searchsorted_rows if backend == "searchsorted" else _binary_rows
    if backend not in ("searchsorted", "binary"):
        raise ValueError(f"unknown N-gram backend: {backend}")
    bigram = lookup(ngram.bigram_keys, ngram.bigram_rows, bigram_query)
    trigram = lookup(ngram.trigram_keys, ngram.trigram_rows, trigram_query)
    return torch.where(trigram != ngram.oov, trigram, bigram)[:, None]
