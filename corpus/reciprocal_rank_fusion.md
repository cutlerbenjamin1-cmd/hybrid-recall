# Reciprocal Rank Fusion

Reciprocal Rank Fusion, or RRF, is a simple and robust method for combining
several ranked result lists into a single ranking. It is widely used in hybrid
search to merge lexical results from a keyword index with semantic results from
a vector search.

For each document, RRF sums a score computed from its rank in each list. The
contribution from a list is one divided by a constant k plus the rank, so
documents that appear near the top of multiple lists accumulate the highest
combined score. A typical value of the constant k is sixty.

The strength of RRF is that it needs no score calibration between the different
retrievers. It only uses the ordering of results, so it can fuse a BM25 keyword
ranking and a cosine-similarity vector ranking without normalizing their scores.
