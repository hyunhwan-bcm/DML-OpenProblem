Implement `bpe_train(text, num_merges)`, which learns byte-pair-encoding merges and returns them as a list of `(id, id)` tuples in the order they were learned.

Start from the UTF-8 bytes of the text (ids 0-255). Repeat up to `num_merges` times:

1. Count every adjacent pair of ids. Overlapping pairs all count, so `[97, 97, 97]` contains the pair (97, 97) twice.
2. Pick the pair with the highest count. Break ties by the smallest pair in tuple order (first id, then second id).
3. Stop early if there is no pair or the highest count is below 2.
4. The k-th merge (from 0) creates id 256 + k. Replace the pair from left to right without overlap, so `[97, 97, 97]` becomes `[256, 97]`.

The text is not split into words first.
