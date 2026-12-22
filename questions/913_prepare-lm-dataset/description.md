Implement `prepare_dataset(docs, encode, eos, block_size, val_fraction)`, which turns raw documents into training arrays.

1. Clean each document: replace every run of whitespace with one space and strip the ends (like `" ".join(doc.split())`). Drop empty documents and exact duplicates of an earlier cleaned document.
2. Assign each cleaned document to a split by its content, so the split never changes when documents are added or reordered: `h = int(sha256(doc as UTF-8).hexdigest(), 16) % 1000`; it goes to `val` if `h < round(val_fraction * 1000)`, otherwise to `train`.
3. For each split, concatenate `encode(doc) + [eos]` over its documents in order.
4. Cut each stream into rows: row r has `x = stream[r*block_size : (r+1)*block_size]` and `y` = the same window shifted by one. Keep only rows where both are complete.
5. `mask` is 0 where `x == eos` (the next token belongs to an unrelated document) and 1 elsewhere.

Return `{"train": {"x", "y", "mask"}, "val": {"x", "y", "mask"}}` as int64 arrays of shape (rows, block_size); with no rows the shape is (0, block_size).