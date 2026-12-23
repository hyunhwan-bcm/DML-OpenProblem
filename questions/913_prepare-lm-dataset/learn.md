Splitting by a hash of the content keeps every document in the same split when the dataset grows, so validation text never leaks into training. Deduplicating first matters for the same reason. Python's built-in `hash()` changes between processes for strings, so use `hashlib`.

Consecutive rows share one token: the last target of a row is the first input of the next. No target is lost. Masking the position after `eos` avoids training the model to guess the start of an unrelated document.
