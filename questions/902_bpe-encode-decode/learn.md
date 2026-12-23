Encoding must apply the merges in the order they were learned, because later merges are built from the ids of earlier ones. Decoding expands each id to its bytes and joins the bytes **before** decoding UTF-8, since one character can be split over several tokens.

A cut-off character cannot be decoded, so `errors="replace"` gives U+FFFD instead of an exception. This happens in practice when streaming output token by token.
