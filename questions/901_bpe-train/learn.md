Byte-pair encoding builds a vocabulary by repeatedly fusing the most frequent adjacent pair. Working on UTF-8 bytes means any text can be encoded without an unknown token.

**Pitfalls**
- Ties are common, so the tie-break has to be fixed or two correct trainers learn different vocabularies.
- Counting uses overlapping pairs, while replacing does not overlap: `aaa` holds two pairs but allows one merge.
- This version recounts everything at each merge, which costs O(length x merges). Production tokenizers update the counts incrementally.
