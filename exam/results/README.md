`our_merges.json`: one entry per public adapter, up to three matrices each (query, value and the last feed-forward matrix of the middle layer).

- `r` rank, `shape` rows and columns, `moved` share of weights that differ from the original after the merge, `c` moved weights per unknown
- `kept` share of the change that the merged file shows, `wrong0` error of the merged file
- `wrong` error after restoring, `back` share of the change after restoring, `error` what the program itself says about its error, `k` number of directions it found

Two names are given as the SHA-256 of the name (`author/name`), so that they can be checked without being printed here.

This says nothing about how good the adapters are, only what an ordinary bf16 merge does to them. The table for files published by others follows when that part is finished.
