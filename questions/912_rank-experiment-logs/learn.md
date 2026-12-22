Real sweep logs contain truncated lines, restarts, crashes and diverged runs. The rules decide the outcome: scoring a diverged run by its best early loss, or counting a crashed one, can put an unstable config first.

Running several seeds matters because the difference between configs is often smaller than the spread between seeds. Compare the gap in `mean` with `std` before trusting the order.

Python's `json` reads `NaN` and `Infinity` although they are not valid JSON.
