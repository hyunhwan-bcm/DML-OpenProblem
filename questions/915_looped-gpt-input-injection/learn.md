If a block is looped many times, the state can drift away from the prompt. Mixing the prelude output back in at every loop keeps the input available.

When the loop is a contraction, the state settles at a fixed point that depends on the input but not on the starting state. The relative change between loops then tells you when more loops stop helping, so easy inputs use less compute.

**Pitfalls**
- Take the maximum over positions, not the mean: one unfinished token is enough to continue.
- Keep the state of the loop that met the tolerance.
- A small change between loops does not prove that the answer is right, only that it has stopped moving.
