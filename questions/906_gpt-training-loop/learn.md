Warmup keeps the first Adam steps small while its moment estimates are still noisy. Cosine decay then lowers the rate smoothly. Clipping by the **global** norm keeps the gradient direction.

AdamW applies weight decay directly to the weights instead of adding it to the gradient, where Adam would rescale it. Biases and gains (1-D arrays) are usually left out.

When reproducing a run, off-by-one steps in the schedule or the bias correction are the usual suspects.
