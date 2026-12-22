A looped (recurrent-depth) transformer applies the same blocks several times. It gets more computation per token without more parameters; the Universal Transformer is an early example. With one loop it is an ordinary GPT.

Looping over the list of blocks (`1 2 1 2`) is different from repeating each block (`1 1 2 2`). Tying the output weights to `wte` saves V x C parameters.
