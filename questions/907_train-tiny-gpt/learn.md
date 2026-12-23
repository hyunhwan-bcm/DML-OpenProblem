This combines the tokenizer, model, gradients, optimizer and generation. The text is highly repetitive, so a very small model can memorize it. A loss near zero and a sensible continuation show that all the parts fit together.

If the loss falls but the generated text is wrong, look at generation: the context window, the positions, and which logits are used. If the loss stays near `ln(V)`, look at the targets and gradients.
