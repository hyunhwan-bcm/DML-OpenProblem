To resume exactly, save the parameters, both Adam moments and the step counter. The step drives both the bias correction and the choice of data. Forgetting the moments gives a visible jump in the loss after a restart.

With padding or masking, micro-batches hold different numbers of tokens. Averaging their mean losses gives too much weight to the small ones. Sum the losses and gradients, then divide once by the total token count.

`np.savez(path)` adds `.npz` to the name if it is missing. Passing an open file avoids that.
