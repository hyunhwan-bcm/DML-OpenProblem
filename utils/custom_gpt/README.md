# Custom GPT, training and tuning problems (901-915)

Deterministic, NumPy-only problems on building, training, tuning and running a small GPT.

| ID | Problem | Level |
|---|---|---|
| 901 | Train a byte-level BPE tokenizer | medium |
| 902 | BPE encode and decode | medium |
| 903 | GPT transformer block | medium |
| 904 | Looped GPT forward pass | hard |
| 905 | Looped GPT loss and gradients | hard |
| 906 | Training loop: AdamW, warmup, cosine, clipping | hard |
| 907 | Train a tiny looped GPT end to end | hard |
| 908 | Hyperparameter tuning with successive halving | medium |
| 909 | Inference with KV cache and sampling | hard |
| 910 | Fix a broken training script | hard |
| 911 | Gradient accumulation and exact resume | medium |
| 912 | Pick the best config from messy logs | medium |
| 913 | Prepare a language-model dataset | medium |
| 914 | Looped GPT with learned early exit (Ouro style) | hard |
| 915 | Looped GPT with input injection (Huginn style) | hard |

"Looped" means that the list of blocks is applied `n_loops` times with shared weights. `n_loops=1` is an ordinary GPT. 904 is the basic version. 914 and 915 follow two published designs, [Ouro](https://arxiv.org/abs/2510.25741) and [Huginn](https://github.com/seal-rg/recurrent-pretraining), with a simpler block; no code was copied.

## Why the tests are deterministic

- No random numbers. Weights come from a fixed `sin` formula, and sampling receives its random numbers as arguments.
- Every tie-break is specified (BPE pairs, argmax, sorting, equal losses).
- Batches are chosen by a formula, and data is split by SHA-256.
- Results are rounded, and the grader allows a difference of 0.001 (absolute or relative).

## Files

The question folders are generated: edit the files here, then run `gen.py`.

- `gen.py` (901-908), `practical.py` (909-913), `looped.py` (914-915), `learn.py` (explanations)
- `grade.py`: the output comparison used by the checks
- `verify.py`: references must pass, and deliberately broken solutions must fail
- `torchcheck.py`: compares 904-906, 914 and 915 with PyTorch autograd and `torch.optim.AdamW`

```bash
cd utils/custom_gpt
uv run --no-project --with numpy==1.26.4 --python 3.11 python gen.py
uv run --no-project --with numpy python verify.py
uv run --no-project --with numpy --with torch python torchcheck.py
```

## Blind testing

The tests in `questions/` are public, so they cannot show that a model has not seen them. For a blind score:

1. `python -c "import secrets; print(secrets.token_hex(32))" > SEED`. Keep the seed and the generated tests out of git.
2. `python privgen.py --seed-file SEED --out DIR` makes new tests for the same 15 descriptions. Use one seed for all models you compare.
3. Grade with `sealed.py` (needs Docker). Each test runs in its own container that receives only the test input. The expected output stays on the host, where the comparison is done.

Use the first submission as the score. After a failure, tell the model only that it failed.

What this does not cover: a model may know the public descriptions and solutions. New inputs stop memorized answers, not memorized code.

CI (`custom-gpt.yml`) uses throwaway seeds, so it never needs a private seed. `privcheck.py` checks the generator, `sealcheck.py` runs cheating solutions against the grader.
