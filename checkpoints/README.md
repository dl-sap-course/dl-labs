# Shipped checkpoints

Small trained models that a lab starts from, named by what they hold, so that nobody has to train in class. Each was produced by the command shown, with seed 0, on the reference laptop (two CPU threads, or its RTX 4060 where "GPU" is stated).

| File | Lab | Size | Command | Date | What it should reproduce |
|---|---|---|---|---|---|
| `think_recipe_short.pt` | "Inductive bias with a single example" | 0.3 MB | `python -m dllabs.labs.thinking.train --train-steps 2000 --save checkpoints/think_recipe_short.pt` (GPU, about 60 s) | 2026-10-10 | 64 bits: 12% with 30 steps, 82% with 45, 1% with 100 |
| `think_recipe_long.pt` | "Inductive bias with a single example" | 0.3 MB | the same with `--train-steps 10500 --seed 1` (GPU, 310 s) | 2026-10-10 | 64 bits: 7% with 30 steps, 100% with 45, 100, 200 and 300 |
| `think_recipe_long_other_seed.pt` | "Inductive bias with a single example" | 0.3 MB | the same with `--seed 0` | 2026-10-10 | 64 bits: 100% with 45 steps, 19% with 100, 0% with 300. Shipped to show that stability over many steps depends on the seed |
| `think_plain_loss.pt` | "Inductive bias with a single example" | 0.3 MB | `python -m dllabs.labs.thinking.train --train-steps 2000 --no-progressive --save ...` (GPU) | 2026-10-10 | 64 bits: 0% with 30 steps, 10% with 45 |
| `think_untied.pt` | "Inductive bias with a single example" | 2.1 MB | `python -m dllabs.labs.thinking.train --untied --length 16 --think-steps 20 --width 64 --train-steps 300 --device cpu --save ...` | 2026-10-10 | 100% at 16 bits, 12% at 24, 0% at 32 |
| `digit_classifier.pt` | "Gradients beyond training", "From a score to a diffusion model" (module M3), "The optimiser chooses the solution" (module M7) | 0.1 MB | `python -m dllabs.labs.gradients.train_classifier --save checkpoints/digit_classifier.pt` (10 s) | 2026-10-10 | 96.1% on 2,000 test digits |
| `ibp_classifier.pt` | "Gradients beyond training" | 0.1 MB | `python -m dllabs.labs.gradients.train_ibp --seed 0 --device cpu --save checkpoints/ibp_classifier.pt` (CPU, two threads, 331 s) | 2026-10-14 | module M9: the classifier trained with the interval bound at budget 0.1; on 1,000 test digits clean 96.5%, ten-step attack at 0.1 91.7%, certified at 0.1 87.5% |
| `grow_grown.pt` | "Inductive bias with a single example" | 0.03 MB | `python -m dllabs.labs.parameterisation.grow --rule grown --train --save checkpoints/grow_grown.pt` (CPU, about 3 min) | 2026-10-10 | error 0.006 after 40 ticks, 0.24 after 200; no repair after damage |
| `grow_persistent.pt` | "Inductive bias with a single example" | 0.03 MB | `python -m dllabs.labs.parameterisation.grow --rule persistent --train --save checkpoints/grow_persistent.pt` (CPU, about 9 min) | 2026-10-10 | error 0.001 after 40 ticks, 0.004 after 200; erased half regrows (0.047 to 0.002) |
