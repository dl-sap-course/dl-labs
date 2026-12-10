# Shipped checkpoints

Small trained models that a lab starts from, named by what they hold, so that nobody has to train in class. Each was produced by the command shown, with seed 0, on the reference laptop (two CPU threads, or its RTX 4060 where "GPU" is stated).

| File | Lab | Size | Command | Date | What it should reproduce |
|---|---|---|---|---|---|
| `digit_classifier.pt` | "Gradients beyond training", "From a score to a diffusion model" (module M3), "The optimiser chooses the solution" (module M7) | 0.1 MB | `python -m dllabs.labs.gradients.train_classifier --save checkpoints/digit_classifier.pt` (10 s) | 2026-10-10 | 96.1% on 2,000 test digits |
| `ibp_classifier.pt` | "Gradients beyond training" | 0.1 MB | `python -m dllabs.labs.gradients.train_ibp --seed 0 --device cpu --save checkpoints/ibp_classifier.pt` (CPU, two threads, 331 s) | 2026-10-14 | module M9: the classifier trained with the interval bound at budget 0.1; on 1,000 test digits clean 96.5%, ten-step attack at 0.1 91.7%, certified at 0.1 87.5% |
