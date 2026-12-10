# Differentiate the program

In the rest of the course the program being trained is a network. In this lab it is usually a simulator, a renderer or a synthesiser: a program that turns its parameters (a launch velocity, a set of 2D Gaussians, a density) into something you can observe. If every step of the program is differentiable, the parameters can be recovered from an observation by gradient descent through the program. Recovering causes from observed effects is an [inverse problem](theory/differentiable.md#inverse-problems), and writing programs so that they can be differentiated end to end is [differentiable programming](theory/differentiable.md#differentiable-programming). It is how scenes are rebuilt from photographs and how physical constants are estimated from recordings. The lab asks what must be true of a program for gradient descent through it to work: every program here can be differentiated, and not every gradient is useful.

![In each part, the unknown parameters, the program and what its output is compared with: Part 1, the launch velocity or gravity and drag, a simulator of 200 steps, where the ball is; Part 2, 50 Gaussians, a renderer that adds them, a picture; Part 3, the density inside a slice, X-rays that sum along rays, a few projections; Part 4, a network u(t), the law u'' + w^2 u, zero everywhere. The gradient of the mismatch goes back through every step of the program to the parameters](theory/figures/differentiable-map.svg)

Background and the standard names of everything used here are in the [theory note](theory/differentiable.md) (the *Theory* button on the page).

All commands start with `python -m dllabs.labs.differentiable.`


**If the session is 2 hours:** Warm-up (8 min), Part 1 (43), Part 2 (25), Part 3 (20), closing check (10). **Leave for later or for home:** Part 4 (a network trained on a physical law), the coding challenge, the run of Part 1 with twice the iterations, the derivation and the modules (a synthesiser you can hear, a drawing you can open). The handout below is longer than one session on purpose.

**If you come to this lab after the session's first lab (about 30 min):** the warm-up's third question (the sketch); Part 1 from the page *Add a floor* to the page *Put the bounce where it happens*; the first run of module M5 (the gradient through chaos); derivation steps 3 and 4 in place of the closing check. At home: Part 3 first (it asks again which of many fitting answers you get), then Parts 2 and 4.
## Warm-up (8 min)

### On paper

<!-- block: by-hand id=warmup fields="v_x; v_y; how far the end point moves (question 2)" -->
A ball is thrown from the origin with velocity `(v_x, v_y)`. Without air, after a time `T` it is at `x = v_x T`, `y = v_y T - g T^2 / 2`, with `y` pointing up and `g = 9.81`.

1. Which launch velocity puts the ball at `(6, 2)` after 2 seconds?
2. If `v_x` is increased by 0.1, by how much does the end point move? Write the derivative of the end point with respect to the launch velocity.
3. Now a floor is added, and the ball bounces. Sketch the height of the ball after 2 seconds as a function of `v_y`. Is it still a straight line?

### Try a few throws

<!-- block: explore widget=throw after=warmup -->
Try a few throws. Can you hit the target? Does the end point move as you computed?

## Part 1. Run the simulator backwards (43 min)

### The simulator

<!-- block: editor file=src/dllabs/inverse/physics.py -->
`dllabs/inverse/physics.py` is a simulator with air drag: `simulate` takes 200 time steps of 0.01 s, each an [Euler step](theory/differentiable.md#simulators-and-the-euler-method) that updates the velocity from the forces and then the position from the velocity. Read it: it is about fifteen lines, and none of them is a network.

![The simulation unrolled: a state, one step, the next state, and so on to the last state and the loss; the constants g and c enter every step; backward, one Jacobian per step, multiplied from the end](theory/figures/differentiable-unrolled.svg)

The figure is the program seen as a chain: the state `s` (position and velocity) passes through the same step 200 times, and the gradient goes back through all of them, as through the layers of a deep network.

### Find the launch velocity

<!-- block: predict-run -->
**Find the launch velocity.** We want the ball to be at `(6, 2)` after 2 seconds. Gradient descent starts from the launch velocity `(3, 3)`, runs the simulator, measures how far the ball ends from the target (the miss distance), and uses the gradient of that distance, [backpropagated through all 200 steps](theory/differentiable.md#backpropagation-through-an-unrolled-simulation), to correct the velocity. The run prints the velocity it found and by how much it still misses; a miss under 0.05 counts as reaching the target.

- **Predict:** gradient descent starts from the launch velocity `(3, 3)` and wants the ball at `(6, 2)` after 2 seconds. The gradient has to pass through 200 steps. Will it get there? <!-- predict: choice options="reaches the target; gets closer but stops short; does not get closer" -->
- **Run:** `throw --find velocity`
- **Look at:** the velocity found. Is it your warm-up answer? If not, what does the simulator have that your formula did not?

### Find the physics instead

<!-- block: predict-run -->
The unknown does not have to be an input. Here one flight was recorded, with measurement noise, and the launch velocity is known. The unknowns are two parameters of the simulator: the gravitational acceleration `g` and the drag coefficient `c`. The run prints the values it recovers next to the true ones.

- **Predict:** how close will the recovered `g` and `c` be to the true ones? <!-- predict: choice options="exact; close, within the noise; far off" -->
- **Run:** `throw --find physics`
- **Look at:** how close the two constants are, and the remaining mismatch next to the mismatch the measurement noise alone would give, which the run prints beside it.

### Code it: a wind

<!-- block: implement id=my_wind file=my_lab/my_wind.py -->
**Add a force yourself (18 min).** The ball of the previous page flew in still air. Now it flies in a wind, and the wind is the unknown. Drag acts on the velocity of the ball relative to the air: with the air moving at velocity `w`, the acceleration is `g (0, -1) - c (v - w) |v - w|`, where `v` is the ball's velocity. In `my_lab/my_wind.py`, write one step of the simulator with wind, `step(position, velocity, wind, drag, dt)`, which returns the new position and the new velocity. The first run of the checker writes a starter there: one step of `simulate`, which knows nothing of the wind. The checker throws the ball of the previous page with your step and checks three things. With no wind, the flight must be `simulate`'s. The end point must have a gradient with respect to the wind. And gradient descent through your 200 steps must find, within 0.2, the wind of a recorded flight that it was not told. Every line must stay a tensor operation: a number taken out of a tensor (`float(...)`, `.item()`, a NumPy array) carries no gradient.

- **Predict:** with no drag (`c = 0`), what will the gradient of where the ball ends with respect to the wind be? <!-- predict: choice options="zero; small but not zero; about as large as with drag" -->
- **Run:** `python -m dllabs.tools.check_wind my_lab/my_wind.py`, on the starter, then with your step.
- **Look at:** the last line, the gradient with no drag.

<!-- block: discuss id=my_wind_why after=runs -->
**Questions:** why is the gradient with no drag what it is? What does that say about finding the wind from the flight of a ball so heavy that drag is negligible? The starter fails the second check: what is the difference between a gradient that is zero and no gradient at all? Someone writes the wind as one more acceleration, `+ wind`, and passes the first two checks: why does the third fail?

### Add a floor

<!-- block: grid id=floor each choices="all 20; most; a few; none" -->
The same task twice, each from 20 different [initialisations](theory/differentiable.md#non-convex-losses-and-multiple-initialisations) (starting guesses for the launch velocity, drawn between `(3, 3)` and `(7, 7)`): first as before, then with a floor on which the ball bounces. At each bounce the vertical velocity is reversed and multiplied by `e = 0.7`, the [coefficient of restitution](theory/differentiable.md#bounces-and-the-coefficient-of-restitution) set by `--bounce`. Each run prints how many of the 20 initialisations end within 0.05 of the target, and draws `landscape.png`: the miss distance as a function of the vertical launch velocity `vy`, with `vx` fixed at 4.2. For each row, say how many of the 20 will reach the target, then run it.

| Twenty initialisations | How many reach the target? | What happened |
|---|---|---|
| No floor | | |
| A floor on which the ball bounces | | |

- **Run:** `throw --find velocity --starts 20`
- **Run:** `throw --find velocity --bounce 0.7 --starts 20`
- **Look at:** the pictures `landscape.png` side by side, and the launch velocities at which the initialisations ended. The run also prints the number of local minima (valleys) of the curve; do not rely on it, because it depends on how finely the curve is sampled.

More iterations do not change the result: with twice as many (`throw --find velocity --bounce 0.7 --starts 20 --iterations 600`) it is no better. Try it at home.

### Can you trust the gradient?

<!-- block: predict-run -->
Take one throw with a bounce, launch velocity `(4.2, 7)`.

![A ball falling onto the floor, simulated with time steps: the step that ends below the floor is mirrored above it and the vertical speed reversed and kept at 70%; the moment the ball really reaches the floor lies inside that step](theory/figures/differentiable-bounce-step.svg)

The figure shows what `simulate` does at the floor, with steps ten times longer than the real ones so that they can be seen. For this throw the run also prints two slopes of the miss distance with respect to `vy`: the one given by the gradient, and a [finite-difference estimate](theory/differentiable.md#finite-differences-and-automatic-differentiation) from two more simulations, with `vy` 0.2 higher and 0.2 lower, `(miss(vy + 0.2) - miss(vy - 0.2)) / 0.4`. The second is the slope of the curve in `landscape.png`.

- **Predict:** thrown at `(4.2, 7)`, the ball bounces once and ends below the target. Thrown a little harder upwards, will it miss by more or by less? Will the gradient say the same? <!-- predict: choice options="both say more; both say less; the curve says less, the gradient says more; the curve says more, the gradient says less" -->
- **Run:** `throw --find velocity --bounce 0.7 --slope-at 7`
- **Look at:** the two signs. Which way does gradient descent move `vy` with this gradient?

### Inside one step

<!-- block: explore widget=bounce_teeth after=runs -->
The same simulator, computed in the page: the miss distance against `vy`, at three zooms. The vermillion line is the tangent with the gradient's slope at the `vy` you choose; the green points are the two extra simulations of the finite difference.

<!-- block: discuss id=teeth after=runs -->
**Question:** zoom in twice. What does the curve look like at the finest zoom, and which of the two slopes is the slope of what you see there? What does `landscape.png`, sampled every 0.05, miss?

### Put the bounce where it happens

<!-- block: grid id=impact each after=teeth -->
The simulator reflects the ball at the end of the time step in which it went through the floor. Its derivative therefore treats the step of the bounce as fixed, although a change of `vy` moves the moment of impact. `simulate_with_impact_time`, in the same file, computes the moment of impact from the state and cuts that step in two there, so the moment of impact becomes a differentiable function of the launch velocity. The same 20 initialisations again, with the same comparison.

| The bounce at the moment of impact | Your prediction | What happened |
|---|---|---|
| Do the two signs at `(4.2, 7)` agree now? How many of the 20 initialisations reach the target? | | |

- **Run:** `throw --find velocity --bounce 0.7 --impact inside --starts 20 --slope-at 7`
- **Look at:** the two signs, then how many initialisations reach the target, then `landscape.png`.

<!-- block: discuss id=bounce after=runs -->
- **Questions:** every single operation of the bouncing simulator is still [differentiable almost everywhere](theory/differentiable.md#differentiable-almost-everywhere). What went wrong with the floor? Which part of it did the second simulator repair, and what is left? Twice the iterations did not help: why not?

## Part 2. A picture made of 2D Gaussians (25 min)

### One Gaussian

<!-- block: explore widget=gaussian_blob -->
A picture is represented by [2D Gaussians](theory/differentiable.md#differentiable-rendering-with-2d-gaussians) (soft elliptical blobs). Each has a centre, two widths (its standard deviations along its own axes), an angle and a brightness: 6 parameters. The renderer adds them up (`Blobs` in `dllabs/inverse/render.py`). This is a two-dimensional version of [3D Gaussian splatting](theory/differentiable.md#gaussian-splatting-and-radiance-fields) (Kerbl et al., 2023), which rebuilds scenes from photographs. There the Gaussians live in space, are projected onto the image and hide one another, and Gaussians are added and removed while fitting; none of that is here. The target picture has 64 x 64 = 4,096 pixels: a smooth wavy pattern with a bright disc with a sharp edge in the middle. Gradient descent moves, stretches, rotates and brightens randomly initialised Gaussians until the rendering matches it. The figure renders one Gaussian from its six numbers: move them and watch what each one changes.

### How many Gaussians?

<!-- block: sweep key=psnr -->
The class fits the same picture with more and more Gaussians. Each pair runs one number of Gaussians, the one the teacher gives it, and the board collects the others. Each run prints the quality of the fit as the [PSNR](theory/differentiable.md#psnr) (peak signal-to-noise ratio), `10 log10(1 / MSE)` in decibels for pixel values in [0, 1], so that 10 dB more means a mean squared error ten times smaller. It saves `picture.png`: the target, the Gaussians at initialisation, and the fitted result.

- **Predict:** how good can 50 Gaussians, 300 parameters, be? What will your number of Gaussians do with the picture?
- **Class sweep:** `splat_image --blobs N`, with N one of 5, 10, 20, 50, 100 or 200, the one the teacher gives you (200 takes about a minute).
- **On the board:** PSNR against the number of Gaussians, and against the number of parameters fitted.

### Centres that cannot move

<!-- block: predict-run -->
The same fit with 50 Gaussians whose centres are frozen at their initial positions: only the widths, the angle and the brightness may change. Comparing its PSNR with that of the free fit of 50 Gaussians, on the board, tells how much of the representation's power lies in *where* the Gaussians are.

- **Predict:** of a Gaussian's 6 parameters, which matter most? If the centres cannot move, what PSNR will the fit reach? <!-- predict: number key=psnr unit=dB -->
- **Run:** `splat_image --blobs 50 --freeze positions`

### Edit the picture

<!-- block: grid id=edits each choices="far more inside; more inside; as much outside, or more" -->
After fitting, the picture is stored as a list of Gaussians, so an edit is a change of their parameters. These three runs fit 100 Gaussians, select those whose centre lies inside the disc in the middle of the picture, and move them to the right, delete them, or enlarge them by 1.5 about the centre. Each saves `edited.png` and prints how much a pixel changed on average, inside the disc and outside it. Moving or enlarging the disc changes pixels outside it on purpose; deleting it should not. For each edit, say where a pixel will change more on average before you run it.

| Edit | Where will a pixel change more? | What happened |
|---|---|---|
| Move | | |
| Delete | | |
| Enlarge | | |

- **Run:** `edit_image --edit move`
- **Run:** `edit_image --edit delete`
- **Run:** `edit_image --edit enlarge`
- **Look at:** `edited.png` of each. Is the edit clean: did anything change that the edit did not ask for? What is left where the disc was?

### Render it finer than it was fitted

<!-- block: predict-run -->
The Gaussians were fitted to 64 x 64 pixels, but a list of Gaussians can be rendered at any resolution. This run renders them at 256 x 256 and compares with the true picture at that resolution, next to two alternatives: the 64 x 64 pixels enlarged by interpolation, and a smaller picture with about as many pixels as the Gaussians have parameters, enlarged in the same way.

- **Predict:** the Gaussians were fitted to 64 x 64 pixels. Rendered on a grid four times finer, will they be closer to the true picture than the 64 x 64 pixels, enlarged? Than a small picture that takes as much storage as the Gaussians? <!-- predict: choice options="beats both; beats only the picture of equal storage; beats only the enlarged pixels; beats neither" -->
- **Run:** `edit_image --zoom 4`
- **Look at:** the three numbers at 256 x 256, and the three enlarged pictures in `edited.png`. Which comparison is the fair one?

<!-- block: discuss id=blobs after=runs -->
- **Questions:** a picture can also be stored in the weights of a coordinate network (an implicit neural representation): a network that takes the coordinates `(x, y)` of a point and returns the brightness there, trained until it returns every pixel of the picture. How would you move the disc there? Which of the three edits would be just as easy on pixels? What did rendering finer add to the picture, and what did it not add?

## Part 3. Rebuild the inside from projections (20 min)

### Projections

A hidden cross-section is X-rayed from a few directions, as in [computed tomography](theory/differentiable.md#computed-tomography-and-the-radon-transform) (CT). Each X-ray gives a projection: a line of numbers, the density added up along each ray (`shadows` in `dllabs/inverse/render.py`). The scene itself is never observed. The unknown density is represented by a small coordinate network with Fourier features at its input: it takes the coordinates `(x, y)` of a point and returns the density there, so the whole scene is stored in its weights and can be evaluated at any point.

![A made-up cross-section and its projections from two directions: each projection adds up the density along parallel rays](theory/figures/differentiable-radon.svg)

<!-- block: by-hand id=shadows -->
**By hand.** Two squares sit at opposite corners of a larger square, top-left and bottom-right. Sketch their projections seen from above and from the side. Now move them to the other two corners. What changes in the two projections?

### Find another scene

<!-- block: explore widget=two_views after=shadows -->
Your sketch, in squares. The hidden scene is on the left; build yours on the right and compare the two projections.

<!-- block: discuss id=two_views_q after=shadows -->
**Questions:** how many different scenes did you find with the same two projections? With the third view turned on, do they still agree? A fit that matches only the given projections: which of these scenes would it return?

### How many views are enough?

<!-- block: grid id=views each choices="right; roughly right; wrong" -->
The density is fitted so that its projections match the measured ones, from 2, 4 and 16 directions spread evenly over 180 degrees. Each run prints three numbers: the mismatch (mean squared error) on the projections it was given, the mismatch on projections from 7 directions it never saw, and the PSNR of the scene itself, which we can compute only because this scene is made up. It saves `scene.png` with the hidden scene next to the one found. With 2 views the given projections will be matched almost perfectly.

| The network, fitted to | Will the scene be right? | What happened |
|---|---|---|
| 2 views | | |
| 4 views | | |
| 16 views | | |

- **Run:** `shadows --views 2`
- **Run:** `shadows --views 4`
- **Run:** `shadows --views 16`
- **Look at:** `scene.png` of each, and the three numbers.

### Change the representation

<!-- block: grid id=representation each choices="better than the network; about the same; worse than the network" -->
The same problem, with the density stored as a 64 x 64 grid of free parameters, one per grid point, read between grid points by bilinear interpolation. The projections are the same; only the representation differs.

| A grid of free parameters, fitted to | Its scene, against the network's | What happened |
|---|---|---|
| 2 views | | |
| 16 views | | |

- **Run:** `shadows --views 2 --as grid`
- **Run:** `shadows --views 16 --as grid`
- **Look at:** the scene each representation returns from 2 views. Do both match the projections? Do the scenes look alike?

### Add a regulariser

<!-- block: grid id=penalty each choices="raises it; leaves it about the same; lowers it" -->
For a grid of free parameters, every scene that matches the projections has the same loss. `--smooth 0.01` adds a [regulariser](theory/differentiable.md#ill-posed-problems-and-regularisation) to the loss: 0.01 times the average absolute difference between neighbouring grid values (a total-variation penalty). Among the scenes that match the projections, those made of flat regions now have the lowest loss.

| The grid with the regulariser, fitted to | Will the regulariser raise the scene's PSNR? | What happened |
|---|---|---|
| 16 views | | |
| 2 views | | |

- **Run:** `shadows --views 16 --as grid --smooth 0.01`
- **Run:** `shadows --views 2 --as grid --smooth 0.01`

<!-- block: discuss id=views_why after=runs -->
- **Questions:** which of the three printed numbers would tell you about the scene if you did not have it? With few views, the two representations return different scenes that both match the projections: what decides which scene each returns? (Whatever decides the answer when the data leave it open is called the representation's prior.) What did the regulariser settle that 16 views had left open, and why could it not settle it with 2?

## Part 4. Training on a physical law, without data (20 min)

### The law

A mass on a spring obeys `u'' = -w^2 u`, where `u(t)` is its position at time `t` and `w` the angular frequency. A network `u(t)` is trained with **no measurements**. The loss is how badly it violates this law at 256 random times per step (the collocation points), plus how badly it misses the initial conditions `u(0) = 1` and `u'(0) = 0`. The derivatives are those of the network with respect to its input `t`, computed by automatic differentiation. This is a [physics-informed neural network](theory/differentiable.md#physics-informed-neural-networks) (PINN; Raissi et al., 2019). For afterwards: Ben Moseley's workshop on this same oscillator (`benmoseley/harmonic-oscillator-pinn-workshop` on GitHub) goes one step further and estimates a constant of the law from noisy data.

<!-- block: by-hand id=spring -->
**By hand.** Check that `u(t) = cos(w t)` obeys the law and the initial conditions. Then check `u(t) = 0`: which of the two does it violate?

### One swing

<!-- block: predict-run -->
The mass swings once back and forth in the interval from `t = 0` to `t = 1`. The run prints the final loss (how well the law and the initial conditions are obeyed) and the error against the true motion, and saves `motion.png` with both curves. This is the case where the method works.

- **Run:** `pinn --swings 1`
- **Look at:** `motion.png`: the two curves should lie on each other.

### Six swings

<!-- block: predict-run -->
Nothing changes except the constant `w`: the mass now swings six times in the same interval. Same network, same loss, same number of steps. Watch the two printed numbers separately: the loss, and the error.

- **Predict:** the mass now swings 6 times in the same interval. The law is the same, only `w` is larger. What will the network return?
- **Run:** `pinn --swings 6`
- **Look at:** the final loss (for scale: the function that is zero everywhere has a loss of 1), then the error, then `motion.png`: where is the network right, and what does it return elsewhere?

### Inside the loss

<!-- block: explore widget=pinn_candidates after=runs -->
The loss of the run, `law + start`, computed in the page for motions you build: the true motion multiplied by an envelope that is 1 up to a time `t_0` and then falls to 0 over a width `s`. Try the three buttons, then make the fade slower and faster.

<!-- block: discuss id=pinn_fade after=runs -->
**Question:** which candidate is closest to what your six-swing run returned? Which term of the loss does it pay, and why so little?

### Two changes

<!-- block: grid id=repairs each choices="repairs it; helps partly; does not help" -->
A plain network fed the raw time `t` learns slow variations first and fast ones only late in training: this is called [spectral bias](theory/differentiable.md#spectral-bias-and-fourier-features) (the lab on parameterisation measures it on pictures). First, let the network see time through sines and cosines of `t` at many frequencies (Fourier features), so that fast variations are available at its input. Second, keep the plain network and give it twelve measured values of the true motion. Each run prints the same two numbers.

| Six swings, with | Your prediction | What happened |
|---|---|---|
| Fourier features | | |
| Twelve measurements | | |

- **Run:** `pinn --swings 6 --features fourier`
- **Run:** `pinn --swings 6 --measurements 12`

<!-- block: discuss id=pinn after=runs -->
- **Questions:** in the six-swing run, compare the loss with the error. Where was the network right, and what did it return elsewhere? Why is the loss small all the same (your by-hand answer), and which term of the loss is the only one that the wrong answer violates? Two explanations are on offer: the network learns slow variations first (spectral bias), or the initial conditions are not carried forward in time across six swings. Which one does each repair speak to, and which would the home run with `--until` test? Did a dozen measurements repair it?

### For home: is it the speed of the swing?

<!-- block: predict-run -->
`--until 0.1667` keeps the six swings as fast as they are and trains the network on the first sixth of the interval only, which holds one of them. If a fast swing were the whole difficulty, this run would fail too.

- **Run:** `pinn --swings 6 --until 0.1667`
- **Look at:** the error, and the two parts of the loss that every run prints (the law, the initial conditions), next to those of the six swings on the whole interval.

## One derivation: what does the gradient through 200 steps contain?

<!-- block: derive id=gradient -->
Work this out on paper, after the lab if you run out of time. Here you write out, for a simple case, the gradient that Part 1 computes.

One step of the simulator without drag, from step `n` to step `n + 1`: `v_(n+1) = v_n + dt a` and `p_(n+1) = p_n + dt v_(n+1)`, with a constant acceleration `a` and the time step `dt`.

1. Write the position after 2 steps and after `N` steps as a function of the launch velocity `v_0`. What is its derivative with respect to `v_0`? Compare with the warm-up.
2. With drag, the acceleration depends on the velocity. In one dimension, with `y` pointing up as in the warm-up, it is `a = -g - c v |v|`. Compute the derivative `∂v_(n+1) / ∂v_n`. Is it larger or smaller than 1?
3. The derivative of the final velocity with respect to the first is a product of 200 such factors. Lecture 12.1, *Depth through time*, and Lecture 12 notes, §3.2 (box *Why gradients vanish or explode*), say what such a product does in a recurrent network: factors below 1 make it vanish, factors above 1 make it explode. A simulator is a recurrent network whose step is the physics. For Part 1's ball, with drag `c = 0.05`, `dt = 0.01` and a speed of about 5 m/s, how far below 1 is each factor? What is the product of 200 of them (use `(1 - x)^200 ≈ e^(-200 x)`)? Has the gradient vanished? What would the step of a simulator have to do for the product to explode?
4. At a bounce, `v_(n+1) = -e v_n`, where `e` is the coefficient of restitution (`--bounce`). What is the factor there? And what happens to the *time* of the bounce when `v_0` changes?

## Closing check (10 min)

<!-- block: quiz id=closing -->
1. To find a launch velocity by gradient descent through a simulator you need: (a) a network that imitates the simulator; (b) a data set of throws; (c) the simulator written with differentiable operations; (d) the analytic solution. [Part 1]
2. With the bounce at the end of a time step, the gradient at (4.2, 7) and the slope of the curve had opposite signs because: (a) the gradient was zero after the bounce; (b) 200 steps made the gradient explode; (c) the restitution below 1 flipped the gradient; (d) the gradient treated the moment of each bounce as fixed. [Part 1]
3. A scene is fitted to 2 X-ray projections and matches them almost exactly. This shows that: (a) the scene is right; (b) the scene is one of many that have those two projections; (c) more training is needed; (d) the network is too small. [Part 3]
4. A simulator with wind is written correctly, and the drag coefficient is set to 0. The gradient of the ball's end point with respect to the wind is: (a) zero, since without drag the wind does not enter the flight; (b) large, since the wind pushes the ball all through the flight; (c) missing, since a constant cannot be differentiated; (d) the same as with drag. [Part 1]
5. 50 Gaussians whose centres cannot move fit the picture with a clearly lower PSNR than 50 free Gaussians. This says that: (a) the renderer cannot be differentiated with respect to the widths; (b) Gaussians with frozen centres need more iterations to catch up; (c) where the Gaussians sit is a valuable part of the representation; (d) the fit with frozen centres has a bug. [Part 2]

## Coding challenge: a renderer of your own (optional, about 60 min)

### Beat 50 Gaussians

<!-- block: implement id=my_renderer file=my_lab/my_renderer.py -->
In Part 2, 50 Gaussians, 300 numbers, were fitted to the picture with the sharp-edged disc. A Gaussian is one choice of primitive, the shape a renderer adds up. Write a renderer of your own, with at most 300 numbers, that fits the same picture at least 3 dB better than the 50 Gaussians. In `my_lab/my_renderer.py`, define `init(generator)`, which returns the parameters as a dictionary of tensors at their starting values, and `render(params, points)`, which returns the brightness at each point (`points` has shape `(p, 2)`, coordinates between -1 and 1). The checker fits your parameters as `splat_image` does: 500 steps of Adam with learning rate 0.02, on the mean squared error. It checks four things: one finite brightness per pixel, at most 300 numbers, a gradient that is not zero for every parameter tensor at the start, and the 3 dB. Its first run writes a starter: the 50 Gaussians of Part 2, which passes three checks and fails the last by 0 dB. It saves `picture.png`, with the target, your fit and the 50 Gaussians.

Look at the target in Part 2's `picture.png`: which part of it do Gaussians render worst? A shape with a sharp edge needs an edge that the gradient can move.

- **Predict:** you add one disc with a hard edge, `(distance < radius).float()`, whose centre and radius are parameters. Which checks will it fail? <!-- predict: choice options="only the gradient check; only the 3 dB; both; neither" -->
- **Run:** `python -m dllabs.tools.check_renderer my_lab/my_renderer.py`, on the starter, then until your renderer passes all four.
- **Look at:** `picture.png`: where do your fit and the 50 Gaussians differ from the target?

<!-- block: discuss id=my_renderer_why after=runs -->
**Questions:** which of your choices gave the decibels: the shape of the new primitive, where it starts, or both? Start it somewhere else, or smaller, and run again: which pixels give its parameters a gradient? You chose where to start after looking at the picture: what plays that part when 3D Gaussian splatting rebuilds a scene from photographs?

## Optional modules (about 25 min each)

- **M1. A synthesiser you can hear.** `melody` has a two-second recorded tune and a synthesiser that adds up six sine waves per note, at the pitch and at 2 to 6 times the pitch (the harmonics; read `harmonic_sound` in `dllabs/inverse/synth.py`). This is the idea of [differentiable digital signal processing](theory/differentiable.md#harmonics-amplitudes-and-phases) (DDSP, Engel et al., 2020). The notes are known; the timbre, the amplitude (loudness) of each harmonic at each moment, is found by gradient descent.
  - **Predict:** the harmonics of the recorded instrument have different phases from yours: each of its sine waves starts at a different point of its cycle. You cannot hear that. Can a sample-by-sample comparison? Run `melody --compare wave` and `melody --compare spectrum`, look at `sound.png`, and **listen** to `target.wav`, `start.wav` and `result.wav`.
  - Then give the synthesiser fewer harmonics (`melody --harmonics 1`) and a pitch that is slightly wrong (`melody --out-of-tune 2`, with both comparisons).
  - Finally, an unknown that does not work: `sound --learn pitch --start 100.5` and `sound --learn pitch --start 103` look for the pitch of one steady note (the true pitch is 100), starting from the given initialisation; look at `landscape.png`. Why can gradient descent find 1,200 amplitudes and not one pitch?
- **M2. A drawing you can open.** `strokes --strokes 6` redraws a digit with six straight pen strokes, and writes the result as `drawing.svg`: open it in a browser, zoom in, edit it in a drawing program. Each stroke is drawn with a soft edge, a sigmoid of the distance to the stroke whose width is set by `--softness`.
  - Then `strokes --strokes 6 --softness 0.002`, in which the strokes have nearly hard edges while they are being fitted, and `strokes --strokes 6 --sharpen`, which starts with very soft edges (0.09) and sharpens them steadily to 0.01 while fitting: a form of [continuation](theory/differentiable.md#continuation-and-annealing), also called annealing. Why is a blurred drawing easier to fit, although the sharp one is what you want?
  - Then curves: `strokes --strokes 4 --shape curves --sharpen` uses quadratic Bézier curves, the curves of fonts and drawing programs, with 6 parameters each (two end points and a control point that pulls the curve towards it), so 4 curves cost as much as 6 lines. Which describes this digit better? Try another digit with `--digit`.
- **M3. The real things.** No code. Find a short description of 3D Gaussian splatting (Kerbl et al., 2023) and of neural radiance fields (NeRF, Mildenhall et al., 2020). For each, say what the parameters are, what the program (the renderer) is, and what is compared with what. Which of Parts 2 and 3 is each one closest to? The splatting paper calls its method a radiance field too: what did it change, what did it gain, and what does it pay for it in memory?
- **M4. One equation, two roots** (10 min) and **M5. Gradients through chaos** (25 min) have their own pages below.

## Module M4. One equation, two roots (10 min)

### Two answers, by hand

The shortest program there is: square a number. For every `x` between 0 and 1 we want a `y` with `y^2 = x`, and there are two answers, `+sqrt(x)` and `-sqrt(x)`. A network `f(x)` is fitted in three ways, and each way does something different with a question that has two answers.

<!-- block: by-hand id=roots -->
**By hand.** Training through the program uses the loss `(f^2 - x)^2`. Differentiate it with respect to `f`. Where is the derivative zero? If `f` is a small positive number and `x = 0.5`, which way does gradient descent move `f`? And if `f` is a small negative number?

<!-- block: explore widget=root_descent after=roots -->
Gradient descent on `(f^2 - x)^2` for one `x`, from a starting `f` you choose. Try a small positive start, a small negative one, and exactly 0.

### From examples of both answers

<!-- block: predict-run -->
200 examples `(x, y)`, each with one of the two roots chosen at random, and the usual squared error. The run prints how large the fitted `f(x)` is on average next to the size of a root, and saves `fit.png` with the examples and the fitted curve.

- **Predict:** draw the curve that this fit will return, on axes with both roots drawn.
- **Run:** `parabola --fit supervised`
- **Look at:** `fit.png`, and the average size of `f(x)` against 0.72, the size of either root.

### Through the program

<!-- block: predict-run -->
No example of `y` at all: the loss is `(f(x)^2 - x)^2`, computed by running the program on the network's output. The run prints the sign of the untrained network, then that of the trained one, and its distance to the nearer root. Three seeds, three networks.

- **Predict:** which root will the network find? Will two seeds find the same one? <!-- predict: choice options="the same root on all three seeds; different roots on different seeds; neither root" -->
- **Run:** `parabola --fit program`
- **Run:** `parabola --fit program --seed 1`
- **Run:** `parabola --fit program --seed 2`
- **Look at:** in each run, *Start share positive* (the share of the interval on which the untrained network was positive), next to the root it found.

### A generative model

<!-- block: predict-run -->
Flow matching learns a velocity field that carries random noise to the data: it is trained on pairs of a noise point and a data point, to give at each point of the straight line between them the velocity of that line, and new samples are made by starting from fresh noise and following the field. Here the noise point is `(x, noise)` and the data point is `(x, y)`, so `x` stays put and the field carries the noise to a `y` for that `x`: it returns one answer per sample. The run prints, at four values of `x`, the fraction of samples on the positive root and their distance to the nearer root.

- **Predict:** at `x = 0.5`, what fraction of the samples will be on the positive root?
- **Run:** `parabola --fit flow`
- **Look at:** `fit.png`: where do the samples sit?

<!-- block: discuss id=roots_why after=runs -->
- **Questions:** why does the supervised fit sit near zero (for one `x`, which single number `c` makes the average of `(c - y)^2` smallest when `y` is `+sqrt(x)` half the time and `-sqrt(x)` the other half)? What decided the root found through the program, and how does your by-hand derivative explain it? Can one network hold `+sqrt(x)` on part of the interval and `-sqrt(x)` on the rest? (For home: `parabola --fit program --start piecewise`.)

## Module M5. Gradients through chaos (25 min)

### How large is the gradient?

Part 1's simulator was a long program, and its gradient was usable until the ball bounced. Here is a long program with no bounce at all: a double pendulum, two rods hanging from each other (`dllabs/inverse/pendulum.py`, which takes fourth-order Runge-Kutta steps instead of Euler steps). Released from one initial condition it swings regularly; from another, with the first rod a little higher, its motion is [chaotic](theory/differentiable.md#chaos-and-sensitivity-to-initial-conditions). The unknown is the initial angle of the first rod; what is observed is where the tip goes.

<!-- block: by-hand id=doubling fields="slope after 10 steps" -->
**By hand.** The doubling map takes a number `x` between 0 and 1 to `2 x mod 1` (double it and keep the part after the point). What is the derivative of the result after one step with respect to the starting `x`? After 10 steps? Between which values does the result itself stay?

<!-- block: predict-run -->
The run computes the gradient of the tip's position at time `T` with respect to the initial angle, for every `T` up to 20 seconds, from the regular initial condition and from the chaotic one, and draws `gradient.png` on a log scale. Then, at 10 s from the chaotic initial condition, it compares the gradient with finite-difference estimates from two simulations a small angle either side, for four sizes of that angle.

- **Predict:** from the chaotic start, will the gradient after 20 s be about as large as after 10 s, about twice as large, or many times larger? Say in your reason what you expect from the regular start. <!-- predict: choice options="about as large; about twice as large; many times larger" -->
- **Run:** `chaos`
- **Look at:** `gradient.png`, then the four comparisons at 10 s. For which size of the angle does the finite difference agree with the gradient?

### Find the initial angle

<!-- block: grid id=chaos_fit each choices="5 of 5; some; none" -->
8 seconds of the tip's positions are recorded, and gradient descent (Adam) through the simulator starts from 5 initialisations within 0.2 rad of the true angle. An initialisation counts as found when it ends within 0.001 rad of the true angle. The run prints how far each one started and ended, how many are found and how many end within 0.01 rad, and draws `fit.png`, the distance of each one against the iteration. First the whole 8 seconds from the first iteration, from the regular initial condition and from the chaotic one (about 45 s each).

| Out of 5 initialisations, how many end within 0.01 rad of the true angle? | Your prediction | What happened |
|---|---|---|
| Regular start | | |
| Chaotic start | | |

- **Run:** `chaos --fit direct --start regular`
- **Run:** `chaos --fit direct`
- **Look at:** `fit.png` of each. From the chaotic start, did the initialisations get closer than they started? From the regular start, how close did they get, and what keeps them from getting closer?

### Grow the horizon

<!-- block: grid id=horizon each choices="finds the angle; gets closer; does not get closer" -->
A common remedy, a curriculum on the length of the recording: fit the first half second first, then 1, 2, 4, 6 and 8 seconds, so that each stage starts from an angle that already fits the shorter recording. The second run does the same and also divides Adam's learning rate by 4 at each stage. "Finds the angle" means that the initialisations are found, within 0.001 rad, as above.

| From the chaotic start | Your prediction | What happened |
|---|---|---|
| A growing horizon | | |
| A growing horizon, and a shrinking learning rate | | |

- **Run:** `chaos --fit grow`
- **Run:** `chaos --fit grow-and-shrink`
- **Look at:** `fit.png` of both: where does each initialisation stop getting closer?

<!-- block: discuss id=chaos after=runs -->
- **Questions:** at 10 s, is the gradient wrong? Compare with the bounce of Part 1: there the gradient was not the slope of the curve; what is it here? Adam takes steps of about its learning rate whatever the size of the gradient: why does that matter when the basin around the true angle narrows as the horizon grows? Why did the growing horizon need the shrinking learning rate?

## Names you will meet (no experiments)

- **Neural operators**, such as the Fourier neural operator (Li et al., 2021) and DeepONet (Lu et al., 2021), learn a map from one function to another, for example from the initial state of a fluid to its state later, so that one trained model answers for many initial conditions. A physics-informed network solves one problem; a neural operator is trained on many solved ones. It answers in one forward pass, and is unreliable on conditions unlike those of its training set.
- **Physics-informed Kolmogorov-Arnold networks** replace the multilayer perceptron of Part 4 by a Kolmogorov-Arnold network (Liu et al., 2024), whose connections are learned one-dimensional functions instead of weights followed by fixed activations. They keep the loss of Part 4, and its difficulties.
- **Differentiable physics engines** for robots, such as Brax (Freeman et al., 2021) and NVIDIA's Warp, are Part 1 at scale. Contacts between bodies are their hard case, for reasons that include the one you saw with the floor.
