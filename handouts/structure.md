# Structure beyond grids

Images are grids of pixels and sentences are sequences of tokens. Molecules, road maps, social networks and meshes are [graphs](theory/structure.md#graphs): nodes joined by edges, with no first node and no natural order. In this lab you build the layer of a graph neural network, find what it cannot distinguish, and then ask a question that applies to every architecture of the course: when the data has a symmetry, should it be built into the model or learned from examples?

![What each part gives and what it asks: Part 1, a graph of 200 nodes in two groups with 20 labels, does asking the neighbours help; Part 2, the same graph with up to 32 layers, is a deep network's failure the averaging or the depth; Part 3, one ring of six nodes or two triangles, can message passing tell them apart; Part 4, digits upright and rotated, build a symmetry in or learn it](theory/figures/structure-map.svg)

Background and the standard names of everything used here are in the [theory note](theory/structure.md) (the *Theory* button on the page).

**Reading.** Before the session: "A Gentle Introduction to Graph Neural Networks" (Sanchez-Lengeling and others, Distill, 2021, doi 10.23915/distill.00033), an article with figures you can play with. Afterwards: the tutorial on regular group convolutions of the University of Amsterdam's Deep Learning 2 course (`phlippe/uvadlc_notebooks` on GitHub), which puts the quarter turns of Part 4 into every layer.

All commands start with `python -m dllabs.labs.structure.`


**If the session is 2 hours:** Warm-up (8 min), Part 1 (20), Part 2 (20), Part 3 (20), Part 4 (25), closing check (10). **Leave for later or for home:** Part 4's Extra page, the derivation and the modules. Part 4 starts with 8 minutes in which pairs write their own symmetry test.

**If you come to this lab after the session's first lab (about 45 min):** the warm-up, Part 1 and Part 3 (every run takes under ten seconds). At home: Parts 2 and 4, and the closing check.

## Warm-up, on paper (8 min)

### Average with the neighbours

<!-- block: by-hand id=warmup fields="node 1 after one round; node 2 after one round; node 3 after one round; every node after very many rounds" -->
Three nodes in a row, 1 - 2 - 3, hold the numbers 0, 3 and 6. In one round of averaging, every node replaces its number by the average of its own number and those of its neighbours.

![Three nodes in a row, node 1 holding 0, node 2 holding 3 and node 3 holding 6, joined by two edges](theory/figures/structure-warmup.svg)

1. What do the nodes hold after one round?
2. What do they hold after very many rounds?
3. Renumber the nodes as 3 - 1 - 2 (a permutation of the nodes) and repeat the first question. Did anything change, apart from the names?

## Part 1. Ask the neighbours (20 min)

### The graph and the task

<!-- block: editor file=src/dllabs/graphs/message_passing.py -->
A graph of 200 nodes in two groups of 100. Two nodes of the same group are joined by an edge with probability 0.08, two nodes of different groups with probability 0.01: a node has about 9 neighbours, and 88% of all edges join two nodes of the same group. Each node carries two numbers, its [node features](theory/structure.md#node-features-and-embeddings): the centre of its group, `(1, 0)` or `(-1, 0)`, plus Gaussian noise of standard deviation 2 on each number. Only 20 nodes have a known label, and the task is to classify the other 180 (semi-supervised node classification).

![A small graph of the same kind, ten nodes per group: many edges inside each group, few between them; a few nodes are coloured by their known group, the others carry a question mark](theory/figures/structure-communities.svg)

Read `GraphLayer` in `dllabs/graphs/message_passing.py`: one [message-passing layer](theory/structure.md#message-passing) is one round of the warm-up's averaging followed by a linear map. `GraphNetwork` stacks `--rounds` such layers, with a ReLU after each; the vectors they produce for each node are its node embeddings. A last linear map turns a node's embedding into a score for each group. With `--rounds 0` there is no averaging: one hidden layer on the node's own two numbers.

### A node on its own, then with its neighbours

<!-- block: predict-run -->
Each run trains for 300 steps on the 20 labelled nodes and prints the accuracy: the fraction of the 180 unlabelled nodes that it puts in the right group.

**Reason it out**, one step at a time:

<!-- steps -->
1. On its own, a node's first number is +1 or -1 plus noise of standard deviation 2. The best rule calls the group by the sign of that number. It is wrong when the noise pushes the number past 0, half a standard deviation away; a Gaussian falls more than half a standard deviation below its mean about 31% of the time. So what is the best accuracy a node on its own can reach, and can 20 labels find that rule exactly?
2. One layer averages a node with its 9 or so neighbours, mostly of its own group. Averaging 10 independent noises divides their standard deviation by `sqrt(10) ≈ 3`. Does the centre shrink as much, when 88% of the edges stay inside the group?
3. Two layers also bring in the neighbours of the neighbours: dozens of nodes, most of them from the same group.

- **Predict:** how well can a node be classified from its own two features, with no message-passing layer at all? <!-- predict: number key=accuracy scale=100 unit=% -->
- **Run:** `communities --rounds 0`
- **Predict:** and with one layer, which mixes in the neighbours? <!-- predict: number key=accuracy scale=100 unit=% -->
- **Run:** `communities --rounds 1`
- **Predict:** and with two layers? <!-- predict: number key=accuracy scale=100 unit=% -->
- **Run:** `communities --rounds 2`
- **Look at:** `nodes.png` of each run. Every node is drawn at its own two numbers, coloured by its true group; a cross marks a node the network put in the wrong group. Where are the crosses with no layer, and where with two?

### The edges at random

<!-- block: predict-run -->
The same graph with its edges attached to the wrong nodes: the same number of edges, at random places, and two layers. The same 20 nodes are labelled.

**Reason it out**, one step at a time:

<!-- steps -->
1. With the edges at random, what fraction of a node's neighbours come from its own group?
2. What is left of the group's centre in the average over such a neighbourhood, and what is left of the node's own numbers?

- **Predict:** compared with a node on its own (no layer), will two layers over random edges do better? <!-- predict: choice options="better than a node on its own; no better than a node on its own, or worse" -->
- **Run:** `communities --rounds 2 --shuffle-links`

<!-- block: discuss id=assumption after=runs -->
- **Questions:** what does this model assume about which nodes are joined by edges? Name a graph on which that assumption is false. (The assumption has a name, [homophily](theory/structure.md#homophily).) After two layers, how many edges away are the nodes that influence a node's answer?

## Part 2. Many message-passing layers (20 min)

### Deeper

<!-- block: sweep -->
Part 1 stopped at two layers. Here the same network gets more of them: the layer of the figure, repeated up to 32 times.

![The network of communities: two numbers per node go through one message-passing layer (average over the neighbours, a linear map, a ReLU) repeated L times, then a linear map to the two groups; a dotted path shows the residual connection that the option --skip adds from the second layer on](theory/figures/structure-stack.svg)

Besides the accuracy, each run prints the fraction of the 20 labelled nodes it fits, and two distances between node embeddings after the last layer: between the centres of the two groups, and from a node to the centre of its own group. The groups can be told apart when the first is several times the second; their ratio is printed too. From 4 layers on, `layers.png` draws the two distances after every layer.

- **Predict:** if 2 layers are good, are 32 layers better? <!-- predict: choice options="better; about the same; worse" -->
- **Class sweep:** `communities --rounds N` with 1, 2, 4, 8, 16 and 32, one per pair. Working alone, run 4, 8, 16 and 32: a few seconds each.
- **Look at:** the accuracy and the labelled nodes fitted, against the number of layers. Then `layers.png` of the 32-layer run: what happens to both distances, layer after layer?

### Suspect one: the averaging

<!-- block: predict-run -->
Two explanations fit the 32-layer run. The warm-up gives the first: averaged again and again, every node ends up holding the same number, so the groups merge. That is called [oversmoothing](theory/structure.md#oversmoothing). The second is the depth: 32 plain layers. The figure shows the runs that separate the two, each keeping one ingredient.

![Four runs in a two-by-two table: averaging over the neighbours with 32 learned layers, the sweep's deepest run; averaging alone, with no learned layer between; 32 learned layers with every edge removed; neither, a node on its own as in Part 1](theory/figures/structure-controls.svg)

`--average-only` keeps the averaging alone: 32 rounds of the warm-up's averaging over the neighbours, with no learned layer in between. The averaged numbers are then rescaled to standard deviation 1, so that only their shape counts and not their size, and classified by the network of `--rounds 0`. The run prints the two distances and draws `layers.png` for the averaged numbers, after each of the rounds of averaging.

**Reason it out**, one step at a time:

<!-- steps -->
1. Averaging shrinks every difference: between the two groups and inside each group. In the warm-up, after very many rounds of averaging, every difference had gone.
2. Inside a group: one round of averaging mixes a node with its 9 or so neighbours, mostly of its own group. By about how much does that shrink the noise around the group's centre?
3. Between the groups: the two centres move towards each other only through the edges that join the groups, 12% of all edges. With each further round of averaging, which shrinks faster: the distance between the centres, or the spread inside a group?

- **Predict:** after 32 rounds of averaging alone, will the two groups have merged? <!-- predict: choice options="merged: no farther apart than a node is from its group's centre; still apart: several times farther apart than a node is from its group's centre" -->
- **Run:** `communities --rounds 32 --average-only`
- **Look at:** the last line, then `layers.png`: both distances fall. Which falls faster?

### Suspect two: the depth

<!-- block: grid id=controls each choices="as good as 2 layers; in between; as bad as 32 layers" -->
**Two more runs with 32 layers.** In the first every edge is removed, so that nothing is averaged at all: each layer sees only the node's own embedding. In the second the edges are back and every layer after the first adds its output to its input, `h + layer(h)`: a [residual connection](theory/structure.md#depth-and-residual-connections), also called a skip connection. Lecture 6.5, *Residual networks*, showed what it does for deep convolutional networks; this row checks it on a graph, where averaging is added to depth. For each row, say what it will give, then run it.

| With 32 layers | Your prediction | What happened |
|---|---|---|
| Every edge removed | | |
| The edges back, with residual connections | | |

- **Run:** `communities --rounds 32 --no-links`
- **Run:** `communities --rounds 32 --skip`

<!-- block: discuss id=depth after=runs -->
- **Questions:** the run without edges keeps the depth and drops the averaging; the averaging-only run keeps the averaging and drops the depth. Which of the two suspects is enough to make the network fail? In `layers.png` of the plain 32-layer run, at which layer do the distances reach about 1e-8? A convolutional network with 32 layers trains well on images: which of its ingredients did the residual run add, and which two others from lectures 5 and 6 does it have that this network lacks?

<!-- block: read after=depth -->
What failed at 16 and 32 layers is the signal, not the averaging. `nn.Linear` starts with weights of variance `1 / (3 n)`, where `n` is the number of inputs of the layer, a sixth of the `2 / n` that a ReLU layer needs to keep the size of its input (He initialisation, lecture 5.5, *Parameter initialization*). So each plain layer shrinks the part of the embedding that depends on the input, by about 6 in variance. After 16 layers that part is too small for 32-bit numbers to hold, and the gradient that reaches the first layers vanishes with it (lectures 5.5 and 6.1, *Benefits of depth*). This happens with or without edges. The residual connection gives the signal a path that no layer can shrink; He initialisation or a normalisation layer (lecture 6.4) would attack the same cause. Oversmoothing is real too: 32 rounds of averaging alone shrank both distances several hundred times. But on this graph the noise inside a group shrinks faster than the gap between the groups, so the groups stay apart.

## Part 3. Two graphs: can it tell them apart? (20 min)

### A ring of six, or two triangles

<!-- block: predict-run -->
Graph A is one ring (a cycle) of six nodes. Graph B is two separate triangles. The nodes carry no information of their own: every node has the same feature, 1. The task is to say which graph you are given, from one output for the whole graph (graph classification).

![Graph A, one ring of six nodes, and graph B, two triangles; every node holds 1; in each graph one node and its two neighbours are highlighted](theory/figures/structure-rings.svg)

The network of `rings` adds up the neighbours' embeddings where Part 1 averaged them: one layer computes `x + A x`, the node's own vector plus the sum of its neighbours' vectors, then a linear map and a tanh. It reads out its answer from the sum of all node embeddings. Of the usual ways to aggregate the neighbours (sum, mean, maximum), the sum is the [most expressive](theory/structure.md#aggregation-and-expressivity): it can tell apart every pair of neighbourhoods that the mean or the maximum can, so what fails here fails for those too. It uses four message-passing layers unless told otherwise, and trains for 600 steps on the two graphs.

**Reason it out**, one step at a time:

<!-- steps -->
1. Stand on a highlighted node of graph A. How many neighbours does it have, and what do they hold?
2. Now stand on a highlighted node of graph B. What do you see?
3. One step further: how many neighbours does each neighbour have, in either graph?

- **Predict:** can a message-passing network tell A from B? <!-- predict: choice options="yes; no" -->
- **Run:** `rings`
- **Look at:** the loss and the last line, then `graphs.png`: each node is coloured by what it adds to the difference between the two scores (score "graph B" minus score "graph A"). The readout adds up the nodes, so each graph's difference is the sum written above it.

### Mark one node

<!-- block: by-hand id=marked fields="graph A, nodes holding 4; graph A, nodes holding 3; graph B, nodes holding 4; graph B, nodes holding 3" -->
One node is now given a different feature (2) from all the others (1).

![The same two graphs; in each, one node is circled and holds 2, every other node holds 1](theory/figures/structure-rings-marked.svg)

**By hand.** One layer first computes `x + A x`: each node's own number plus the sum of its neighbours' numbers. After that step, how many nodes of graph A hold 4, and how many hold 3? And in graph B?

<!-- block: grid id=mark each choices="tells them apart; cannot tell them apart" -->
Does the mark help, and how many layers are needed? The linear map and the tanh after `x + A x` treat equal numbers alike, and the readout adds up all nodes. For each row, say what the network will do, then run it.

| One node marked | Your prediction | What happened |
|---|---|---|
| 4 layers | | |
| 1 layer | | |
| 2 layers | | |

- **Run:** `rings --mark-one-node`
- **Run:** `rings --mark-one-node --rounds 1`
- **Run:** `rings --mark-one-node --rounds 2`

<!-- block: discuss id=rings after=runs -->
- **Questions:** compare the two outputs of the first `rings` run, with no mark. Could more training change them? Why? What did the mark change, and why was one layer not enough (use your counts)? Chemists care about rings in molecules: what does this experiment say about plain message passing there? Afterwards, read the section on the [Weisfeiler-Lehman test](theory/structure.md#the-weisfeiler-lehman-test), which states this limit in general.

## Part 4. Build the symmetry in, or learn it? (25 min)

### Two remedies

A digit classifier is trained on upright digits and tested on rotated ones. One remedy is to rotate the training digits at random ([data augmentation](theory/structure.md#data-augmentation)), as AlexNet cropped and flipped its training images (Lecture 8.2, *Data augmentation in AlexNet*). Another is to build a model whose output is [invariant](theory/structure.md#invariance-and-equivariance) to rotations by a quarter turn (90 degrees): it *cannot* change its answer when the image is rotated by 90, 180 or 270 degrees. `QuarterTurnInvariant` in `dllabs/models/classifiers.py` runs the same network on the image in its four orientations and averages the four outputs.

![A glyph in its four quarter turns x, Rx, R²x and R³x, each passed through the same network g; the four outputs are averaged into f(x); a copy turned by 45 degrees is not one of the four](theory/figures/structure-quarter-turns.svg)

The network `g` is small on purpose (`conv-global-pool`: three convolutions with down-sampling, then the largest value of each map over all positions), so that the differences between the remedies are large. Each run of `rotations` trains it for 800 steps on 5,000 training digits and prints its accuracy on 2,000 test digits, upright and turned. In `digits.png` it shows one test digit, a 6, in five orientations with the label the model gives each.

### Write the test first

<!-- block: implement id=symmetry file=my_lab/symmetry.py -->
**Write the test first (8 min).** Before you read how `rotations` measures it, write the check yourself, in `my_lab/symmetry.py`. First a function of three lines, `quarter_turn_change(model, images)`, that returns the largest change in any output when every image is rotated by a quarter turn (`torch.rot90(images, 1, dims=(2, 3))`). Call the model under `torch.no_grad()`. Then run it on two untrained models and 200 test digits (`digits.subset(200, split="test")` from `dllabs.data`): the plain one, `classifiers.build("conv-global-pool")`, and the same network inside `classifiers.QuarterTurnInvariant`. For each model print one line that starts with `pass` or `FAIL`, for example `print(f"pass  built-in: change {change:.1e} (limit {limit})")`. Every run is kept here as an attempt.

<!-- block: by-hand id=limit reveal=runs -->
**Before running it,** write down the number below which you will call a model invariant, and why.

<!-- block: predict-run -->
- **Predict:** which of the two models will pass your test? <!-- predict: choice options="only the built-in one; both; neither; only the plain one" -->
- **Run:** `python -m dllabs.tools.check_mine my_lab/symmetry.py`

<!-- block: discuss id=own_test after=limit -->
- **Questions:** did your test give the verdict you expected on each model? If not, was it the model or the test? If the built-in model failed, what did your test assume about arithmetic on a computer? If the plain model passed, compare your limit with the size of its outputs. Keep your function and your limit: the last line of every `rotations` run computes the same number on a trained model, and a question on the page *45 degrees* holds your limit against it.

### Quarter turns: built in, or learned?

<!-- block: predict-run -->
First the plain network on upright digits, the starting point: how far does it fall on turned digits? Then the two remedies for quarter turns. The plain runs take about a minute, the built-in one longer: it runs the network four times on every image.

- **Run:** `rotations --model plain`
- **Look at:** `digits.png`: what does the model call the 6 turned by 180 degrees?

**Reason it out**, one step at a time:

<!-- steps -->
1. With augmentation the plain network sees each training digit in one random orientation at a time. It has to learn four looks of every digit, in the same 800 steps.
2. The built-in model sees every training digit in all four orientations at every step, and its answer cannot differ between them.
3. On test digits turned by quarter turns, which of the two has the easier task, and which has a guarantee?

- **Predict:** on digits turned by quarter turns, which will be more accurate: the plain network trained with quarter-turn augmentation, or the built-in model trained on upright digits only? <!-- predict: choice options="the built-in model, by several points; about the same (within 2 points); the augmented plain network, by several points" -->
- **Run:** `rotations --model plain --augment quarter-turns`
- **Run:** `rotations --model built-in`

### 45 degrees

<!-- block: predict-run -->
A turn by 45 degrees is not one of the four quarter turns. The plain network can also be trained on digits turned by any angle, drawn at random for each digit at each step.

**Reason it out**, one step at a time:

<!-- steps -->
1. In the figure of *Two remedies*, which orientations does the built-in model average over? Is a turn by 45 degrees among them?
2. Which of the two models has seen digits turned by about 45 degrees during training?

- **Predict:** on digits turned by 45 degrees, which will be more accurate: the built-in model trained on upright digits, or the plain network trained on digits turned by any angle? <!-- predict: choice options="the built-in model; about the same (within 5 points); the plain network with any-angle augmentation" -->
- **Run:** `rotations --model plain --augment any-angle`

<!-- block: discuss id=symmetry_price after=runs -->
- **Questions:** put your own limit against the last line of the built-in run, the change your function measures, now on a trained model: would your test pass it? If not, what should the limit be measured against? Which model has a guarantee, and for which rotations exactly? Compare each run's upright accuracy with the plain network's: what did every remedy cost on upright digits, and why must it cost something on digits in particular (think of 6 and 9)?

### Extra: both remedies, or the average after training

<!-- block: predict-run -->
Two more ways, if you have time. The first trains the built-in model on digits turned by any angle: both remedies at once. The second trains the plain network with quarter-turn augmentation as before, then averages over the four orientations at test time only ([test-time augmentation](theory/structure.md#group-averaging-and-test-time-augmentation)), as AlexNet averaged its predictions over five crops and their reflections (Lecture 8.2). The lecture does not say how such an average compares with a model trained to be invariant.

- **Run:** `rotations --model built-in --augment any-angle`
- **Run:** `rotations --model plain --augment quarter-turns --average-at-test`

<!-- block: discuss id=extra_rows after=runs -->
- **Questions:** at 45 degrees, does the combination beat each remedy alone? The model averaged at test time: does it have the built-in model's guarantee, and how far is it from the built-in model on quarter turns?

## One derivation: why does averaging over orientations give a guarantee?

<!-- block: derive id=derivation -->
Work this out on paper, after the lab if you run out of time. Here you prove that the construction of `QuarterTurnInvariant` is invariant, and find its limits.

![A glyph in its four quarter turns, each passed through the same network g, the four outputs averaged into f(x)](theory/figures/structure-quarter-turns.svg)

Let `g` be any network and `R` the rotation of an image by a quarter turn, so that four rotations bring it back: `R^4 x = x`. Define `f(x) = (g(x) + g(R x) + g(R^2 x) + g(R^3 x)) / 4`.

1. Write out `f(R x)` and show that it equals `f(x)`. Which property of the four rotations did you use?
2. Does the argument need `g` to be trained? To be a good classifier?
3. Try the same argument for a rotation by 45 degrees with this `f`. Where does it fail? What would you have to average over to repair it, and what would that cost?
4. In Part 1 the nodes of a graph could be renumbered (permuted) without changing the answer. Which operation in `GraphLayer` plays the role of the average here?

## Closing check (10 min)

<!-- block: quiz id=closing -->
1. One message-passing layer gives a node: (a) the whole graph; (b) a mix of its own vector and those of its direct neighbours; (c) the labels of its neighbours; (d) nothing unless it is labelled. [Part 1]
2. In Part 2 the network with 32 layers failed. The run with every edge removed failed in the same way, the run with residual connections did not, and 32 rounds of averaging alone kept the groups apart. This shows that: (a) 32 rounds of averaging over the neighbours made the node embeddings identical; (b) the graph has too few edges for information to reach the labelled nodes; (c) any network with 32 layers fails, whatever its design; (d) the signal vanished through 32 plain layers at the default initialisation, with or without averaging. [Part 2]
3. A message-passing network with identical node inputs cannot tell one six-ring from two triangles because: (a) it has too few parameters; (b) it was trained too briefly; (c) every node sees exactly the same neighbourhood in both graphs, at every depth; (d) the graphs have different numbers of edges. [Part 3]
4. A model averages its output over the four rotations of the input by multiples of 90 degrees. Without any training, it is guaranteed to: (a) give the same output for an image and its rotations by quarter turns; (b) classify rotated digits correctly; (c) give the same output for any rotation; (d) be more accurate than a plain model. [Part 4]
5. A plain model trained with rotations by any angle, compared with a model that has invariance to quarter turns built in and no augmentation, is tested at 45 degrees. You expect: (a) the built-in model to win clearly; (b) the augmented model to win clearly; (c) a tie within a point or two; (d) both models near chance. [Part 4]

## Optional modules (about 25 min each)

- **M1. Sets are graphs without edges.** The input is a set of ten numbers, and the target is the sum of their squares: the order in which the numbers are listed carries no information. Two models learn it from only 30 training sets.
  - `--model dense` is an ordinary network that reads the ten numbers as a list. `--model sum` applies one small network to each number, adds up the results and applies a final layer (`SumOverElements` in `dllabs/labs/inductive_bias/sets.py`), so its answer is invariant to permutations of the numbers: this is the [Deep Sets](theory/structure.md#deep-sets) architecture (Zaheer et al., 2017).
  - **Predict** which of the two learns the task, then run `python -m dllabs.labs.inductive_bias.sets --model dense --n-train 30` and `python -m dllabs.labs.inductive_bias.sets --model sum --n-train 30`.
  - Compare the sum model with `GraphNetwork.whole_graph` in `dllabs/graphs/message_passing.py`. What is a graph network on a graph with no edges at all?
- **M2. A real decision.** No code. AlphaFold 2 (Jumper et al., 2021) processed protein structures with layers that are equivariant to rotations: rotating the whole protein rotates the answer with it. AlphaFold 3 (Abramson et al., 2024) removed most of that machinery and instead trains on randomly rotated and translated structures (data augmentation). Read a summary of the change. Which of your Part 4 runs is AlphaFold 2, which is AlphaFold 3? Under which conditions, according to your own numbers, is the second choice reasonable?
- **M3. Attention is message passing.**
  - Read `attention` in `dllabs/models/attention.py` next to `GraphLayer`. A Transformer is a graph network on which graph? What replaces the fixed average?
  - Lecture 13.2, *Attention ignores positions*, says what attention lacks on its own, and adds a positional encoding to supply it: in a graph network, what plays the part of the positional encoding? And the other way round: what can one attention layer do that one message-passing layer cannot?
  - Then one task where a node must pick one neighbour out: in `tree`, eight leaves of a tree each carry a key and a value, and the root must answer with the value of the leaf whose key it holds. Every run has four message-passing layers unless told otherwise. **Predict:** with an edge from every leaf straight to the root, will the sum layer of Part 3 fit the training examples? Will attention on the same edges? Run `tree`, `tree --wiring root-links` and `tree --wiring root-links --layer attention` (about a minute).
  - **Predict, then run:** with an edge from every leaf to the root, one layer is enough to bring all eight leaves' values to the root: `tree --wiring root-links --rounds 1 --train-steps 3000`, and the same with four layers, `tree --wiring root-links --train-steps 3000` (under a minute each). What failed in the four-layer sum network: the sum, or something else? Compare with Part 2. What does attention do that lets it train with four layers?

## Names you will meet (no experiments)

- **Graph attention networks** (Veličković et al., 2018) let each node weigh its neighbours with learned attention weights instead of averaging them; module M3 is the idea.
- **Group-equivariant convolutions** (Cohen and Welling, 2016) build rotations and reflections into every layer, where Part 4 only averaged at the end. See [equivariant networks](theory/structure.md#equivariant-networks).
- **E(n)-equivariant graph networks** (Satorras et al., 2021) are message-passing networks for points in space, such as the atoms of a molecule, whose outputs rotate and shift with the input.
- **Graph networks in production:** weather forecasting (GraphCast, Lam et al., 2023, runs on a mesh of the globe), molecules and materials. Learned simulators of particles and fluids (Sanchez-Gonzalez et al., 2020) are graph networks too: each particle is a node, joined by edges to its near neighbours, and one pass through the network is one step of the simulation.
