# Handouts

For each lab: a handout for students, a sheet for instructors in `instructor/`, and a prediction sheet in `predictions/`.

**How every lab session works**

- **Work in pairs,** with the project installed (`python -m dllabs.tools.selfcheck` should say your computer is ready).
- **Predict before you run.** Every part asks for a prediction. Write it on the prediction sheet first, with a reason; the sheet is handed in. A wrong prediction that you can explain afterwards is worth more than a right one.
- **Each handout is longer than one session.** Its first lines say which parts fit in two hours. The optional modules at the end are listed in order of priority: if you have time for one, take the first, unless the handout names another (transport: M4).
- **Each handout ends with one derivation** on paper: the experiments show what happens, the derivation shows why.
- **The closing check tests only the two-hour route.** Each question ends with the part it comes from, such as `[Part 2]`, so it can be looked up; parts left for later are not asked.
- **Every experiment is one command.** It prints its numbers and writes pictures to `runs/<experiment>/<name>/`. Add `--name something` to find a run again, and `--help` to see every option.
- **Read the code.** Each experiment is a short file under `src/dllabs/labs/`; what it uses is under `src/dllabs/`. AI tools are allowed, including for reading code. The questions are about what happens and why.
- **Times** are for the default settings on an ordinary laptop. If `selfcheck` called your computer slow, use the Colab launcher for anything marked slow.

Each lab stands on its own: none assumes that another has been done. The suggested order and the extra labs are set in `src/dllabs/tools/course.py` and shown on the page that `dllabs` opens. The tables below follow that order.

| Lab | Handout | Core question |
|---|---|---|
| Build it, and prove it works | `build.md` | You can get training code written for you. How do you know it is right? |
| Inductive bias | `inductive_bias.md` | What does an architecture assume about the data? |
| The optimiser chooses the solution | `optimiser.md` | When many solutions fit, what decides which one you get? |
| Gradients beyond training | `gradients.md` | What else can you differentiate, and with respect to what? |
| Learning without labels | `without_labels.md` | What is training without labels worth, and what does each label-free objective look at? |
| Sequence backbones after attention | `sequences.md` | What does attention cost, and what does a state that decays trade for being cheap? |
| Generation as transport | `transport.md` | How do you turn noise into data by following a velocity field, and what did the network learn? |
| From a score to a diffusion model | `score.md` | How do you get from the gradient of a log-density to a diffusion model? |
| Generating text by unmasking | `unmasking.md` | Can you generate a sequence by unmasking in any order? |

Extra labs:

| Lab | Handout | Core question |
|---|---|---|
| Inductive bias with a single example | `parameterisation.md` | Which functions does a network fit easily, before it sees any data? |
| Differentiate the program | `differentiable.md` | What must be true of a simulator or a renderer for gradient descent through it to work? |
| Structure beyond grids | `structure.md` | How do you compute on a graph, and should a symmetry be built in or learned? |

Several handouts end with **"Names you will meet"**: model families the course has no experiment for, each placed in two or three sentences next to the lab whose idea it shares.

The instructor sheets hold the answers to the by-hand questions and the closing check, the numbers each experiment gives with default settings and seed 0, and the point of each part. Numbers on a GPU differ slightly.

**"Build it, and prove it works" is different:** students write their own training code, by any means, and a checker tells them what is wrong with it.

**Prediction sheets are generated** from the handouts by `python -m dllabs.tools.prediction_sheets`; edit the handout, not the sheet.
