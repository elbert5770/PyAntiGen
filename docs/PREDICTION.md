# Prediction bands from a stored profile: `--predict ensemble`

A fit gives curves; a profile likelihood gives each parameter's confidence interval. `--predict ensemble` turns the second into a band on the first,
without a new optimization: every point of a stored profile already carries the full parameter vector that was fitted at that point.

```
Model_run.py --simulate KEY --predict ensemble --predict-stage <stage> ...
```

`--predict` is `none` by default and changes nothing then. `--predict exact` (the exact prediction profile likelihood, which re-optimizes with the prediction held
at each value) finds the endpoints the ensemble approximates; see [the exact PPL](#the-exact-prediction-profile-likelihood---predict-exact) at the end.

## Method

For a model output z = g(theta) at one time, the pointwise 95% interval of the prediction profile likelihood is the range of z over the parameter
vectors whose negative log-likelihood is within chi2(1, 0.95) / 2 = 1.9207 of its minimum (Kreutz, Raue and Timmer, BMC Systems Biology 2012;
check the reference before you cite it). The ensemble approximates that set by the **members**: the optimum and every profile point with
dnll <= 1.9207. The band is the minimum and maximum of the model curve over the members, at each time.

What the band is, and is not:

- **An inner approximation.** The members lie on the one-dimensional profile paths, not throughout the set, so the exact band can be wider where a
  prediction is extreme in a direction between them. `band` prints how the band grows as members are added; a band that has stopped growing shows that
  the profile paths are exhausted, not that the set is covered. The delta-method band (`fdmembers`, `delta`) is a cross-check: symmetric, quadratic,
  built from the Fisher information.
- **Pointwise**, each time on its own, not a simultaneous band over time or over curves.
- **Conditional** on the model structure, on the noise the likelihood declared (the floors, if the profile used fixed sigma floors), and on every
  parameter that was held rather than fitted. It is a band for the model curve, not a prediction interval for new measurements.
- **As independent as the residuals were assumed to be.** Strongly autocorrelated residuals make the likelihood, and so the set, too tight.

## Which solver

The members come from an **AMICI** profile (`--backend amici` on the profile stage). Their curves are computed on **RoadRunner**, the solver that
`--simulate` draws figures with. That is deliberate: the band is built the way the line it surrounds is built, every line a plot function draws is
available (reaction rates and derived quantities included, which AMICI does not return), and no AMICI install is needed to draw a figure.
The cost is that the members were selected under the AMICI likelihood and are drawn with RoadRunner's integration; the two agree closely for a
model the fit trusts, but the difference is not part of the band. Measure it once for your model with `--simulate KEY --backend amici --compare` at the optimum.

A member's parameter vector is applied exactly as the fit applied it (`pyantigen.engine.Parameter_replay`): the model is reset, the replicate's
`Update_parameters` runs, the fitted values go over it, then the replicate's `parameter_hooks` and `Update_opt_parameters`. A fitted name that only a
hook understands is therefore fine. A name that changes **nothing** in the model is an error, because the fit's own setter ignores unknown names and a
member would silently equal the optimum.

**One difference from a fit, and it matters for figures.** A fit applies its parameters to the replicates it fits. A figure also draws arms that are not
fitted, and such an arm may pin a fitted parameter on purpose (an amyloid-negative arm with its oligomerization rates set to zero). By default a member
is applied to every replicate of the figure and so overrides that pin. Only the project knows which parameters an arm pins, so say so in
`member_values(member, label, replicate)` (below). The `plot` stage is the check: it compares every drawn line with the optimum member's curve and prints a
`WARNING` when they differ, which is what an unrecognised pin looks like.

## Stages

Options carry the prefix `--predict-`. Lists use `:` or `;`, because a `,` is split by job systems that pass options through an environment list.

| Stage | Needs | What it does |
|---|---|---|
| `members` | `--predict-store`, `--predict-out` | reads the profile store (`meta.json` and the `<kind>_<k>_<up\|down>` files), writes the members file; the optimum is member 0 |
| `run` | `--simulate`, `--predict-members`, `--predict-out` | simulates KEY once per member and records the lines its plot function draws as `member_<id>.npz`; `--predict-task I --predict-ntasks N` take members I, I+N, ...; a member whose file exists is skipped, so a requeued task continues; `--predict-only 0:1` is a trial |
| `band` | `--predict-out`, `--predict-band` | the envelope over the members' lines, the growth of the band with members, `<band>.notes.json` (the range of any number the plot function annotates) |
| `plot` | `--simulate`, `--predict-band` | simulates KEY once and draws the bands behind its lines, in a private results tree |
| `fdmembers`, `delta` | store; fd files, `--predict-fim`, `--predict-band` | the delta-method cross-check |
| `opensides` | `--predict-members`, `--predict-out`, `--predict-band` | on a profile side that ends open, do the curves still move toward its end? |

`--predict-store` is the profile store of the AMICI profile stage (the folder with `meta.json`); `--predict-fim` is its `fim/fim.npz`.

### Where the private trees go

Each task simulates in a results tree of its own, under `<results>/predict/`, linked to the project's models and data, so a plot function's side files do not touch the
project's results. `--predict-tree NAME` names the ensemble's folder there and everything of one ensemble is inside it: the run tasks in `NAME/task_<N>` and the plot in
`NAME/plot` (the figure is `NAME/plot/results/<model>/<figure>.png`). A plot tree name with its own `/` is used as given, so a second drawing of the same band does not
overwrite the first: `--predict-tree NAME/plot_edges`. Use the same `NAME` for the run and the plot of one ensemble.

### The lines are the plot function's lines

Nothing in a project has to describe its outputs. `run` wraps `Axes.plot`, `Axes.fill_between` and `Axes.annotate` while the experiment's plot function
(`EXPERIMENT_dict[KEY]["plot"]`) runs, and keys each line by figure, axes and line: `M0.2` is the third line of the first axes of the first figure; `S`
is the second figure, `F2_`, `F3_` ... the later ones; `.f<n>` is the upper boundary of a stacked area, `.a<n>` an annotation. `plot` draws a
`fill_between` behind each line that has a band. Consequences:

- `--predict-edges M0:M1` outlines the bands of those axes with two 0.5 pt lines on top of the curve (white on a dark curve, black on a light one), for bands narrower than the curve. `--predict-edges all` is the variant with no choice to make: every banded line gets two white edge lines, whatever its band's width or its curve's colour; it is faint on a very light curve.
- The key depends on the order a plot function draws, so changing the plot function invalidates band files made before.
- A line that does not change with the parameters (data, fixed physiology) gets no band; a line of fewer than 20 points is a reference mark and gets none.
- **The band is about member 0, the stored optimum.** `plot` reports every drawn line that lies further than 1e-6 of its range from that curve
  (a `WARNING`): the project's own parameter values are then not the profile's optimum, or the plot function changed.

## Project hooks (optional)

If `Modules/Predict_hooks.py` exists it may define any of these (each optional; a missing file is not an error, an error inside it is raised):

| Hook | Called | Use |
|---|---|---|
| `prepare_tree(root, stage)` | with the private results tree, before anything is simulated in it (`stage` is `run` or `plot`) | redirect what the project writes through its own paths; copy a cache the plot function reads |
| `member_values(member, label, replicate)` | per member and replicate, before it is applied | return the vector applied to that replicate when it is not `member["values"]`: leave out a parameter the replicate pins on purpose, or one the project consumes itself and that is not a model parameter; an empty dict leaves the replicate as built |
| `before_member(member)` | per member, before it is simulated | per-member work (refit a nuisance factor, say); return a dict of arrays to save into the member's file |
| `after_band(files, band_path)` | after `band` writes the band | summarise what `before_member` saved; `files` maps member id to file |
| `before_plot(band_path)` | before `plot` simulates | set what the figure needs to match member 0 |

`member` is the entry of the members file: `id`, `param`, `side`, `x_fixed`, `dnll`, `verdict`, `values` (linear parameter values).

## A run, with a job array

Nothing here is specific to a site; adapt the directives to yours. Keep the request to what a member needs (one simulation, one thread).

```bash
# 1. once: the members
python Model_run.py --predict ensemble --predict-stage members \
    --predict-store results/<MODEL>/profiles/<run>/amici --predict-out members.json

# 2. one task per share of the members
sbatch --array=0-15 member_run.sbatch          # below

# 3. when the array has finished
python Model_run.py --predict ensemble --predict-stage band --predict-out member_files --predict-band band.npz
python Model_run.py --simulate KEY --predict ensemble --predict-stage plot --predict-band band.npz
```

```bash
#!/bin/bash
#SBATCH --job-name=ensemble
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --requeue                 # a requeued task skips the members that exist
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
python Model_run.py --simulate KEY --predict ensemble --predict-stage run \
    --predict-members members.json --predict-out member_files \
    --predict-task ${SLURM_ARRAY_TASK_ID:-0} --predict-ntasks ${SLURM_ARRAY_TASK_COUNT:-1}
```

Time per member is one `--simulate`; measure one with `--predict-only 0` before sizing the array.

## The exact prediction profile likelihood: `--predict exact`

The ensemble is an inner approximation: its members are feasible points, so their predictions lie inside the exact 95% interval, and the interval can only be wider. `--predict exact`
finds the interval's endpoints. For a model output z = g(theta) at one time it solves the constrained fit min NLL(theta) subject to g(theta) = z at a few z and finds where dnll crosses
1.9207. It runs per target and per side, on one CPU, inside the AMICI profile stage (the model, the fit cache, the frozen sigma floors and the anchor are the profile's), and writes
`exact_<target>_<side>.json` as each solve finishes.

```
Model_run.py --optimize PROBLEM --backend amici --diagnostics PROFILE_ONLY \
    --predict exact --predict-stage solve --predict-target NAME --predict-side up \
    --predict-members members.json --predict-out member_files --predict-exact-dir DIR
```

| Stage | Needs | What it does |
|---|---|---|
| `audit` | `--predict-out` (optional) | checks before any solve: V4 (the extra output rows do not change the objective), V3 (g against member 0's recorded line), V2 (the analytic dg/dx against central differences, `--predict-audit-step`); `--predict-target PREFIX` limits it to the targets whose name starts so |
| `solve` | `--predict-target`, `--predict-side` | one side of one target; `--predict-members` and `--predict-out` (the ensemble's members file and member files) make it the seeded path |
| `collect` | `python -m pyantigen.engine.Prediction_exact collect DIR` | the table of every finished side (`exact_table.json`, `.csv`); needs no model |

### Targets

The project declares them in `Modules/Predict_hooks.py`:

```python
def exact_targets(problem):
    return [{"name": "isf_25h", "replicate": "Gadobutrol_Eide", "func": "peaknorm", "columns": ["[Gadobutrol_BrainISF]"], "times_h": [t_star],
             "peak_rows": "data", "positive": True, "figure_key": "M5.2", "plot_t": 25.345}]
```

`func` is `"column"` (the first column at the row), `"ratio"` (the first over the second, the second floored at 1e-10), `"peaknorm"` (the column at the first row over its maximum at the replicate's data
times, `"peak_rows": "data"`), or a callable `h(table, target) -> float` of a `SimTable` whose row i is `times_h[i]`. dg/dtable is taken by central differences in column space and contracted with the AMICI
sensitivities, so any smooth function of the columns works. `positive` makes u = log g the constrained quantity. `figure_key` and `plot_t` name the ensemble line (a key of the member files) and its time, in the
figure's own units: the member's g is read there.

**Reaction rates and arms outside the fit.** A column may name a reaction: its value is the reaction's rate law as the model writes it (amount per hour, as RoadRunner reports it). A target may also read
an arm the fit does not score, such as a figure's own run, declared in the same hooks module:

```python
def exact_simulations(problem):
    return {"SILK_pos_nolabel": EXPERIMENT_FIGURE.replicates["SILK_pos_nolabel"]}
```

Either case is integrated as a *side simulation*: a second AMICI model of that arm with the targets' columns as outputs, built with the fit's solver settings and not part of the objective, so the fit's own
compiled models, objective and anchor are unchanged. It costs one more integration per evaluation for each side simulation a target reads, and a compile the first time. The compiled outputs are the
union over all the project's targets of that arm, so the audit and every side use one model (run the audit first: it compiles). Rate laws with local parameters, or that read `time` or another reaction,
are refused.

A quantity of several replicates, such as a drug arm minus its vehicle, names `replicates` = {name: times_h} in place of `replicate` and `times_h`. Its `func` is a callable
`h(tables, target) -> float`, where `tables[name]` is that replicate's `SimTable` with row i at `times_h[i]`; `columns` are the columns it reads, the same in every replicate:

```python
def drug_minus_vehicle(tables, tg):
    pct = lambda t: 100.0 * t[tg["columns"][0]][0] / t[tg["columns"][0]][1]      # row 1 is the baseline
    return float(pct(tables["drug"]) - pct(tables["vehicle"]))

{"name": "delta_9h", "replicates": {"drug": [t, t_base], "vehicle": [t, t_base]}, "func": drug_minus_vehicle, "columns": ["[AB40_SP3]"], "positive": False}
```

A function of the columns can have kinks (the maximum over the data rows switches rows); the gradient then jumps there, and a finite-difference check straddling the kink disagrees by about the size of the jump. The
audit's smaller step shows whether a mismatch is a kink or an error.

### How a point is solved, and how the crossing is found

- **Penalty.** One pseudo-residual (u - u_target) / sigma_p is appended to the engine's residuals and Jacobian; sigma_p = rho w with one stage rho = 1e-2, w the delta-method standard error of u (floored at a quarter of
  the ensemble's extent where g is not differentiable, e.g. a tie of the normalization's maximum at the optimum: the delta sd is then about 1e-12); the engine's
  bounded LM solves it. The multiplier lam_u = d dnll / d u is the least-squares fit of the data gradient to du. Convergence is the Newton decrement only (1e-4 nats): the penalty makes the projected gradient a poor test. A solve reports the attained (u, dnll), a true point of the profile, and `dnll_at_target`, which adds
  the multiplier's correction to the target, lam_u (u_target - u). One stage, not two: the former second stage (rho 1e-3) changed the data dnll by about 2e-4 nats, below the bracket's 2e-3 closing tolerance, and
  cost a third of a solve (an AMICI evaluation is the unit of cost; the silk model took about 160 s).
- **Floor stall.** A solve that ends with "no model decrease available" at a predicted decrease of at most 1e-8 nats and a constraint error `|u - ut| / w <= 1e-3` is at the integration noise and counts as usable
  (`floor_stall` in its record). `multiplier_check` in the result compares each dnll change with the trapezoid of the multipliers between solved points, the test that such a point is on the profile.
- **Seeded.** With the ensemble, the extreme member on the side is the inside end of the bracket and the warm start. The first target is 10% of the ensemble's extent (its distance from the optimum in u) beyond it, not a
  step from the delta method: the delta and ensemble edges can be close or cross. Then a Newton step on each solved multiplier, 1.25 (level - dnll) / lam, kept within half the ensemble's extent, then Hermite refinement of
  the bracket. A solved end within 2e-3 nats of the level closes it. The member's own dnll is only an upper bound of the profile at its g and is never used for a step.
- **Walk** (`--predict-method walk`, or no ensemble): from the optimum by doubling steps from 1.96 w. Slower, and a step that overshoots can fail; no members are needed.
- **A solve that fails far** (dnll more than twice the level, or no value) is not retried: the next target is bisected back between the last usable point and the failed one. A side is `stuck` when they are within
  0.05 w.
- **Resume.** A side's solves are written as they finish; a relaunch (a preempted ckpt job) rebuilds the bracket from them and runs only what is missing. Only whole solves are kept: a preemption loses the solve in progress.

### What it certifies

The inside end is a proof: a feasible point lies inside. The outside end is as good as the optimizer: a solve that stalls above the constrained minimum gives an upper bound on the profile, so it can look outside when it is
not. The multiplier check and restarts from other members are the practical safeguards. `contains_ensemble` in the result is the check that the exact endpoint is not inside the ensemble's edge; if it is, the two
evaluations (AMICI here, the members' solver) disagree and the endpoint is not a result. The interval is pointwise, conditional on the model structure and on the frozen sigma floors, and is for the model curve.

### Store and cost

The store is the profile's with a tag (`PYANTIGEN_PROFILE_STORE_TAG`, default `exact` here): it takes the untagged store's `floors.pkl` (it refuses to calibrate new ones, which would be another likelihood) and anchors on the
optimum of the fit it was started from; the profile's own store is never written. One AMICI evaluation of a large model is minutes; a side took 1 to 4 hours on one CPU in the Esguerra silk model (18 parameters, about 3 min per
evaluation), 2 or 3 solves per side with the seeded path.
