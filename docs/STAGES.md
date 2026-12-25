# Running a fit and its profile in stages

An AMICI fit, its multi-start and its profile are long, so the engine runs each as a **stage** that does one piece of the work, writes its files, and can be run again with the same command: a stage that was killed or timed out resumes, and a stage that is finished is skipped. A stage is chosen by environment variables read by the engine. The engine does not submit jobs and does not know which scheduler runs it; whatever launches the processes (a shell loop, Slurm, another scheduler) sets the variables and starts `Model_run.py --optimize <problem> --backend amici`.

This page lists the variables and the order of the stages. The details of each stage are in the docstring of the module named in the table.

## Order

```
fit          Model_run.py --optimize P --backend amici                      (one process)
multistart   PYANTIGEN_MULTISTART=<i>         for i in 0 .. n_starts-1       (one process each)
             PYANTIGEN_MULTISTART=collect                                   (after the starts)
re-fit       the fit stage again, from the best start (how a project asks for it is in its Model_run.py)
FIM          PYANTIGEN_PROFILE_MODE=fim
profile      PYANTIGEN_PROFILE_SIDE=<task>    for task in 0 .. 2k-1         (one process each)
             PYANTIGEN_PROFILE_MODE=collect                                 (after the sides)
rounds       PYANTIGEN_PROFILE_RECHECK=continue | polish | rewalk           (one side per process), then a collect
```

`k` is the number of free parameters. Task `2*i` is parameter `i` upward, task `2*i+1` downward.

## Variables

| Variable | Values | Effect | Module |
|---|---|---|---|
| `PYANTIGEN_MULTISTART` | `<i>` or `collect` | In the fit stage of an LM spec: fit from start `i` and write `start_<i>.json`, or fit nothing, read every start, and write `best.json`, `multistart_report.json` and `waterfall.png`. Start 0 is always the spec's own x0. | `Multistart_amici` |
| `PYANTIGEN_PROFILE_SIDE` | task id | Profile one side (parameter and direction) in this process. Unset: every side in turn. | `Profile_amici` |
| `PYANTIGEN_PROFILE_MODE` | `walk` (default), `pins`, `fim`, `collect` | `walk`: the profile protocol. `pins`: a fixed grid. `fim`: only the Fisher information at the optimum. `collect`: evaluate nothing, assemble the report from what the sides left. | `Profile_amici` |
| `PYANTIGEN_PROFILE_RECHECK` | `continue`, `polish`, `rewalk` (any other non-empty value: the engine's default recheck) | The refinement round a side is run through, or, with `PYANTIGEN_PROFILE_MODE=collect`, the collect that reads the recheck files. | `Profile` (`recheck`), `Profile_continue`, `Profile_polish`, `Profile_rewalk` |
| `PYANTIGEN_PROFILE_BACKFILL` | `n` | Adds the optional last pass: `n` converged points wanted inside the level on each side. | `Profile_amici` |
| `PYANTIGEN_UNFINISHED_FILE` | a path | The multi-start and the profile collect write the task ids they still need, as a comma list for an array, to `unfinished.txt` in the stage's directory and also to this file. An empty file means done. | `Unfinished` |
| `PYANTIGEN_SKIP_WALD` | any non-empty value | With the AMICI profile backend, do not compute the Wald Hessian (the AMICI profile does not use it). | `Optimize` |
| `PYANTIGEN_SIGMA_FLOOR` | `fixed` | The objective of an LM fit is the known-sigma form `const + 0.5 r.r`, which needs every sigma fixed. | `Fit_lm` |
| `PYANTIGEN_PROFILE_BACKEND` | `amici` | Exported by the engine itself from the requested backend (`Backend.export_profile_backend`); not set by hand. | `Backend` |

## What the stages share

- **One objective for every process of a stage.** The noise floors are calibrated against the point a process evaluates first, so a stage calibrates them once (in the first process), writes them to `floors.pkl`, and every other process loads that file, so the values of different tasks are values of the same function. Each record carries the file's stamp and `collect` ranks only records that carry it.
- **Resumable.** Every unit of work (a start, a side) writes its own files and a `.done` flag when a pass finishes. Running the same command again continues it.

## The multi-start gate and the refinement rounds

- After a multi-start `collect`, `multistart_report.json` has `better_than_start_0` and `gain_over_start_0`. A winner more than `BETTER_NATS` (0.05) below start 0 is a better optimum than the registry's; its parameters are in `best.json`. Promoting them (into the spec's x0 or the project's registry) is left to the caller.
- `Profile_rounds` reads a finished store and says which round each side needs next (`continue`, then `polish`, then `rewalk`) and which sides need it (`side_state`, `scan`, `decide`, `table`). It writes nothing; running the round is the caller's job.

See also `docs/MULTISTART.md` (starts, search radius, samplers) and `docs/BACKENDS.md`.
