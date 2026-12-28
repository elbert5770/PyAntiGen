# PyAntiGen vs. PEtab

Comparing **PyAntiGen** and **PEtab** is slightly different from comparing PyAntiGen and PySB, because they occupy different layers of the stack:

- **PEtab** is a **tool-agnostic community standard** (a YAML manifest + flat TSV tables paired with an SBML or PySB model) for *specifying* a parameter estimation problem so any compatible toolbox (pyPESTO, AMICI, parPE, PEtab.jl, COPASI, d2d, pyABC) can solve it identically. It does **not** build models or run simulations itself.
- **PyAntiGen** is an **end-to-end Python framework** spanning model generation (`pyantigen.generate`), experimental study design (`pyantigen.study`), and simulation/inference (`pyantigen.engine`). Its direct counterpart to PEtab is **`pyantigen.study` + `Optimization`**—which was explicitly designed to overcome PEtab's table bloat and clinical-study limitations ([`V2_DESIGN.md`](V2_DESIGN.md)) while still offering **PEtab v2 export** ([`Petab_export.py`](../pyantigen/engine/Petab_export.py)).

---

## Side-by-Side Comparison

| Dimension | PyAntiGen (v2) | PEtab (v1 & v2) |
| :--- | :--- | :--- |
| **Role / Scope** | Full-stack framework: model authoring + study design + RoadRunner/AMICI simulation, optimization, identifiability, prediction UQ, population kinetics | Interchange specification & validation format (`petab` Python/R libs); relies on external tools for modeling, solving, and inference |
| **Model Authoring** | Built-in OO Antimony/SBML generator with compartment rate scaling and isotope expansion | Out of scope — references an external SBML model (v1) or SBML/PySB/etc. (v2) |
| **Design Representation** | Factored Python API serialized to canonical JSON (`studies/<name>.json` + `optimizations/<name>.json`) | Relational TSV tables (`parameters`, `conditions`, `observables`, `measurements`, plus v2 `experiments`) linked by `problem.yaml` |
| **Scaling on Factorial Designs** | **Sum of factors:** level attributes written once; `simulate_all()` stored as a generator. A Froehlich-2018-sized cross (290 × 33 = 9,570 sims) is **537 KB** (~34× smaller; [`design.py`](../pyantigen/study/design.py), [`V2_DESIGN.md`](V2_DESIGN.md)) | **Product of factors:** flat condition rows repeat shared attributes (e.g., Froehlich 2018's `experimentalCondition` table is 9,570 rows × 147 cols ≈ 17–18 MB) |
| **Paper / Study vs. Fit** | Explicitly decoupled: a `Study` is one publication (with DOI and all its assays); an `Optimization` pulls selected assays from one or more studies | Coupled per archive: one PEtab problem bundles a specific set of measurements, parameter bounds/estimates, and condition mappings |
| **Contrasts & Baseline Observables** | First-class within-subject paired `Contrast` (`ratio_pct`, `diff` for crossovers) and dynamic `% of baseline` (`Obs.of_baseline`) in [`assay.py`](../pyantigen/study/assay.py) | Single-condition observables (`observableFormula`, `noiseFormula`); cross-arm ratios/contrasts or dynamic baselines are awkward or require model workarounds |
| **Dosing Events & Forcings** | Python event generators, pre-equilibration caching, and single-compile parameterized piecewise forcing templates | v1: pre-equilibration + static condition overrides; **v2** adds `experiments.tsv` for multi-period timed events, while arbitrary forcing curves still live in the model |
| **Noise Models & Priors** | Per-point SD columns, pooled block sigmas, LOESS-calibrated fixed `sigma_floor`, plus normal/log-normal/Laplace/one-sided priors ([`Optimize.py`](../pyantigen/engine/Optimize.py), [`Analytic_gradient.py`](../pyantigen/engine/Analytic_gradient.py)) | Standardized normal/Laplace noise models (`noiseFormula`, `noiseParameters`, linear/log/log10 scales) and expanded Bayesian parameter priors in v2 |
| **Population / Hierarchical Kinetics** | First-class `Subject` covariates, periods, and built-in ITS / ITS-EM population estimation ([`POPKINETICS.md`](POPKINETICS.md)) | Focused on fixed-effects / pooled or condition-specific parameters; no native hierarchical NLME / random-effects layer |
| **Provenance & Protocol Metadata** | Built-in `doi`, dataset `source`, append-only `remarks.json`, UCUM `Q` units, `Reagent` & `Potency`, SHA-256 study fingerprints, and `pyantigen_version` stamps ([`PROTOCOL_LAYER.md`](PROTOCOL_LAYER.md)) | Minimal schema-level provenance; relies on external packaging (e.g., COMBINE archives / OMEX) |
| **Ecosystem Portability** | Native to PyAntiGen's RoadRunner/AMICI engine, with **PEtab v2 export** ([`Petab_export.py`](../pyantigen/engine/Petab_export.py)) | **Broadest portability** across Python (`pyPESTO`, `AMICI`, `pyABC`), Julia (`PEtab.jl`), C++ (`parPE`), MATLAB (`d2d`), R (`dMod`), and COPASI |

---

## Key Similarities

1. **Model–Data Separation:** Both keep the core dynamical equations (SBML/Antimony) clean and separate experimental perturbations, observable formulas, noise models, and parameter bounds/scales into a dedicated problem layer.
2. **Multi-Condition Likelihood Semantics:** Both model multi-experiment calibration with pre-equilibration, linear/log parameter scaling, per-datapoint or formula-based noise, and standard priors (normal, log-normal, Laplace). PyAntiGen explicitly aligns several of its likelihood and prior definitions with PEtab conventions.
3. **Shared Numerical Backbone:** Both target **AMICI** and **pyPESTO** for compiled C++ ODE integration and exact analytic sensitivities, and PyAntiGen can emit **PEtab v2** archives (`problem.yaml` + `parameters.tsv`, `conditions.tsv`, `experiments.tsv`, `observables.tsv`, `measurements.tsv`).

---

## Key Differences

1. **Interchange Format vs. Integrated Authoring & Inference Toolchain**
   - PEtab is designed to be *read by many solvers*—it intentionally stays declarative, tabular, and minimal.
   - PyAntiGen is designed to be *authored and operated in daily research*—using Python loops/functions, `describe()` summaries, validation, Slurm-ready AMICI multistart/profiling/exact-prediction workflows, and RoadRunner plotting in one cohesive package.

2. **Factored Study Design vs. Flat Cartesian Tables**
   - In PEtab, every unique combination of subject/cell line and treatment becomes a full row in `conditions.tsv`, duplicating shared covariates and blowing up file size and maintenance burden on factorial designs.
   - PyAntiGen's `pyantigen.study` stores factor levels once and records simulation *generators* (`simulate_all`), keeping designs compact, diffable, and reusable across multiple `Optimization` fits—each pinned to a study's SHA-256 fingerprint.

3. **Clinical/Preclinical Study Mechanics**
   - Real PK/QSP studies routinely measure **within-subject crossover contrasts** (drug vs. vehicle in the same animal/patient), **percent-of-baseline** curves, **pooled empirical noise floors**, and **inter-individual variability (ITS/ITS-EM)**. PyAntiGen models these natively; PEtab's per-condition measurement table has no native concept of paired cross-simulation contrasts or hierarchical random effects.

4. **Cross-Ecosystem Longevity & Benchmarking**
   - Because PEtab is a community standard backed by a wide benchmark collection and multi-language tooling, a PEtab problem can be handed off to collaborators running Julia, MATLAB, R, or C++ HPC solvers (`parPE`) without adopting any single framework.

---

## How They Fit Together

PyAntiGen and PEtab are **more complementary than mutually exclusive**:

- **Use PyAntiGen** as your primary workspace for developing compartmental PK/QSP/tracer models, curating multi-paper studies with paired contrasts and protocol provenance, and running integrated identifiability, prediction-band, and population analyses.
- **Use PEtab** (directly, or by exporting from PyAntiGen via `export_petab` in [`Petab_export.py`](../pyantigen/engine/Petab_export.py)) when publishing a standardized, solver-agnostic supplement, contributing to community benchmarks, or delegating optimization/MCMC to external tools like `PEtab.jl`, `parPE`, `COPASI`, or `pyABC` (keeping in mind that PyAntiGen-specific features like paired contrasts, LOESS noise floors, or population ITS do not map 1-to-1 into standard PEtab).
