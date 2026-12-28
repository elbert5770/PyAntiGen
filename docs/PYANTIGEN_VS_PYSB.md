# PyAntiGen vs. PySB

**PyAntiGen** and **PySB** both let researchers write biological models as modular Python programs rather than hand-coding ODEs or raw XML, but they solve fundamentally different modeling problems and cover different slices of the modeling workflow.

- **PySB** is a **rule-based modeling DSL** embedded in Python, built primarily for **intracellular biochemical signaling** where protein-site combinatorics make writing explicit reactions intractable. It focuses on model specification, compilation (to BNGL/Kappa), and simulation, leaving study design and inference to external tools.
- **PyAntiGen** is an **end-to-end compartmental modeling, study-design, and inference framework** compiling to **Antimony/SBML**, tailored to **PBPK, QSP, and stable-isotope tracer kinetics** (e.g., SILK). Alongside declarative model generation, it ships a full simulation, parameter-estimation, identifiability, prediction-uncertainty, and population-kinetics engine.

---

## Side-by-Side Comparison

| Dimension | PyAntiGen (v2) | PySB |
| :--- | :--- | :--- |
| **Core Paradigm** | Explicit reaction- and compartment-based OO modules ([`module_base.py`](../pyantigen/generate/module_base.py), [`pyantigen.py`](../pyantigen/generate/pyantigen.py)) | Site-graph **rule-based** DSL (`Monomer`, `Rule`, `Parameter`, `Observable`, macros) |
| **Primary Domain** | Multi-compartment physiology, PBPK/QSP, clinical/preclinical dosing studies, isotope tracer kinetics | Intracellular signaling cascades, multi-site protein modification, receptor complex assembly |
| **Combinatorial Scaling** | Parallel **isotope/tracer expansion** (`isotopes=[...]`) across reactions; explicit compartment networks | **Pattern-based rules** expanded by BioNetGen network generation, or avoided entirely via network-free simulation |
| **Intermediate / Export Formats** | **Antimony** text → **SBML**; **PEtab v2** export ([`Petab_export.py`](../pyantigen/engine/Petab_export.py)) | **BNGL** (BioNetGen) and **Kappa**; exporters for SBML, MATLAB, Mathematica, StochKit, ODEs |
| **Compartments & Rate Semantics** | First-class physiological scaling in [`rate_laws.py`](../pyantigen/generate/rate_laws.py): `MA`/`RMA` (auto-multiplied by compartment volume `V`), `UDF`/`BDF` (volumetric flow `[volume/time]`), custom conc/amount rates; UCUM quantities `Q` in [`PROTOCOL_LAYER.md`](PROTOCOL_LAYER.md) | Hierarchical 2D/3D compartments (`Compartment` with parent/membrane nesting following cBNGL volume/surface conventions) |
| **Simulation Backends** | Deterministic ODEs only: **Tellurium / libRoadRunner** (fast startup, plotting) and **AMICI** (compiled C++, exact analytic sensitivities) — see [`BACKENDS.md`](BACKENDS.md) | Deterministic ODEs (`ScipyOdeSimulator`, BNG ODE, GPU `CupSodaSimulator`), **stochastic SSA** (BioNetGen/StochKit), and **network-free** stochastic (NFsim, KaSim) |
| **Inference, Identifiability & UQ** | **Built-in (`pyantigen.engine`)**: multi-start LHS/Sobol, Nelder-Mead, DE, bounded LM w/ AMICI gradients, profile likelihood (multimodal-aware, checkpointed), FIM, SALib Sobol sensitivity, ensemble & exact prediction profile likelihood ([`PREDICTION.md`](PREDICTION.md)), and ITS / ITS-EM population kinetics ([`POPKINETICS.md`](POPKINETICS.md)) | **External ecosystem**: pairs with PyDREAM (Bayesian MCMC), SimplePSO, pyPESTO, or custom SciPy pipelines |
| **Experimental / Study Design** | **First-class (`pyantigen.study`)**: DOI-linked `Study`, `Factor`, `Subject`, `Protocol`, `Assay`, paired `Contrast`, `Reagent`, `Optimization`, factored JSON with SHA-256 fingerprints ([`V2_DESIGN.md`](V2_DESIGN.md)) | Not built-in; conditions, dosing events, and multi-study likelihoods are written in user code or managed externally (e.g., PEtab) |
| **Workflow Style** | Opinionated project scaffold (`pyantigen-create`), CSV/JSON artifacts, HPC/Slurm array support ([`README.md`](../README.md)) | Lightweight Python library imported freely into notebooks or scripts |

---

## Key Similarities

1. **Models as Modular Python Programs:** Both replace monolithic equation files with reusable Python constructs (`PyAntiGenModule` subclasses vs. PySB macros/functions) that can be parameterized, looped over, tested, and version-controlled.
2. **Compiler / Front-End Architecture:** Neither reinvents numerical ODE solvers. Both compile high-level Python definitions into standard domain representations (Antimony/SBML vs. BNGL/Kappa/SBML) and hand off integration to specialized backends.
3. **Automatic Registration & Boilerplate Reduction:** Both register components into a model state automatically to eliminate repetitive species, compartment, and reaction wiring.
4. **SBML & Scientific Python Interoperability:** Both export to SBML and sit squarely on top of NumPy, SciPy, and Matplotlib.

---

## Key Differences

1. **Rule-Based Combinatorics vs. Compartmental Transport & Tracers**
   - PySB's signature strength is **site-graph pattern matching**: a single rule like `Rule('bind', A(b=None) + B(a=None) | A(b=1) % B(a=1), kf, kr)` can automatically expand into hundreds or thousands of microstate species across arbitrary binding/modification states.
   - PyAntiGen does not model molecular binding sites or graph rewriting. Instead, it abstracts **organ/compartment physiology**—explicitly distinguishing volumetric mass-action reactions (`MA`/`RMA`) from inter-compartmental convective/diffusive flows (`UDF`/`BDF`), handling dosing events and parameterized piecewise forcings, and automatically duplicating reaction networks across isotope labels.

2. **Model-Specification Library vs. Full-Stack Research Pipeline**
   - PySB is deliberately focused on *building and simulating* models. Experimental protocols, multi-paper datasets, noise models, profile likelihoods, and population estimation live outside PySB.
   - PyAntiGen (especially v2) treats **the study and statistical inference as first-class abstractions**. Its `pyantigen.study` layer separates a paper's experimental design (`Study`, `Protocol`, `Assay`, paired within-subject `Contrast`, `Reagent`) from any particular fit (`Optimization`), avoiding the combinatorial table bloat of flat PEtab condition tables, while `pyantigen.engine` handles everything from multi-start AMICI optimization through exact prediction profile likelihood and SAAM-style ITS / Laplace-EM population kinetics.

3. **Stochastic & Network-Free vs. Deterministic Sensitivity-Driven Inference**
   - PySB supports **discrete stochastic** (SSA, StochKit) and **network-free** (NFsim, KaSim) simulations, which are essential for low-copy-number cellular processes or infinite polymer/complex networks.
   - PyAntiGen is strictly **deterministic continuous-time** (RoadRunner + AMICI), investing heavily in fast C++ forward sensitivities, pre-equilibration caching, piecewise forcing templates, and likelihood-based identifiability diagnostics rather than stochasticity.

---

## When to Choose Which

- **Choose PyAntiGen** when building multi-compartment **PK/PD, PBPK, QSP, or isotope-tracer ODE models** calibrated against multi-arm or multi-paper clinical/preclinical datasets, especially when you want integrated **frequentist identifiability** (profile likelihood, FIM, prediction bands), **population kinetics (ITS/ITS-EM)**, and reproducible study provenance out of the box.
- **Choose PySB** when modeling **intracellular signaling or macromolecular assemblies** with combinatorial binding/post-translational states, when you need **stochastic or network-free simulation** (SSA, NFsim, Kappa), or when you prefer a minimal modeling library to plug into your own Bayesian (e.g., PyDREAM) or custom analysis pipeline.
- **Overlap / Interop:** Because both export **SBML** (and PyAntiGen exports **PEtab v2**), a model generated in PySB can in principle be exported to SBML/Antimony and analyzed downstream with RoadRunner, AMICI, or pyPESTO—though without PyAntiGen's native study-layer and module abstractions.
