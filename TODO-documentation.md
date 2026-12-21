# Plan: Sphinx documentation for DIMSWE

## What the repo has now

- **API surface.** `dimswe/` has about 40 modules (~14.5k lines) plus `dimswe/plotting/`. `dimswe/__init__.py` re-exports most modules with `from .x import *`.
- **Docstring coverage is uneven.**
  - The newer elliptic and optimization modules have Google-style docstrings with `Args:` / `Returns:`: `elliptic*.py`, `optimize_common.py`, `optimize_scipy.py`, `timestepping.py`, `meshes.py`, `assembly.py`, `boundary_conditions.py`.
  - The core geometric-mechanics modules have none: `poisson_brackets.py`, `metric_brackets.py`, `hamiltonians.py`, `entropies.py`, `dynamics.py`, `dissipation.py`, `initial_conditions.py`, `operators.py`, `parameters.py`, `output.py`, `diagnostics.py`, `statistics.py`, `logger.py`.
- **Existing prose:**
  - `README.md` (design overview)
  - `workflows/README.md` (long, with anchors)
  - `docs/hessian_vector_products.md` and `docs/hvp_performance_plan.md`
  - `docs/hodge_laplacian.tex` (custom macros such as `\dd`, `\cod`, `\hodge`)
  - `TODO-elliptic.md`, `TODO-hvp.md` and `HANDOFF-hvp-opt.md` (planning notes, not published)
  - Commented `.cfg` files that are effectively the config reference
- **Constraints:**
  - Firedrake can't be pip-installed, so autodoc must either run in the Firedrake container CI already uses or mock Firedrake.
  - Per AGENTS.md, nothing can be built locally; only `py_compile` can be run.
- **Two repo issues to fix first:**
  - `.gitignore` contains unresolved merge-conflict markers (`<<<<<<< HEAD` … `>>>>>>> main`).
  - `auto-test.yml` uses `paths-ignore: 'doc/**'`, but the directory is `docs/`.

## Proposed design

**Tooling.** Sphinx with:
- `sphinx.ext.autodoc` and `autosummary` for the API pages
- `napoleon` to read the existing Google-style docstrings
- `mathjax`, `viewcode` and `intersphinx` (linking to Python, NumPy, SciPy, Firedrake, UFL and PETSc4py)
- `myst-parser`, so the existing Markdown docs are included rather than rewritten
- `sphinx-copybutton`

Theme: `furo` (recommended: simple, good math rendering) or `pydata-sphinx-theme`.

**Layout.** The existing Markdown notes stay in `docs/`; Sphinx goes in a subfolder so it doesn't mix with them:
```
docs/
  sphinx/                    (or docs/source + docs/Makefile)
    conf.py
    index.md
    getting_started.md       install (Firedrake env), run_model.py / plot_model.py, run the tests
    theory/
      geometric_mechanics.md Poisson/metric brackets, Hamiltonians, entropies, the CF/LP/H1 formulations
      hodge_laplacian.md     converted from hodge_laplacian.tex (replaces it; .tex and PDF are deleted)
      hessian_vector_products.md   included from docs/ via MyST {include}
    user_guide/
      configuration.md       one section per cfg block: mesh, model, spatial-discretization, timestepping, elliptic, ...
      time_stepping.md       RK and LieSplit schemes; adjoint, TLM and SOA steps
      forcings.md            physics, DG1 transport, hyperviscosity
      elliptic.md            families, boundary conditions, harmonic forms, solvers, eigenproblems
      optimization.md        scipy methods, gradients and HVPs
      workflows.md           includes workflows/README.md
    api/
      index.rst              grouped autosummary: core model, discretization, time stepping,
                             optimization, elliptic, I/O and diagnostics, plotting, workflows
    developer/
      contributing.md        AGENTS.md conventions, docstring style, how to build the docs
```

**`conf.py` details:**
- Add the repo root to `sys.path`.
- Use `autosummary_generate = True`, generating one page per module (not from the package's `import *` re-exports, which would duplicate everything).
- Set `autodoc_mock_imports = ["firedrake", "ufl", "petsc4py", "pyop2", "FIAT", "finat", "slepc4py", "h5py"]` behind an env flag. Mocking allows quick builds without Firedrake; the CI build runs unmocked in the Firedrake container.
- Port the LaTeX macros from `hodge_laplacian.tex` into `mathjax3_config` so the theory pages can use `\dd`, `\cod` and the rest.
- Include `workflows/` in the API docs. It's a package with `__init__.py`.
- Leave `hamiltonian_neural_odes/` and `ode_adjoint/` out, or put them in a short "legacy" section.
- Exclude the planning notes with `exclude_patterns` (`TODO-*.md`, `HANDOFF-*.md`), and strip any README or workflow-README links to them when the files are included.

## Steps

1. **Housekeeping.** *(done)* Resolve the `.gitignore` conflict and add `docs/_build/` to it. Fix the CI `paths-ignore` to `docs/**`.
   The LaTeX ignore entries stay until step 5, because `hodge_laplacian.tex` and its build artifacts still exist.
2. **Scaffold.** *(done)* Add `conf.py`, `index.md`, a `Makefile`, and a `docs` optional dependency in `pyproject.toml` (sphinx, furo, myst-parser, sphinx-copybutton).
   - Sources are in `docs/sphinx/`, and `make -C docs html` / `make -C docs strict` builds into `docs/_build/`.
   - Mocking is controlled by `DIMSWE_DOCS_MOCK` (`1` = mock, `0` = real imports; when unset, mock only if Firedrake is missing).
   - The intersphinx inventory URLs for Firedrake, UFL and PETSc4py have not been checked yet; check them on the first CI build.
3. **API reference.** *(done)* Write `api/index.rst` with grouped autosummary tables and a custom template that shows members and inheritance. Inheritance matters here because of hierarchies like `BracketBase` → `PoissonBracket` → the concrete brackets.
   - `docs/sphinx/api/index.rst` lists all 54 modules of `dimswe/`, `dimswe/plotting/` and `workflows/` in eight groups. `docs/sphinx/_templates/autosummary/module.rst` gives each module one page: its docstring, summary tables, then the full entries with "Bases:".
   - Stubs are generated into `docs/sphinx/api/generated/`, which is gitignored.
   - Fixed during step 5: the tables first used `:template: module.rst`, which autosummary does not find. It silently fell back to its generic `base.rst`, and the first build had empty module pages. They now use `:template: autosummary/module.rst`.
   - Still open: autosummary resolves `dimswe.plotting.plot_adv_dens`, `plot_elliptic` and `plot_maxwell` to the re-exported functions of the same names. Their pages get the full module entries but no summary tables. Check this on the next build.
   - Left for step 7: many module docstrings cite `TODO-elliptic §x.y`, a file that is not published. Reword those references to point at doc pages.
   - Left for step 7: with `undoc-members`, module-level data such as the solver-parameter dicts in `dimswe/parameters.py` is shown with its full value. Document it or add `:meta hide-value:` where that is noisy.
   - Possible later addition: class inheritance diagrams (`sphinx.ext.inheritance_diagram`), which need Graphviz in the CI image.
4. **Bring in existing prose.** *(done)* Make README sections the overview and getting-started pages, and include `hessian_vector_products.md` and `workflows/README.md` with MyST.
   - New pages: `overview.md`, `getting_started.md`, `theory/hessian_vector_products.md` and `user_guide/workflows.md`. `index.md` now has Introduction / User guide / Theory / Reference toctrees.
   - All existing prose is included, not copied, so each text has a single source. The README has HTML-comment markers (`docs-overview-start`, `docs-overview-end`, `docs-tests-start`) that are invisible on GitHub; renaming or removing them breaks the include.
   - `getting_started.md` is new text (installation, running and plotting a model, the example cfgs, output files) plus the README's "Running the tests" section. `maxwell.cfg` is left out because `model.type: maxwell` is not accepted by `get_model`.
   - Removed references to unpublished files: the README no longer points to `TODO-elliptic.md`, and `docs/hessian_vector_products.md` no longer cites a (nonexistent) `TODO.md`. The two `workflows/README.md` links to `docs/hvp_performance_plan.md` are now absolute GitHub URLs (on `main`), because that planning note is not part of the docs.
5. **Convert the Hodge Laplacian notes.** *(done)* Fully convert `hodge_laplacian.tex` to `theory/hodge_laplacian.md`: a first pass with pandoc, then manual cleanup.
   - Turn sections into headings, equations into `$$ ... $$` / `{math}` blocks with labels, and `\ref`/`\eqref` into MyST cross-references.
   - Turn theorem/definition environments into admonitions, and `booktabs` tables into Markdown/list-tables.
   - Rely on the macros ported into `mathjax3_config`.
   - From then on the web page is the only maintained version. Once the conversion has been checked against the PDF, delete `docs/hodge_laplacian.tex`, `docs/hodge_laplacian.pdf`, and the LaTeX build artifacts (`.aux`, `.log`, `.out`, `.toc`). No PDF download is offered.
   - Point the existing references at the web page instead of `docs/hodge_laplacian.tex`: `README.md:37`, `elliptic.cfg:1` and `workflows/README.md:583`.
   - Remove the LaTeX entries from `.gitignore` (`*.aux`, `*.log`, `*.out`, `*.toc`, `docs/*.pdf`) when the `.tex` is deleted, unless another LaTeX source still needs them.
   - Done by hand (pandoc was not available), from the `.tex` source rather than the PDF: the PDF predates the last edit of the `.tex`.
     - Checks: all 495 math expressions carried over (6 adjusted only for layout), every code name is present, and every `{ref}`/`{eq}` has a matching label.
     - Public code names now link to their API entries.
     - The rendered page has not been checked visually yet.
   - `*.log` stays in `.gitignore`: removing it would expose `.codex/log/codex-login.log`. `*.aux`, `*.out`, `*.toc` and `docs/*.pdf` are removed.
   - References now point to `docs/sphinx/theory/hodge_laplacian.md`. Switch them to the GitHub Pages URL in step 8.
   - The old source is recoverable with `git show 248bd0f:docs/hodge_laplacian.tex`.
6. **Configuration reference.** *(done)* Document each cfg block with its keys, types, defaults and allowed values, using the comments in the root `.cfg` files and the code that reads them. This is probably the most useful new page for users.
   - `docs/sphinx/user_guide/configuration.md` covers every simulation-cfg block, with key, type, default and description. It also has a block-by-model table, the lists of mesh types, initial conditions and elliptic problems, and a "Known limitations" section.
   - Built from a static AST scan of `dimswe/`, `run_model.py` and `plot_model.py`: 114 key paths, with `.get` defaults and the values each key is compared against. Registries and validation code were read by hand. Every key the code reads is documented.
   - Workflow spec files (`runs`, `fixed`, `parameters`, `optimizer`, …) are not repeated; the page links to the workflows guide.
   - Limitations found and documented, not fixed:
     - `model.type: advection` and `maxwell`, the `ce` Hamiltonian, and the `cgtransport` forcing do not work.
       (Later fixed: `advection` is implemented, see TODO-advection-model.md; `cgtransport` is removed, the H1
       dynamics transport the CG tracers themselves.)
     - Eleven 1D initial conditions fail with `NameError` (undefined `params`). (Later fixed: the factory is a
       name -> class table; the Riemann problems still need the `ce` Hamiltonian.)
     - `dt_type: cfl` fails (`Model.get_max_wavespeed` uses an undefined name). (Later fixed, and the
       shallow-water models now use |v| + sqrt(S) and the node spacing, see `dimswe/wavespeeds.py`.)
     - `scale_center_meshfile_coords` has no effect.
     - Some cfg keys are read by no code: `metric_bracket`, `thermo`, `class`, `avf_solver`, `num_avf_quad`, `kgrk2_name`.
   - Keep the page in sync when cfg keys change. It is hand-written, not generated.
7. **Full docstring backfill.** *(done)* Write a module docstring and Google-style docstrings (`Args:` / `Returns:` / `Raises:`) for every public and nontrivial private function, class and method in `dimswe/`, `dimswe/plotting/` and `workflows/`. AGENTS.md requires this anyway. Put the math in `.. math::` blocks, and add a package docstring for `dimswe`.
   Work in this order, one module per change, checking each with `py_compile`:
   1. Core geometric mechanics: `operators.py`, `poisson_brackets.py`, `metric_brackets.py`, `hamiltonians.py`, `entropies.py`, `dynamics.py`, `dissipation.py`, `models.py`, `variables.py`.
   2. Discretization and physics: `transport_operators.py`, `ufl_helpers.py`, `initial_conditions.py`, `physics.py`, `positivity.py`, `topology.py`, `bernstein.py`.
   3. Infrastructure: `parameters.py`, `output.py`, `diagnostics.py`, `statistics.py`, `logger.py`, `numpy_helpers.py`, `profiling.py`.
   4. Plotting: `dimswe/plotting/*`.
   5. Workflows: `workflows/*.py`.
   6. Completing the partially documented modules: `timestepping.py`, `optimize_common.py`, `assembly.py`, `meshes.py` and the `elliptic*` modules.

   - Done: all 57 modules of `dimswe/`, `dimswe/plotting/` and `workflows/` now have module, class and function docstrings (423 added, most by four parallel subagents, all reviewed afterwards).
     - Checks: static scans (no imports) show no missing docstrings, a clean reST lint, and an unchanged AST outside the docstrings.
     - Plan references (`TODO-elliptic §x.y`, `docs/hvp_performance_plan.md`, "plan item A3") are removed from all docstrings; comments keep theirs.
     - `parameters.py` dicts are documented with `#:` comments and `:meta hide-value:`.
     - Not yet confirmed by a Sphinx build.
   - Bugs found while documenting (documented, not fixed). `docs/sphinx/known_bugs.md` is now the maintained, published list (it also covers the bugs found for the theory pages); remove entries there as they are fixed:
     - `initial_conditions.py`:
       - eleven `get_advdens_initcond` branches use the undefined `params` (fixed);
       - the unknown-name error path reads `parameters['initial-condition']` (missing "s"), here and in `get_maxwell_initcond` (fixed);
       - `IsolatedVortices.get_value` uses unset attributes;
       - `GeostrophicTurbulence`, `GravityWave` and `Galewsky` have no `get_value`.
     - `timestepping.py`: `KGRK2`, `KGRK3`, `SOMEDIRK` and `SOMEIMPLICITRK` assign the undefined `SOMETHING`. (Fixed: the Kinnmark–Gray methods are implemented as `KG32`, `KG52`, `KG53`, `KG64`; the four placeholders are removed.)
     - `transport_operators.VVLieDerivative` returns the unassigned `expr`.
     - `entropies.EmptyEntropy.compute_total_entropy` has no `self`. (Fixed: it returns a zero entropy density.)
     - `models.Model.get_max_wavespeed` uses an undefined `name`, and the `advection` model type refers to an undefined class.
       (Both later fixed in TODO-advection-model.md step 2.)
     - `plotting/plot_maxwell.py` calls the unimported `get_initial_condition` and `get_dynamics`.
     - Not implemented: `linear_rhs` of `ThreeWayPhysics`, `DG1LimiterTransport` and `Hyperviscosity` (and other `compute_dfdx_linear` methods); `upwind_v: false` in the CF bracket; 3D H1 diagnostics; the metric bracket classes (placeholders).
     - Dead code: logging after `return` in the two dynamics `rhs` methods, and code after `raise` in `AdvDensCF_H1_Dynamics.linear_rhs`.
   - Done ahead of step 7, after the first real build (Sphinx 9.1.1, 142 warnings): fixed the reStructuredText markup of the flagged docstrings in 19 files of `dimswe/` and `workflows/`. Only markup changed: blank lines around lists, `::` literal blocks for formulas and tables, and ``` `` ``` literals around `|x|` and `*x`. The code is unchanged (AST comparison).
   - Keep that style for new docstrings, since the strict build fails on these warnings: formulas in ``` `` ``` or `.. math::`, a blank line before and after every list, and tables as literal blocks.
   Only docstrings and comments change; no behavior changes. Where the code has questions (for example the `#WHY IS SV LIE DERIVATIVE FAILING?` notes), leave them as they are and record them rather than "fixing" them.
   - Added after step 7: theory pages `theory/metriplectic.md` (CF and LP brackets, variable sets, Hamiltonians, transport operators) and `theory/advdens_h1.md` (H1 model, split form, hyperviscosity, DG1 transport), written from the code, and the `known_bugs.md` page. Then `theory/time_stepping.md` (semi-discrete system, explicit RK tableaux, LieSplit, adjoint / tangent-linear / second-order adjoint steps, solver and stage-reuse implementation) and `theory/optimization.md` (objective and optimization types, reduced problem, discrete adjoint gradient, tangent-linear model, HVPs, implementation and reuse, scipy methods, steady-state optimization, verification).
8. **CI.** *(done)* Add `.github/workflows/docs.yml`, running in the same Firedrake container as the tests:
   - Run `sphinx-build -W --keep-going -b html` so warnings fail the build.
   - On pull requests: build only, and upload the HTML as an artifact for review.
   - On pushes to `main`: build, then deploy with `actions/upload-pages-artifact` + `actions/deploy-pages`, with `permissions: pages: write, id-token: write` and a `github-pages` environment.
   - One-time manual setup: in the repository settings, set Pages → Source to "GitHub Actions".
   - Run `-b linkcheck` on a weekly schedule, not on every push.
9. **Tests.** *(done)* AGENTS.md asks for an integration test for new pipeline paths, so add `tests/integration/test_docs_build.py`. It builds the docs with mocked imports and is skipped if Sphinx isn't installed, which catches broken autodoc imports and cross-references.
   - `.github/workflows/docs.yml` has three jobs. `build` runs in the Firedrake container with real imports and `sphinx-build -W`, then the mocked-build test, then uploads the HTML (an artifact on PRs, the Pages artifact on `main`). `deploy` publishes with `actions/deploy-pages`. `linkcheck` runs weekly or on demand with mocked imports and skips links into the repository.
   - `tests/integration/test_docs_build.py` (marked `integration`, `slow`) copies `docs/` to `tmp_path`, symlinks the code, and builds with `DIMSWE_DOCS_MOCK=1` and `DIMSWE_DOCS_NO_INTERSPHINX=1` in a subprocess. It asserts that module pages have autodoc entries, and is skipped without the `docs` extra. The `Auto test` jobs don't install Sphinx, so it runs in `docs.yml`.
   - Neither has been run yet (no Sphinx here). Pages is enabled at https://amdis-snl.github.io/DIMSWE/, and the three Hodge Laplacian references (README, `elliptic.cfg`, `workflows/README.md`) now point to `theory/hodge_laplacian.html` there.

## Decisions

- **Hosting.** GitHub Pages, deployed from CI (step 8). No Read the Docs.
- **Docstring backfill.** Full backfill of every module in `dimswe/` and `workflows/` is in scope (step 7), not a follow-up.
- **Hodge Laplacian notes.** Fully converted to a web page (step 5), which becomes the only maintained version. The `.tex`, the PDF and the LaTeX build artifacts are dropped.
- **TODO and HANDOFF files.** Kept out of the documentation: `TODO-*.md` and `HANDOFF-*.md` are not included or linked, and `conf.py` lists them in `exclude_patterns`.

## Verification note

Nothing can be built locally under the AGENTS.md rules, so the first real Sphinx build happens in CI. Locally only `py_compile` can check the new Python.
