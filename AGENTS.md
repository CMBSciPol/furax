# Furax repository

Python, JAX, linear operator framework, CMB mapmaking.

## Writing for human readers

Write every code comment, piece of documentation, PR description, and GitHub issue for its eventual reader - furax developer or library user, i.e., scientist - not for the current conversation. Determine the reader's purpose and likely questions privately; do not add an audience-analysis section to the artifact. Before finishing, reread each change as that reader and remove or explain anything that would surprise or confuse them.

Base public-facing text on the final code, complete final diff, relevant issue, and verified evidence. Explain the observable behavior or problem before implementation details. Use established technical terminology and the actual names of types, functions, files, and invariants.

Do not mention discarded alternatives, intermediate edits, private instructions, tool usage, branch or draft status, local test commands, or session history. Do not describe reverted changes as part of the final change. The options weighed for a choice, and the attempts that were dropped, are the exception: their place is the issue and its comments (see Issues).

Preserve useful human-written comments unless the code change makes them inaccurate.

In replies to the user, do not write LaTeX unless they explicitly ask for it: write mathematics with Unicode, which the terminal renders — operators and relations (×, ≈, ∈, ∘, Σ), and the subscript and superscript blocks for indices and exponents: Σᵢ Hᵢᵀ N⁻¹ Hᵢ, xₙ₊₁, scanₖ, never `H_i^T`, `x_{n+1}` or `scan_K`. The blocks cover digits, ₊₋₌₍₎, most lowercase letters and ᵀ but no capitals; when a capital index is the convention, keep it and write an underscore followed by a small capital (shard_ᴅ, scan_ɢ, vmap_ᴋ) rather than switching to lowercase. Docstrings are the exception, their `$…$` math is rendered by the docs site.

## Commands

- `uv run path/to/script.py|command`: Run a Python file/snippet using the project environment
- `uv add <package>`: Add a new dependency to the project
- `uv remove <package>`: Remove a dependency from the project
- `uv run pytest -n auto`: Run the test suite in parallel (except distributed and in-subprocess)
- `uv run pytest -v`: Run the test suite serially
- `uv run pytest path/to/test.py -v`: Run a single test file
- `uv run pytest path/to/test.py::TestClass::test_method -v`: Run a single test
- `uv run prek run`: Run pre-commit hooks (staged files)
- `uv run prek run -a`: Run pre-commit hooks (all files)
- `uv run prek ruff-check`: Run linting hook
- `uv run prek ruff-format`: Run formatting hook
- `uv run prek ty`: Run type-checking hook

## Guidelines

- Before adding a new operator or test, read an existing one in the same module and mirror its patterns.
- Always run `uv run prek --files <files>` when you are done with your task, and address errors.
- Naming: `PascalCase` for classes/operators (e.g. `BeamOperator`), `snake_case` for functions/variables. Single-quote strings, 100-char lines (enforced by ruff).
- Use comments purposefully. Do not narrate code. Explain invariants and unusual patterns.
- Imports at top of file. Valid exceptions: circular imports, lazy loading.
- Use jaxtyping annotations, e.g. `Inexact[jax.Array, 'dim1 dim2']`
  - for uni-dimensional arrays, prepend a space to the start of the shape (e.g. `Float32[jax.Array, ' x']`) to turn Ruff F821 error (undefined name) into F722 (syntax error in forward annotation, ignored)
  - Enable runtime checks with beartype: `uv run pytest --jaxtyping-packages=furax,beartype.beartype(...)` (commented config in `pyproject.toml`)
- Prefer `furax.tree` over `jax.tree` and `jax.tree_util`. In particular use the elementwise helpers (`tree.add`, `tree.sub`, `tree.mul`, `tree.dot`, `tree.zeros_like` etc.) instead `jax.tree.map(jnp.add, ...)` and friends.
- Call operators directly (`op(x)`), not `op.mv(x)`. Reserve `mv` for the method definition in an operator subclass.
- Use new-style typed key arrays `jax.random.key()` instead of legacy uint32 `jax.random.PRNGKey()`.
- Order the methods of a class, and the functions of a module, so the file reads top-down from interface to implementation: dunder methods first, then the public ones, then the private helpers, each helper placed after the code that calls it (callers before callees). A helper shared by several callers goes after the first of them. This applies to new code; do not reorder existing code just to comply.

### Docstrings

Use Google-style docstrings. Docs site renders via mkdocstrings/griffe, so a few conventions matter:

- Section bodies must be indented **under** the header (`Args:` at 4 → entries at 8). `name (type): description`.
- Use `Examples:` (plural) for code examples. Singular `Example:` becomes an admonition with no `pycon` syntax highlighting.
- A `>>>` console block must be preceded by a **blank line** when prose comes before it, but **not** directly after the section header (ruff `D412`).
- Code spans take single backticks: `n_blocks`, not ``n_blocks``. Docstrings render as markdown, so the reST double-backtick form buys nothing.
- Math: `$inline$` / `$$display$$`. Cross-reference symbols with autorefs: ``[`OtherClass`][]``.
- Docstrings are public API documentation, written for humans. Follow the "Writing for human readers" guidance. Keep docstrings short but precise: what the code does, what the arguments mean. Do not include implementation details, or references to repo Markdown files, design notes, git history, or external directories.

```python
def foo(x: Float[jax.Array, ' n'], scale: float = 1.0) -> Float[jax.Array, ' n']:
    r"""One-line summary ending with a period.

    Longer description if needed. Math renders inline: $y = \text{scale} \cdot x$.
    Reference another operator with [`DiagonalOperator`][].

    Args:
        x: Input vector.
        scale: Multiplicative factor.

    Returns:
        The scaled vector.

    Examples:
        Some prose before the snippet.

        >>> foo(jnp.ones(2), scale=2.0)
        Array([2., 2.], dtype=float32)
    """
```

## Public API

A public symbol is complete when it is exported from the `__init__.py` of its package and listed in its `__all__`, documented by its docstring, tested and entered in the changelog.

## Issues

The implementation choices are made in the issue: it states the problem, the options weighed and the one that is retained, with the reasons.

When a change needs a decision that is the human's to take (see When to ask first), create an issue that explains the pros and cons of each option: the decision is taken there.

An attempt that was dropped without being the subject of a decision goes in a comment of the issue or of the pull request.

## Branches

Create a branch from `origin/main`, after a `git fetch`: the local `main` may be behind. Leave alone the branches, the worktrees and the untracked files that are not yours.

## Committing

The pre-commit hooks run on every commit and are the same checks the CI runs, so a commit that fails them would fail the CI too. Fix the findings rather than bypassing them with `--no-verify`.

Before committing, `git add` each file that is meant to be committed — by path, never `git add -A`, which would sweep in unwanted files — then run `uv run prek run`: it checks the staged files only, exactly as the commit hook will, and is far cheaper than a full sweep. A file git does not know yet is checked by nothing, so new files must be added first. The CI runs the hooks on the whole tree (`uv run prek run --all-files`).

Format the commit message with Conventional Commits:

`<type>[(<scope>)]: <description>`

- type: feat, fix, docs, style, refactor, perf, test, build, ci, chore, revert
- scope: optional, lowercase, the affected module/package
- description: imperative mood, no period
- The whole subject line, type and scope included, stays under 72 chars
- Add `BREAKING CHANGE:` in the footer for breaking changes

## Pull Requests

- A pull request carries one change: a defect met on the way, unrelated to it, goes in an issue of its own.
- Create it with the GitHub CLI: `gh pr create --base <target-branch> --head <source-branch> --title <title> --body <description>`. The title follows Conventional Commits (see Committing). The description links the issue that the pull request closes (`Closes #<number>`): the implementation choices are there and are not repeated.
- A PR branch carries a single commit. Before pushing to it, squash the branch (e.g. `git reset --soft origin/main && git commit`) and force-push with `--force-with-lease`. This is the one case where force-pushing is expected; it never applies to `main`.
- The commit message and the PR description describe the final change as a whole, the way it will read in `main`'s history: subject = PR title, body = what changed and why. Rewrite them when the change evolves; do not narrate review rounds or superseded versions.
- After each push, follow the CI with `gh pr checks <number> --watch` and fix what fails.
- Never merge a pull request unless instructed to do so, and never push to `main`.
- Once a pull request is merged, remove the local branch and the associated worktree, then switch to `main` and pull the changes.

## Documentation

A change carries the documentation it makes untrue, in the same pull request, and every revision pushed to it keeps the two in step: never a follow-up. That is the docstrings, `README.md`, the pages under `docs/` and the changelog.

A limit is stated as it stands today, in the present tense, with the issue that will lift it when there is one.

## Changelog

Register every user-visible change in `docs/development/changelog.md` under `## [Unreleased]` before opening the PR.

- One bullet per change, one line, ending with the PR number, e.g. `(#204)`. Match the brevity of the entries already in the file: say what changed, not why or how.
- Name the public symbol in backticks when the change has one.
- A bug fix goes under `### Fixed`, a deliberate change of behaviour under `### Changed`.
- Use `**Breaking:**` for breaking changes.
- Use nested bullets only when enumerating parts of one change a user may need to act on, such as a table of renames. Rationale, derivations, measurements and internals belong in the pull request body or API docs, not here.
- A pure refactor with no user-visible effect needs no entry.

The API reference is generated from `src/furax` by the `api-autonav` plugin: a new public module or symbol appears automatically, and private (`_`-prefixed) names are skipped. Write its docstring, and build the docs with `uv run --group docs --no-dev sh docs/build.sh` to check; CI builds them the same way.

A user-guide page whose content is executable code is a Jupyter notebook (`docs/user-guide/*.ipynb`), not a Markdown file: the nav and the links to the page name the `.ipynb` file, which Zensical executes and renders when it builds the site (`mkdocs-jupyter` plugin in `zensical.toml`). pytest collects every notebook (`nb_test_files`) and fails when a cell raises, so the published snippets cannot silently rot; outputs are stripped on commit by the nbstripout hook. Markdown remains for pages without runnable code.

## Releases

"Create the release vX.Y.Z" (« créer la release vX.Y.Z ») is the instruction to carry out the steps below, the merge of the release pull request and the publication included. Stop and ask when a check fails.

1. **Check the version.** After a `git fetch --tags`, the tag `vX.Y.Z` does not exist yet, and `X.Y.Z` follows the latest tag. The changes under `[Unreleased]` in `docs/development/changelog.md` are not empty and match the version, by Semantic Versioning: a patch release holds only fixes, and while the major version is 0, a breaking change bumps the minor version. No file holds the version of the package: hatch-vcs takes it from the tag.
2. **Date the changelog**, in a pull request `chore: release vX.Y.Z` that only changes `docs/development/changelog.md`:
   - the changes under `[Unreleased]` move to a section `## [X.Y.Z] - YYYY-MM-DD`, dated today, under an empty `## [Unreleased]` section;
   - at the bottom of the file, the link of `[unreleased]` compares `vX.Y.Z` with `HEAD`, and a new link `[X.Y.Z]` compares the previous tag with `vX.Y.Z`.
3. **Merge it** once the CI passes, as a squash whose subject is that of the commit followed by the PR number, and whose body is that of the commit: `gh pr merge <number> --squash --subject '<subject> (#<number>)' --body-file <body>`.
4. **Create the release** on the merge commit, given by its full SHA, with the GitHub CLI: `gh release create vX.Y.Z --target <sha> --title 'Furax vX.Y.Z' --notes-file <notes>`, the notes being the section of the version in the changelog, under the heading `## What's Changed` in place of its own. The release creates the tag, and starts the `Release to PyPI` workflow.
5. **Follow the workflow** until it ends, then check that the version is on PyPI. If it fails, report it, and leave the release and its tag: deleting them is the human's decision.

## When to ask first

- Don't add or remove dependencies (`uv add`/`uv remove`) without confirming.
- Don't weaken checks to go green: no blanket `# ty: ignore` / `# noqa` or relaxing ruff/ty config — fix the cause or ask.
- Don't change operator algebra (tags, composition/addition reduction rules) or public API signatures without confirming.
- If a task needs tools or permissions beyond what's available, stop and ask rather than guess.

## Testing

- Add tests for new behaviour: cover success, failure, and edge cases.
- A fix starts with a test that reproduces the bug: run it and see it fail before writing the fix.
- A test checks a result against a reference — an analytical value or an independent implementation — not against the output of the code it tests, and not only its shape or its finiteness. A function that is meant to be compiled, differentiated or batched is also tested under `jax.jit`, `jax.grad` or `jax.vmap`.
- A test is never weakened to make it pass: loosening a tolerance, or adding a `skip`, an `xfail` or a `flaky` rerun, is a decision (see Issues).
- Use `@pytest.mark.parametrize` for multiple similar inputs: consolidate tests that only differ in input/expected values into a single parametrized test.
- Tests mirror the `/src` layout.
- `tests/conftest.py` holds the session-scope autouse fixtures every test sees, and gives the run 8 host devices via `XLA_FLAGS`.
- Floating point: x64 is on for all tests (autouse fixture). A test that needs it off marks `insubprocess` and calls `jax.config.update('jax_enable_x64', False)` in-body, since the fixture would otherwise force it back on. Precedent: `tests/core/base/test_inverse.py`.

### Markers

Three markers take a test out of the default selection, each for a different reason, and each gets its own run. CI runs all four selections.

| Marker | Why it cannot run with the rest | Its own run |
| --- | --- | --- |
| `slow` | expensive; excluded by `addopts` so the default run stays usable | `uv run pytest -m slow` |
| `distributed` | needs several devices, and is skipped when fewer than two are visible | `uv run pytest -m distributed` |
| `insubprocess` | re-execs itself through a hook that replaces the run protocol, which xdist reads as a crashed worker, so a parallel selection deselects it | `uv run pytest -m insubprocess` |

The two sets do not overlap: `distributed` is about device count, `insubprocess` about global JAX config a test has to change before the interpreter warms up.

### Suite runtime

Nearly all of the wall time is XLA compilation of small kernels, not the numerics, so the two things that matter are running kernels in parallel and not compiling the same kernel twice.

- `-n auto` (pytest-xdist) spreads the suite over the available cores, which is the practical local check.
- A session fixture points JAX's persistent compilation cache at `.pytest_cache/jax`, so a re-run compiles only what changed. Set `FURAX_TEST_NO_COMPILATION_CACHE=1` to measure against cold compilation, or `FURAX_TEST_COMPILATION_CACHE_DIR` to relocate it. Deleting the directory is always safe.
- A test costs roughly what it compiles. Adding a case that reuses shapes already covered is close to free; one that introduces a new shape, dtype, or Stokes combination is not.

## Performance

A performance claim comes with its measurement, in the pull request: the figures before and after the change, and how they were taken. A timing excludes the JIT compilation, is the minimum over several runs and comes from a process with a fixed number of threads.

## Architecture

- /src/furax.................Furax source code
- /src/furax/core............Linear operator algebra
- /src/furax/tree.py.........PyTree utilities
- /src/furax/mapmaking.......Mapmaking-specific code
- /src/furax/interfaces......Mapmaking interfaces with sotodlib/toast/litebird_sim
- /src/so_mapmaking..........CLI for multi-observation mapmaking with Simons Observatory data
- /tests.....................Tests (mirror /src structure)

Module docstrings say what each module contains. This section holds only what they cannot: the
operator base class, cross-cutting conventions, and entry points that are hard to find by grep.

### AbstractLinearOperator (`/src/furax/core/_base.py`)

`AbstractLinearOperator` (a frozen dataclass ABC) is the base class for all linear operators. Key features:

- Automatic PyTree dataclass: subclasses get `@dataclass(frozen=True)` and registered as JAX PyTree nodes via `__init_subclass__`
- Dataclass fields can be dynamic (JAX arrays, traced) or static (shapes, metadata, etc.). Mark static fields with `axis: int = field(metadata={'static': True})`
- Subclasses must implement at least `mv(x)` (matrix-vector product)
- Operators are directly callable: `op(x) = op.mv(x)`
- Properties: `.T` (transpose), `.I` (inverse), `in_structure`/`out_structure` (`PyTree[jax.ShapeDtypeStruct]`, static)
- Tag system: `OperatorTag` IntFlag marks algebraic properties, applied via decorators: `@square`, `@symmetric`, `@orthogonal`, `@diagonal`, etc.
- Composite operators:
  - `op1 @ op2 = CompositionOperator(op1, op2)`
  - `op1 + op2 = AdditionOperator(op1, op2)`
- Composite operators can be simplified (`op.reduce()`) using algebraic rules from `COMPOSITION_RULE_REGISTRY` and `ADDITION_RULE_REGISTRY` (e.g. `A @ A.I -> I`)

### Conventions

- `Stokes` and its I/QU/IQU/IQUV variants (`obs/stokes.py`) are single-array containers stacking the components on the *leading* axis.
- Precision: `MapMakingConfig.double_precision` sets `config.dtype`, the dtype of every floating-point field and computation.
  - `False` runs the whole pipeline in float32 under `jax_enable_x64=False`, where float64 arrays are illegal, so geometry (timestamps, HWP angles, quaternions) is float32 too.
  - The TOD is the one exception: the multi-observation mapmaker always reads it in float32 (`ObservationReader(sample_dtype=...)`) and converts each detector batch to `config.dtype` before use. Interface getters (`get_tods`, `get_demodulated_tods`) return it in its stored precision.
  - Timestamps are rebased to a per-observation zero origin, in float64 before any downcast, so float32 keeps the samples resolved. The pipeline uses only time differences; absolute UTC is read from the interface where needed (e.g. pointing).

### Entry points

- `mapmaking/acquisition.py` → `build_acquisition_operator`: the acquisition operator `A`, from observation metadata
- `mapmaking/mapmaker.py` → `MultiObservationMapMaker`: solves `AᵀN⁻¹A x = AᵀN⁻¹d` via CG over one or more observations
- `interfaces/lineax.py` → `as_lineax_operator`: wrap a furax operator as a lineax `LinearOperator`
- CLI: `furax-so-map` / `furax-so-cache` / `furax-so-stage` (`so_mapmaking`)

## Designing operators from math

The repo-local **furax-operator-designer** skill (`.claude/skills/furax-operator-designer/`) turns a
mathematical description (LaTeX, PDF, or Markdown) into a verified furax operator, a design doc with
matrix sketches, and an executed example notebook. Reach for it when implementing an operator from
equations.

Minimal example — from the LaTeX of a forward-difference operator $D:\mathbb{R}^n\to\mathbb{R}^{n-1}$:

$$ (D x)_i = x_{i+1} - x_i $$

it writes the operator

```python
class ForwardDifferenceOperator(AbstractLinearOperator):
    def mv(self, x):
        return x[1:] - x[:-1]
```

and verifies it against the math via `as_matrix()` (shown for $n = 3$ — note the bidiagonal
$-1/+1$ structure matches the equation):

```python
>>> op = ForwardDifferenceOperator(in_structure=jax.ShapeDtypeStruct((3,), jnp.float64))
>>> op.as_matrix()
Array([[-1.,  1.,  0.],
       [ 0., -1.,  1.]], dtype=float64)
```
