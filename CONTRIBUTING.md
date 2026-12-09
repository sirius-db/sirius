# Contributing to Sirius

## Getting started

**Prerequisites:** [Pixi](https://prefix.dev/) 0.84.2 or newer for environment management.

Keep the workspace `requires-pixi` minimums, the nightly launcher's Pixi dependency,
and CI's `pixi-version` pins in sync when upgrading Pixi. Older Pixi versions can
reject lockfiles written by newer releases even when dependency versions are unchanged.

Follow the [source quick start](docs/README.md#quick-start) to clone Sirius and
initialize the build submodules. Run the same submodule command in new worktrees.

```bash
pixi run make
```

## Running tests

```bash
# C++ unit tests
pixi run make test

# Run a specific tag or test name
pixi run build/release/test/cpp/sirius_unittest "[path_utils]"
pixi run build/release/test/cpp/sirius_unittest "strip_file_scheme folds dot, dot-dot and empty segments"
```

`make test` builds the release build and runs `scripts/run_unit_tests.py` and then
`scripts/run_sql_tests.py` (the GPU SQL tests in `test/sql/gpu`), which CI also runs. With
`UNITTEST_ARGS` it runs the C++ tests only.
See [test/README.md](test/README.md) for its options.

Test logs are written to `build/release/test/cpp/log/`, one subdirectory per
test process.

### On-demand SQL fuzzing

The [Sirius fuzzer guide](test/fuzz/README.md) covers GPU setup, bounded SQL campaigns,
replayable findings and rechecking them after a fix. Run it directly or use the
[sirius-fuzz agent skill](.agents/skills/sirius-fuzz/SKILL.md) with an available development GPU.
Harness unit tests use `pixi run fuzz-test` and do not require a GPU.

## Code style

Sirius uses pre-commit hooks for formatting and linting. Install them once after cloning:

```bash
pixi run pre-commit install
```

To run all checks manually:

```bash
pixi run pre-commit run -a
```

Tools enforced: `clang-format` (C++/CUDA), `black` (Python), `cmake-format`, `codespell`, and
`rumdl` (Markdown links and anchors).

Run clang-tidy independently from compilation with Pixi:

```bash
pixi run --locked clang-tidy
```

Task dependencies configure a separate `build/clang-tidy` directory and generate
telemetry and Simpatico headers before analysis. They do not compile the engine
or run tests. The Pixi toolchain and initialized build submodules are required;
configuration disables the optional TPC-Havoc dataset download in this build.

The task uses the full `.clang-tidy` check set on configured C/C++ sources under
`src/` and `test/`, including standalone Simpatico tests. CUDA translation units,
third-party sources, and build-generated sources are excluded. Findings are
advisory; configuration, generation, and compiler errors fail the task. Normal
builds, commits, and lint CI do not run clang-tidy.

Additional arguments go directly to LLVM's `run-clang-tidy`. Use source regexes
to narrow analysis and `-j` to override automatic CPU-count parallelism:

```bash
pixi run --locked clang-tidy 'src/io/uri_parser[.]cpp$'
pixi run --locked clang-tidy -j 8 'test/cpp/config/test_context_config[.]cpp$'
```

Regexes select source files from the compilation database, rather than literal
filenames or changed lines. Headers are analyzed through their including sources;
run without a regex for header/configuration changes. The task reports diagnostics
in owned headers and applies no fixes. An unmatched regex checks no sources, so
check the tool's reported file count. If staged telemetry headers have been
deleted while Cargo still reports its bridge build as cached, remove
`build/clang-tidy` and rerun the task to regenerate them.

Public re-exports can be declared using Clang's `IWYU pragma: export` and
`IWYU pragma: begin_exports` / `end_exports` annotations.

## Submodules

The `duckdb/` and `sirius-duckdb/vcpkg/` directories are third-party submodules. Their `CONTRIBUTING.md` files apply to contributing to those upstream projects, not to Sirius. Do not modify submodule contents directly.

## Migrating your local clone from `dev` to `main`

Sirius's default branch was renamed from `dev` to `main`
([#1859](https://github.com/sirius-db/sirius/issues/1859)) — if your local clone or `gh-stack`
predates that change, follow the steps below before continuing to develop. The old `main` is
preserved as `legacy-main`, and a snapshot of `dev`'s tip at migration time is preserved as
`legacy-dev`; both are read-only archives. GitHub automatically re-targeted open PRs and branch
protection at the time of the rename.

### Migration commands

:warning: Run each command on its own — don't chain them.

The commands you need depend on what your `origin` remote actually points to, not on how you
originally cloned. Check first:

```bash
git remote -v
```

If you already have a local branch named `main` (common in this repo), check it for unpushed
work before continuing — the steps below reuse the name `main` and expect it to be free.

```bash
git branch --list main
```

If it exists and has nothing you need, remove it:

```bash
git branch -D main
```

Skipping this step is what causes the `git branch -m dev main` command below to fail with
`fatal: a branch named 'main' already exists`.

#### `origin` is your personal fork

This is the common case for Self-contained PR contributors, whether you cloned with
`gh repo clone <your-fork>` (which sets this remote layout up for you automatically) or with
plain `git clone` against your fork's URL.

Add `upstream` if you don't already have it — skip this if `gh repo clone` already set it up:

```bash
git remote add upstream git@github.com:sirius-db/sirius.git
```

```bash
git fetch upstream
```

```bash
git branch -m dev main
```

```bash
git branch -u upstream/main main
```

```bash
git remote set-head upstream -a
```

Push your local `main` to your fork so `origin/main` matches too:

```bash
git push origin main
```

**Your fork's own `dev` branch will not be renamed automatically** — GitHub's rename only applies
to `sirius-db/sirius` itself, not to forks, so a stale `dev` will keep sitting on your fork
indefinitely (and reappear if you or anyone else clones it again). Once you've confirmed `main`
is pushed above, and after ensuring all open work has been migrated to `main`, change your fork's
default branch first: on GitHub, go to your fork's **Settings → Branches** and switch the
**Default branch** to `main`. GitHub refuses to delete whichever branch is currently the repo's
default, so skipping this step will fail:

```bash
git push origin --delete dev
```

Skipping the default-branch change above is what causes this to fail with
`error: refusing to delete the current branch: refs/heads/dev`.

#### `origin` is `sirius-db/sirius` directly

This is the [Stacked PRs](#stacked-prs) maintainer convention — your `origin` was deliberately
pointed at the main repo instead of your fork, per that section's setup instructions.

```bash
git fetch origin
```

```bash
git branch -m dev main
```

```bash
git branch -u origin/main main
```

```bash
git remote set-head origin -a
```

If you also have a fork remote from before switching to the Stacked PRs convention, it has the
same stale-`dev` problem described above — push `main` and delete `dev` on it if you still use it.

If you have a stack (`gh stack view` shows branches) that predates the rename, its trunk branch
name is pinned locally in `.git/gh-stack` at the time the stack was created — it still
references `dev` by name and won't automatically pick up the rename on its own. Re-sync it
against the new trunk:

```bash
gh stack sync
```

Then confirm it picked up the new trunk correctly:

```bash
gh stack view
```

If `gh stack view` still shows `dev` as the trunk or reports errors resolving branches, do not
continue adding to the stack — ask in `#sirius` before proceeding, since `.git/gh-stack`'s
pinned trunk reference may need manual correction.

#### Something else

If `git remote -v` doesn't match either case above — a renamed remote, multiple forks, or a
non-standard setup — the general pattern is the same regardless: rename your local `dev` to
`main`, point its tracking at whichever remote actually has `main`, then run
`git remote set-head <remote> -a`. Ask in `#sirius` if you're not sure which remote that is.

## Troubleshooting CI failures

When the C++ unit test job fails or times out, the workflow automatically uploads log artifacts to GitHub Actions. Download them from the **Summary** tab of the failed run.

### Available artifacts

| Artifact | Contents | Retained |
|---|---|---|
| `unittest-logs-<run_id>` | Sirius log files from the failing test run | 14 days |
| `tpch-run-<run_id>` | TPC-H benchmark comparison and validation CSV | 14 days |

### How to download

1. Open the failed GitHub Actions run
2. Scroll to the **Artifacts** section at the bottom of the Summary tab
3. Click the artifact name to download a zip
4. The unit test log is at `sirius_<YYYY-MM-DD>.log` inside the zip

### What to look for in `sirius_<date>.log`

- The last test number logged before output stops — this is the test that hung or crashed
- Any CUDA error messages preceding the hang
- Stack traces if the binary aborted

## Pull requests

### Issue before PR

Open or identify an issue before opening a PR, including a draft PR, unless an exception below
applies. Search existing issues first to avoid duplicate work. Use issue assignees to identify
who is responsible for the work; claim the issue if you have permission, or comment that you
intend to work on it so a maintainer can assign it.

Use the issue for context and design discussion: describe the problem, proposed approach,
scope, and acceptance criteria. Refine these with maintainers before substantial implementation
starts. Record significant design decisions, rejected alternatives, and relevant conclusions
from internal discussions in the issue so contributors can understand the agreed approach.
The PR should implement that approach and explain the changes and verification. If review
raises a substantial design question, bring the discussion and its outcome back to the issue.

Every non-exempt PR must reference its issue in the description. Use `Closes #NNN` when merging
the PR completes the issue, or `Refs #NNN` for partial work. For work split across multiple PRs,
including stacks, link each PR to the organizing issue and track the remaining work there.
Intermediate PRs should use `Refs #NNN` so they do not close the issue prematurely.

The following exceptions allow a PR without an issue:

- PRs generated by Dependabot or other bots.
- Small, self-contained changes that would not be tracked on a project board.

For a human-authored PR using an exception, name the exception and briefly explain why it applies
in the PR description. Bot-generated PRs do not need an exception explanation. Even exempt PRs
must explain why the change is needed and meet the [PR reviewability](#pr-reviewability) checklist.

An agent-based CI check to flag PRs that need an issue is planned as follow-up work. Until it is
implemented and deployed, authors and reviewers are responsible for checking this policy.

### Skipping CI

Sometimes PRs are documentation changes and do not require CI. If you would like to skip CI
for a PR, please add `[skip ci]` to your PR title in order to skip the check and test workflows.

### Reviewer assignment

Sirius uses [CODEOWNERS](.github/CODEOWNERS) to automatically route PRs to the right reviewers based on the files changed. Reviewers are assigned from component teams (e.g. `sirius-core`, `sirius-io`) — one member per team via load balancing. You do not need to manually request reviewers.

Approval from any maintainer is sufficient to merge — it does not have to be the auto-assigned reviewer.

The component teams can also be mentioned directly in PR comments and issues to bring the right people into a discussion without a Slack ping — useful when you need expert input on a specific area:

| Team | Components |
|------|------------|
| `@sirius-db/sirius-core` | Planner, Executors, Operators & Expressions |
| `@sirius-db/sirius-io` | Scan & I/O, Memory & Compression |
| `@sirius-db/sirius-integrations` | Integrations |
| `@sirius-db/sirius-telemetry` | Telemetry & Observability |
| `@sirius-db/sirius-cmake` | CMake |
| `@sirius-db/sirius-build` | CI & Build |
| `@sirius-db/sirius-docs` | Documentation |
| `@sirius-db/sirius-rust` | Rust |
| `@sirius-db/sirius-python` | Python |

When you open or update a PR, you will also be automatically assigned as the author. This helps maintainers track ownership and is not a request for you to review your own work.

### PR branching strategy

Sirius uses ***Self-contained*** PRs submitted from contributor forks as our **primary** method of
contributing to Sirius. There are two approved exceptions, both restricted to [Maintainers](MAINTAINERS.md):
Stacked PRs as a **secondary** contribution method, and **break-glass** CI & Critical changes.

| PR Type | PR Author | Push To | Reasoning |
| --- | --- | --- | --- |
| ***Primary*** - Self-contained | Any Contributor | Personal fork | This allows all contributors to submit PRs from their forks, keeping the main repo focused on development, releases, and Stacked PRs |
| ***Secondary*** - Stacked PRs (dependent changes)  | Only Maintainers | `sirius-db/sirius` repo  with `stacked/` prefix for branch names | Stacked PRs help developers contribute larger changes to the code base in smaller pieces that are easier to review and have fewer conflicts compared to a single large PR. See [Stacked PRs](#stacked-prs) below for more information |
| ***Break-glass*** - CI & Critical | Only Maintainers | `sirius-db/sirius` repo | By exception there may be CI and Critical PRs that must be pushed to this repo if there are CI tests or other triggers necessary before merging; examples: `workflow_dispatch` and certain workflows using secrets and tokens not available in forks |

**NOTE:** Branches of PRs pushed to the main repo and personal forks are cleaned up automatically; this
repo has "Automatically delete head branches" enabled, so merged branches don't need manual deletion.

### Stacked PRs

:warning: Stacked PRs require push permissions to the `sirius-db/sirius` repo in order to work. Currently
this development option is restricted to [Maintainers](MAINTAINERS.md). If you are interested in becoming a
maintainer, see [GOVERNANCE.md](GOVERNANCE.md#becoming-a-maintainer) for details.

For a chain of dependent changes, Sirius uses the [`gh-stack`](https://github.com/github/gh-stack)
`gh` CLI extension — it's the only supported tool for stacked PRs. Don't use Graphite,
`git-spice`, `ghstack`, or similar; a mix of tools operating on the same branches will conflict.

#### Install it once

If needed, follow these [instructions](https://cli.github.com/) to install GitHub CLI.
```bash
# Install Stacked PRs extension
gh extension install github/gh-stack
```

#### Conventions

- Every branch in a stack must be prefixed `stacked/` (e.g. `stacked/docs-contributing-gh-stacks`)
  so stacked work is identifiable and groupable, separate from regular single-branch PRs.
- `stacked/`-prefixed branches may be pushed directly to `origin` (this repo)
  - If you are working on a local copy that is your fork, you will need to ensure `origin` points
    to this repo and not your fork.
  - This is a workaround for [gh-stack#381](https://github.com/github/gh-stack/issues/381), where
    `gh stack`'s `--remote` flag doesn't actually control which repo it operates against, only
    `origin` does. Once that's fixed upstream, this remote-renaming step should no longer be
    necessary.
  - Run the following command replacing `$USER` with your name; otherwise it will use your local username:
      ```bash
      # Rename current origin to local user's name and set origin to main Sirius repo
      git remote rename origin $USER
      git remote add origin "git@github.com:sirius-db/sirius.git"
      ```

#### Basic commands

See `gh stack --help` for the full set:

```bash
gh stack init stacked/<branch1> stacked/<branch2> ...   # create a new stack
gh stack add stacked/<branch>                           # add a branch on top of the current stack
gh stack submit                                         # push all branches and create/update PRs
gh stack sync                                           # rebase and sync the stack with GitHub
```

#### Navigating a stack

Move between layers without typing branch names:

```bash
gh stack top       # check out the top branch (furthest from main)
gh stack bottom    # check out the bottom branch (closest to main)
gh stack up        # check out one branch up (further from main)
gh stack down      # check out one branch down (closer to main)
gh stack trunk     # check out main
gh stack switch    # interactively pick a branch in the stack
```

`gh stack checkout <stack-number|PR-number|PR-URL|branch>` resumes a stack you don't currently
have checked out, for example one someone else started or one you left a while ago.

`gh stack modify` opens an interactive editor to reorder, insert, drop, or fold branches in a
stack, useful if a stack's layering needs to change after the fact.

#### Managing a stack

**Adding layers to a stack**

`gh stack` CLI can manage the stack, adding layers as needed with `gh stack add stacked/<branch>`.
This can also be done in the Web UI by clicking on the stack icon (next to the PR status button,
in the top left of the PR page). There you can see the full stack of PRs, and an option to add
to the stack.

**Collaborating with existing stacks**

Any Maintainer can use `gh stack checkout <PR-number>` to check out an existing stack to contribute
code or to manage the stack during the "bottom-up" merge process.

**Managing conflicts**

During active development of the stack, always use `gh stack rebase` to manage conflicts with `main`
or between your stacked layers. If you have submitted your stack, run `gh stack submit` to push
these changes to the repo and open PRs.

Conflicts can also occur while merging "bottom-up" as described below. The two-step process above
can be shortened to `gh stack sync --prune` during merging to handle the merge conflicts between
the stack layers as they are merged.

**Rebase stack notifications**

GitHub's support for stacked PRs includes a "Rebase stack" option in the Web UI when the target base
(usually `main`) has moved forward; it is not recommended to use this method.

**NOTE:** CI and the merge queue both test the combined merge commit of the PR and the latest
`main` before merging. Rebasing is not necessary unless there is a conflict. If you have a conflict,
follow the instructions in **Managing conflicts**.

**Unstacking PRs**

Sometimes it may be necessary to unstack PRs. This can be done in the CLI with
`gh stack unstack` or in the Web UI clicking on the stack icon and selecting the stack icon with
an "x" labeled "Unstack pull requests." Both methods remove the stack and convert the PRs to
self-contained PRs targeting `main`.

#### Merging a stack

**Note:** each PR's page always shows "wants to merge into `<branch>`" pointing at the layer
directly below it; that's just its git base for diffing, not the actual merge order. Merges
always land bottom-up regardless of what that header displays.

:warning: **Do not use "Enqueue stack" (Web UI) or `gh stack merge` (CLI).** We tested both
against this repo's actual merge queue settings (1 PR built and merged at a time) and confirmed
they do not reliably merge the whole stack through. This is a tested limitation of GitHub's
support for merge queues using squash commits. Until this is fixed, we can use the following
bottom-up merging method in this repo.

**Merging bottom-up**

Steps 1-4 and 7 only need GitHub Web UI, so any maintainer with merge permission can do them,
not just the stack's author. Steps 5-6 need a local checkout with the stack tracked to manage
(see **Managing a stack** above).

1. ***Web UI*** - Open the bottom-most unmerged PR of the stack (the stack panel on any PR in it,
   click the `N/M` badge next to the PR title, shows the whole stack in order).
2. ***Web UI*** - Confirm it's approved and its required checks have passed.
3. ***Web UI*** - Click **"Enqueue pull request"** on that PR's own page to
   merge just that one PR. Do not click "Enqueue stack" (this is only on the top-most layer of
   the stack) and don't use `gh stack merge`.
4. ***Web UI*** - Wait for it to clear the merge queue and merge to `main`. GitHub automatically
   retargets the next layer's base to `main` once the branch it was targeting is deleted; no
   manual action is needed for the retargeting.
5. ***GH CLI*** - If the next layer's PR now shows "This branch has conflicts that must be
   resolved" / "Unable to merge", run `gh stack sync --prune` to rebase the remaining branches
   onto the updated `main` and clean up local branches for the merged PR. Always resolve stack
   conflicts via the CLI.
6. ***GH CLI*** - Confirm it worked via `gh stack view`: the merged layer should show a `✓` under
   a `╌╌╌ merged ╌╌╌` marker, and the remaining branches shouldn't show a `⚠` warning icon. If
   they still do, repeat **step 5**.
7. ***Web UI*** - Open the new bottom-most unmerged PR and repeat from **step 2**, until the whole
   stack is merged.

Our goal is to automate this process in the future; however, this is the current merge method
that works with our repo's merge queue settings.

### PR reviewability

PRs sometimes stall for weeks after a reviewer is assigned, simply because the PR wasn't actually
ready to review the moment CODEOWNERS pinged someone. Before marking a PR ready for review, please
do the following:

1. **State the motivation, not just the mechanics.** Link the originating issue (`Closes #NNN` /
   `Refs #NNN`) or document the applicable [issue-policy exception](#issue-before-pr). The
   description itself should explain *why* the change is needed, not just summarize the diff.
2. **Scope the PR to one reviewable sitting.** If a reviewer can't get through it start-to-finish
   without losing context, either split it (see [Stacked PRs](#stacked-prs)) or explicitly justify
   in the description why it can't be split.
3. **Make the description self-sufficient.** A reviewer should be able to start reviewing without
   needing to ask what changed or why — cover what changed, why, how it was verified, and anything
   non-obvious (e.g. "intentionally doesn't handle X, tracked in #NNN").
4. **Open as a draft until 1-3 are actually true**, then convert to "Ready for review" — that's
   the point CODEOWNERS review requests and author auto-assignment (`auto-assign.yml`) trigger, so
   converting early means a reviewer gets pinged before there's anything reviewable yet.

### Commit and title convention

Sirius squash-merges PRs, the PR titles become the commit message on merge. Commits and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) format for readability.

Example of Conventional Commits:
```
<type>[optional scope]: <description>

[optional body]

[optional footer(s)]
```

Scope is optional — use it when the change is clearly localized to a subsystem (e.g. `fix(join):`, `ci(distribution):`), omit it for cross-cutting changes.

New contributors: put your best title — reviewers will help refine it before merge.

### Configuration changes

If your PR changes any Sirius configuration option:
1. Document the change inline where the config lives (code comments, settings files)
2. Summarize the change in the PR description for reviewers and the changelog
