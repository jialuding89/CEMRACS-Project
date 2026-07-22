# Contributing Guidelines

## Branching

- `main` should always stay in a stable, working state — do not push directly to it.
- Create a new branch off `main` for any feature or analysis task, using the format: `feature/<description>`, `fix/<description>`, `data/<description>`.
- Open a Pull Request when done, and get at least one collaborator to review before merging.

## Commit Messages

- Write clear, concise commit messages, e.g. `[R] Update sales data cleaning script`, `[python] Add user segmentation model`.
- Keep each commit focused on a single change; avoid mixing multiple unrelated changes in one commit.

## File Placement

| Content type | Directory |
|---|---|
| R scripts / Rmd | `R/` |
| Python scripts / notebooks | `python/` |
| Raw or processed data | `data/` |

## Data Notes

- Do **not** commit sensitive data (personal information, credentials, internal confidential material) to the repository. Store it in the team's agreed-upon private storage instead, and document how to access it in `data/README.md`.
- For large files (>50MB), use [Git LFS](https://git-lfs.github.com/) or store an external link instead.
- When adding a new dataset, include a short note in the relevant folder (source, last updated, field descriptions).

## Code Style

- R: follow the [tidyverse style guide](https://style.tidyverse.org/).
- Python: follow PEP8; consider using `black` / `flake8` for formatting/linting.

## Issues & Discussion

For new analysis requests, bugs, or data issues, please open a GitHub Issue and tag the relevant person.
