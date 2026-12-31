---
name: betterbot-project-structure
description: Use when creating, moving, renaming or reviewing files or folders in the BetterBot repository.
---

# BetterBot project structure

## Where files go
| Folder | Contains | Never contains |
|---|---|---|
| `src/` | Backend Python: metrics, model loading, pipelines | Notebooks, data, tests |
| `src/tools/` | One independent tool per file | New imports of `config/` or other tools |
| `frontend/` | Desktop UI (create it when that work starts) | Metric calculations |
| `notebooks/` | `.ipynb` only: `qwen7b/`, `lca/`, `exploration/` | `.py`, CSVs, images |
| `tests/` | `test_<tool>.py`, `conftest.py` | Source code |
| `config/` | Paths, settings, shared constants | Logic |
| `data/` | Input `.txt`, `.csv`, saved classifier `.json` | Code, images, model weights |
| `figures/<subject>/` | `.png`, `.html`, a `README.md` explaining them | CSVs |
| `docs/` | `adr/`, `research/`, `meetings/`, `srs/`, `sdd/` | Code, data |
| `archive/` | Finished experiments; any file type | Anything active code imports |

Inside `data/`: `text_inputs/` (texts to read), `data_set/` (source datasets), `prob_results/` (model output per
text), `csv_results/` (curves and spectra per text), `summary_results/<subject>/` (final tables, saved classifiers).

Root: project files only (README, CLAUDE.md, GLOSSARY, pyproject, lock, requirements, Docker, dotfiles).

Temporary exceptions, until the team decides on them: `note_books/LCA-Yoav/` and the root `lca_core.py` that
forwards to `src/lca_core.py` for it. Add nothing to either.

## Rules
1. Define every shared path in `config/paths.py` and every setting in `config/qwen_config.py`. Notebooks pass them
   to tools as arguments.
2. The frontend calls the backend; the backend never imports the frontend.
3. Do not edit `archive/` except to add a finished experiment or fix a pointer to a moved file.
4. Keep model weights in `hf_cache/`, which git ignores.
5. Move with `git mv`. In the same commit, update imports, `config/paths.py` and paths written in `CLAUDE.md`.

## When to ask
If the table gives a clear location, place the file without asking.
Ask before adding a top-level folder, placing a file type not listed, or deleting anything. Give the proposed path,
the reason and an alternative.

## After a change
Run `python -m pytest tests`, search for the old path, and check `git status` for misplaced files.
