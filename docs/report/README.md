# Semester project report (LaTeX source)

Main file: `report.tex`. Chapters in `chapters/`, figures in `figures/`, bibliography in `references.bib`.

**Frozen (2026-12):** the report describes the tree of the semester. Paths it cites to scripts, notes and demos that were
removed in the 2026-12 cleanup (`docs/project_notes/`, `results.md`, the IsaacLab demos, the Isaac experiment scripts) are in the
git history, not in the current tree.

## Build

```
pdflatex report && bibtex report && pdflatex report && pdflatex report
```
or `latexmk -pdf report.tex`. Run from this directory (`docs/report/`).

LaTeX was NOT available where the source was written, so it has not been compiled. It was checked by
reading and by a script (balanced environments, every `\cite`/`\ref` target exists, every figure file exists,
no stray `_ # % ^` outside code spans). Expect, at most, small first-compile fixes and some overfull-box warnings.

## Packages (all in a normal TeX Live; `texlive-latex-recommended` is enough)

inputenc (utf8), fontenc (T1), lmodern, geometry, graphicx, booktabs, longtable, array, xcolor, tikz
(libraries arrows.meta, positioning, shapes.geometric, fit, calc), natbib, url, hyperref.
Bibliography style: `unsrtnat` (comes with natbib). No other styles or fonts needed.

## Figures

PDF plots in `figures/` are made by `figures/make_figures.py` (matplotlib) from numbers copied from
`docs/click_to_go_experiments.md` and two files now in the git history only; PNG previews sit
next to them (not used by LaTeX). Architecture, data-flow and timeline diagrams are TikZ inside the chapters.

## What the authors must still do

- Insert the author names in the title block (`report.tex`).
- Chapter 11: the attribution table is filled only from the user's statement; confirm or complete every
  "to be confirmed" cell and the "Work still to attribute" list. Also state AI assistance as your course requires.
- Chapter 12 (the other computer) is an empty placeholder; supply the information listed there.
- Chapter 9 (real robot): the repository documents the 2026-11-27 session but not the outputs of later sessions;
  supply the facts listed in the box at its end.
- `references.bib`: entries have only what the project sources state (ids, short titles). Complete authors and
  titles before submission.
- Update the pending result of the stall-injection test (Section "tilt-trip investigation", chapter 7, and abstract)
  when it finishes.
- The git log has 27 commits (26 until 2026-11-30 plus one on 2026-12-01).
