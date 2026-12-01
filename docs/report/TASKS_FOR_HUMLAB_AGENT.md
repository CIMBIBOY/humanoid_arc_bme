# Tasks for the Hum_lab agent: finish and compile the semester report

You were handed `docs/report/` (LaTeX source of the semester report of a two-person student project: Unitree G1 + NVIDIA GR00T SONIC, Isaac Sim, onboard Python stack). It was written on another machine WITHOUT a TeX engine, so it has never been compiled. The repo is `humanoid_arc_bme` (branch `isaac6`); if you have it, the sources named in the text are in `docs/` and `docs/project_notes/`.

## 1. Compile it
`latexmk -pdf report.tex` (or `pdflatex report && bibtex report && pdflatex report && pdflatex report`). Fix first-compile errors: missing packages, overfull boxes, TikZ details, undefined references. Do not change facts or numbers while fixing layout. Look at the pages as images and check figures, tables and the TikZ diagrams.

## 2. Fill the gaps (ask the user for each; never invent)
- Title block: author names, course, date, supervisor.
- Chapter 12 (work on the other computer / Hum_lab session): empty box. Ask the user what was done there (setups, robot sessions, training runs, results) and write it up with their numbers.
- Chapter 9 (real robot): the repo does not hold the outputs of the robot sessions (day 1 inventory results, whether the safety bench ran on the Jetson). Ask the user what happened and add it.
- Chapter 11 (who did what): only these attributions are known: the user = the robot itself, training policies in simulation, the 3D simulator UI; their work mate Mark = Isaac Lab pick-and-place tour, jev, UI control of the robot, YOLO segmentation. Two items are marked as interpretations (operator web UI as Mark's; lower-body walking training scripts as the user's): confirm them. Go through the "Work still to attribute" list with the user, line by line.
- `references.bib`: 15 `@misc` entries have an arXiv id but no authors and a paraphrased title. Look each up and complete it.
- Safety-review fix statuses are marked "to be confirmed"; the code is in the repo if you have it.
- Chapter 7 states the tilt-trip finding as PENDING: the full-role simulator's camera/lidar frames stall the physics so SONIC gets its state late (LowState age median 62-80 ms in full runs vs 4-18 ms in plain replays; plain replays 0 of 64 falls, full-role 3 of 9; a controlled stall test with 80 ms every 0.17 s fell 8 of 8). If the user gives a newer result (every 0.5 s test), update it.

## 3. Rules
Plain, honest tone; keep the withdrawn conclusions as they are. Use real numbers only and keep the experiment ids in captions. Do not guess anyone's pronouns (they/them).
Deliver: `semester_report.pdf` plus the fixed sources, and send the PDF to the user.
