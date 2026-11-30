#!/usr/bin/env python3
"""Apply the click-to-go insertions to isaac/ui/static/index.html (run by the SIM ENGINEER, who owns the file; B never edits it).

    python apply_index_insertions.py PATH/index.html            # dry run: prints what would be inserted, checks anchors, writes nothing
    python apply_index_insertions.py PATH/index.html --write    # snapshot PATH/index.html.pre_nav (+ .sha256), insert, verify additions-only

Each anchor must occur exactly once or nothing is written. After writing, the diff against the snapshot is checked: 0 removed/changed lines (T5.1).
Re-running on an already patched file is refused (marker `navmap glue`). The 3D rendering code is never touched.
"""
import difflib, hashlib, pathlib, shutil, sys

HERE = pathlib.Path(__file__).parent


def body(name, strip_first_comment=True):
    lines = (HERE / name).read_text().splitlines(keepends=True)
    if strip_first_comment and lines and lines[0].lstrip().startswith("<!--"):
        lines = lines[1:]
    return "".join(lines)


EDITS = [  # (anchor, "after"|"before", text)
    ("    </div>\n    <div class=\"glass\" id=\"toolhint\"></div>\n", "before", body("nav_tools_markup.html")),
    ("      <button data-layer=\"ceiling\">Ceiling</button>\n", "after", body("nav_layers_markup.html")),
    ("<button class=\"btn small primary\" id=\"pathsend\">Send path</button></div>\n", "after", body("nav_bar_markup.html")),
    ("// =================================================================== start\n", "before", body("nav_script.js", False) + "\n"),
]


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    path, write = pathlib.Path(sys.argv[1]), "--write" in sys.argv
    old = path.read_text()
    if "navmap glue" in old:
        sys.exit("already patched (marker 'navmap glue' found): nothing to do")
    new = old
    for anchor, where, text in EDITS:
        n = new.count(anchor)
        if n != 1:
            sys.exit(f"anchor found {n} times (need exactly 1), refusing: {anchor.strip()[:70]!r}")
        i = new.index(anchor)
        new = new[:i] + text + new[i:] if where == "before" else new[:i + len(anchor)] + text + new[i + len(anchor):]
    removed = [l for l in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0) if l.startswith("-") and not l.startswith("---")]
    if removed:
        sys.exit(f"BUG: {len(removed)} lines would be removed or changed; refusing")
    added = len(new.splitlines()) - len(old.splitlines())
    print(f"{path}: {added} lines would be added, 0 removed; old sha256 {hashlib.sha256(old.encode()).hexdigest()}")
    if write:
        snap = path.with_name(path.name + ".pre_nav")
        shutil.copy2(path, snap)
        snap.with_name(snap.name + ".sha256").write_text(hashlib.sha256(old.encode()).hexdigest() + "  " + path.name + "\n")
        path.write_text(new)
        print("written; snapshot", snap)


if __name__ == "__main__":
    main()
