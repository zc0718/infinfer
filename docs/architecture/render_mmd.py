#!/usr/bin/env python3
"""Render the Mermaid flowcharts used by the architecture chapter.

The diagram sources stay as Mermaid (`.mmd`); this local helper translates the small
subset used here into Graphviz DOT and renders the checked-in SVG with `dot`.
Graphviz sizes every node from its text and keeps edge routing compact, so the Sphinx
docs build needs no Node.js or Java toolchain and the checked-in SVGs have no clipped
labels or stretched arrows.

Supported subset: `flowchart TB`, node declarations `id["label<br/>line"]`, and
`A --> B` / `A -.-> B` edges. `%% title: ...` sets the diagram title.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "architecture"
OUT = ROOT / "docs" / "images"
SPHINX_IMG = ROOT / "docs" / "sphinx" / "images"

EDGE_RE = re.compile(
    r'^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\["([^"]*)"\])?\s*(-->|-\.->)\s*'
    r'([A-Za-z_][A-Za-z0-9_]*)\s*(?:\["([^"]*)"\])?\s*$'
)
NODE_RE = re.compile(r'^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\["([^"]*)"\]\s*$')


def parse(path: Path):
    title = path.stem.replace("-", " ").title()
    labels: dict[str, str] = {}
    edges: list[tuple[str, str, bool]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("%%"):
            m = re.match(r"%%\s*title:\s*(.+)", line)
            if m:
                title = m.group(1).strip()
            continue
        if line.startswith("flowchart") or line.startswith("graph"):
            continue
        m = EDGE_RE.match(line)
        if m:
            a, la, arrow, b, lb = m.groups()
            if la:
                labels[a] = la
            if lb:
                labels[b] = lb
            labels.setdefault(a, a)
            labels.setdefault(b, b)
            edges.append((a, b, arrow == "-.->"))
            continue
        m = NODE_RE.match(line)
        if m:
            labels[m.group(1)] = m.group(2)
    return title, labels, edges


def dot_quote(text: str) -> str:
    # Labels in the .mmd use HTML-like <br/> breaks; DOT wants the two characters
    # backslash+n inside a quoted label, not a literal newline.
    text = text.replace("\\", "\\\\")
    text = text.replace("<br/>", "\\n")
    text = text.replace('"', '\\"')
    return text


def to_dot(title: str, labels: dict[str, str], edges: list[tuple[str, str, bool]]) -> str:
    lines = [
        'digraph infinfer_arch {',
        '  graph [rankdir=TB, bgcolor="#f8fbfd", fontname="DejaVu Sans", '
        f'fontsize=20, fontcolor="#0f172a", label="{dot_quote(title)}", labelloc=t, '
        'pad="0.28", nodesep="0.34", ranksep="0.36", splines=true, outputorder=edgesfirst];',
        '  node [shape=box, style="rounded,filled", fillcolor="#eef8ff", '
        'color="#9fc9df", penwidth=1.5, fontname="DejaVu Sans", fontsize=13.5, '
        'fontcolor="#0f172a", margin="0.17,0.10", height=0.46];',
        '  edge [color="#0e7490", penwidth=1.6, arrowsize=0.65];',
    ]
    for node, label in labels.items():
        lines.append(f'  {node} [label="{dot_quote(label)}"];')
    for a, b, dashed in edges:
        extra = ' [style=dashed, color="#0e7490"]' if dashed else ""
        lines.append(f"  {a} -> {b}{extra};")
    lines.append("}")
    return "\n".join(lines) + "\n"


def render(path: Path) -> Path:
    title, labels, edges = parse(path)
    dot_source = to_dot(title, labels, edges)
    # No -Gdpi: Graphviz's dpi option emits width/height in pt at the scaled
    # size while keeping the unscaled viewBox and a scale(2 2) group, which
    # clips the SVG when opened directly or embedded in the HTML page.
    proc = subprocess.run(
        ["dot", "-Tsvg"],
        input=dot_source.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"dot failed on {path}: {proc.stderr.decode('utf-8', 'replace')}")
    OUT.mkdir(parents=True, exist_ok=True)
    SPHINX_IMG.mkdir(parents=True, exist_ok=True)
    target = OUT / f"OUT_arch_{path.stem}.svg"
    svg = proc.stdout.decode("utf-8")
    target.write_text(svg, encoding="utf-8")
    shutil.copy2(target, SPHINX_IMG / target.name)
    return target


def main() -> None:
    files = sorted(SRC.glob("*.mmd"))
    if len(sys.argv) > 1:
        wanted = set(sys.argv[1:])
        files = [f for f in files if f.name in wanted or f.stem in wanted]
    for f in files:
        print("rendered", render(f))


if __name__ == "__main__":
    main()
