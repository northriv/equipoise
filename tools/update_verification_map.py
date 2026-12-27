# Copyright (c) 2026 Kentaro KITAGAWA
# SPDX-License-Identifier: MIT
"""
Regenerates the verification map and the README cross-check tables from `docs/verification_map.json`.

    python tools/update_verification_map.py --run          # run all 29 suites, then write everything
    python tools/update_verification_map.py --report R.json  # use a saved `equipoise verify --json-out` report
    python tools/update_verification_map.py                # redraw from the committed docs/verification_map.json

Writes `docs/verification_map.json` (report plus provenance), `docs/verification_map.svg`,
`docs/verification_map.ja.svg`, `docs/verification_map.html`, and the table between the
`<!-- verification-matrix:begin -->` / `<!-- verification-matrix:end -->` markers of README.md and README.ja.md.
Run `--run` at a clean commit, so that the provenance names the code that produced the numbers.
The page links the publications behind the checks through `docs/references.md`; redraw after editing it.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT / "src"))

from equipoise.provenance import software_provenance  # noqa: E402
from equipoise.verification_map import (  # noqa: E402
    build_verification_graph,
    check_module_families,
    render_verification_map_html,
    render_verification_map_svg,
    verification_matrix_markdown,
)

BEGIN = "<!-- verification-matrix:begin -->"
END = "<!-- verification-matrix:end -->"


def _backend() -> str:
    try:
        import equipoise_cpp  # noqa: F401
    except ImportError:
        return "python"
    return "cpp"


def replace_between_markers(text: str, table: str) -> str:
    pat = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), flags=re.S)
    if not pat.search(text):
        raise ValueError("verification-matrix markers not found")
    return pat.sub(lambda _: f"{BEGIN}\n{table}\n{END}", text, count=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="run all cross-check suites first (slow)")
    ap.add_argument("--report", type=str, default=None, help="saved `equipoise verify --json-out` report to use")
    args = ap.parse_args()

    fam = check_module_families()
    if any(fam.values()):
        print(f"module families out of date: {fam}", file=sys.stderr)
        return 1

    json_path = DOCS / "verification_map.json"
    if args.run or args.report:
        if args.run:
            from equipoise.cross_check import verify_cross_methods

            report = verify_cross_methods("all").to_dict()
        else:
            report = json.loads(pathlib.Path(args.report).read_text(encoding="utf-8"))
        prov = software_provenance()
        prov["backend"] = _backend()
        report["provenance"] = prov

        def _sanitize_json(obj):
            if isinstance(obj, float):
                return obj if math.isfinite(obj) else None
            if isinstance(obj, dict):
                return {k: _sanitize_json(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_sanitize_json(v) for v in obj]
            return obj

        json_path.write_text(
            json.dumps(_sanitize_json(report), indent=1, ensure_ascii=False, default=float, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {json_path.relative_to(ROOT)}")
    report = json.loads(json_path.read_text(encoding="utf-8"))

    graph = build_verification_graph(report)
    if graph["unknown_modules"]:
        print(f"checks name unknown modules: {graph['unknown_modules']}", file=sys.stderr)
        return 1
    (DOCS / "verification_map.svg").write_text(render_verification_map_svg(report, lang="en") + "\n", encoding="utf-8")
    (DOCS / "verification_map.ja.svg").write_text(render_verification_map_svg(report, lang="ja") + "\n", encoding="utf-8")
    (DOCS / "verification_map.html").write_text(render_verification_map_html(report), encoding="utf-8")
    for readme, lang in (("README.md", "en"), ("README.ja.md", "ja")):
        path = ROOT / readme
        text = path.read_text(encoding="utf-8")
        new = replace_between_markers(text, verification_matrix_markdown(report, lang=lang))
        if new != text:
            path.write_text(new, encoding="utf-8")
            print(f"updated table: {readme}")
    print("wrote docs/verification_map.{svg,ja.svg,html}")
    s = graph["summary"]
    print(f"{s['n_suites']} suites, {s['n_checks']} checks ({s['n_weak_checks']} weak); "
          f"{s['n_verified']}/{s['n_modules']} modules checked by a strong check, {s['n_none']} without a suite")
    return 0


if __name__ == "__main__":
    sys.exit(main())
