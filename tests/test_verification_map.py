"""
Tests of the verification map: the graph built from declared checks, the committed map and tables, and
the guards that keep them in step with the code (every module mapped, every suite present, README up to date).
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET

from equipoise.cross_check import list_cross_check_suites
from equipoise.verification import assert_falsifiable
from equipoise.verification_map import (
    EXACT_COLOR,
    _worst_ratio_check,
    build_verification_graph,
    check_module_families,
    citation_index,
    find_citations,
    render_verification_map_html,
    render_verification_map_svg,
    verification_matrix_markdown,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
BEGIN = "<!-- verification-matrix:begin -->"
END = "<!-- verification-matrix:end -->"


def _check(name, subject, against=(), kind="independent_implementation", weak=False, measured=1e-4, tolerance=1e-2):
    return {
        "name": name,
        "measured": measured,
        "tolerance": tolerance,
        "passed": True,
        "reference_kind": kind,
        "weak": weak,
        "weak_reasons": ["test"] if weak else [],
        "subject": list(subject),
        "against": list(against),
        "reference": "",
    }


def _report(*checks):
    return {
        "all_passed": True,
        "items": [{"suite": "toy_suite", "title": "toy", "passed": True, "strength": "declared", "checks": list(checks)}],
    }


def _status(report, module):
    return {n["id"]: n["status"] for n in build_verification_graph(report)["nodes"]}[module]


def _committed_report():
    return json.loads((DOCS / "verification_map.json").read_text(encoding="utf-8"))


class TestVerificationGraph(unittest.TestCase):
    def test_strong_check_marks_subject_verified_and_reference_module(self):
        g = build_verification_graph(_report(_check("camps_vs_lab", ["camps"], ["lab"])))
        status = {n["id"]: n["status"] for n in g["nodes"]}
        self.assertEqual(status["camps"], "verified")
        self.assertEqual(status["lab"], "reference_only")
        self.assertEqual([(e["source"], e["target"]) for e in g["edges"]], [("camps", "lab")])

    def test_weak_check_does_not_count_as_verification(self):
        # Negative control: the same comparison, declared weak, must not make the module "verified".
        assert_falsifiable(
            lambda rep: _status(rep, "camps") == "verified",
            _report(_check("c", ["camps"], ["lab"])),
            _report(_check("c", ["camps"], ["lab"], weak=True)),
            what="node status from check strength",
        )
        self.assertEqual(_status(_report(_check("c", ["camps"], ["lab"], weak=True)), "camps"), "weak_only")

    def test_unknown_module_is_reported(self):
        assert_falsifiable(
            lambda rep: not build_verification_graph(rep)["unknown_modules"],
            _report(_check("c", ["camps"], ["lab"])),
            _report(_check("c", ["camps"], ["no_such_module"])),
            what="unknown module detection",
        )

    def test_analytic_and_inline_references_go_to_anchors(self):
        g = build_verification_graph(_report(
            _check("a", ["ftlm"], kind="analytic"),
            _check("b", ["sse_qmc"], ["inline_dense_ed"]),
            _check("c", ["dmft"], kind="self_consistency", weak=True),
        ))
        targets = {e["source"]: e["target"] for e in g["edges"]}
        self.assertEqual(targets, {"ftlm": "@analytic", "sse_qmc": "@inline", "dmft": "dmft"})

    def test_exact_reference_is_drawn_apart_and_tags_the_reference_module(self):
        exact = dict(_check("c", ["camps"], ["lab"]), exact_reference="ED")
        g = build_verification_graph(_report(exact, _check("d", ["camps"], ["lab"])))
        self.assertEqual(sorted(e["exact"] for e in g["edges"]), ["", "ED"])
        nodes = {n["id"]: n for n in g["nodes"]}
        self.assertEqual(nodes["lab"]["exact_reference_for"], ["ED"])
        self.assertEqual(nodes["camps"]["exact_reference_for"], [])
        self.assertEqual(g["summary"]["n_exact_independent"], 1)
        # Negative control: without the field, nothing is drawn in the exact colour.
        assert_falsifiable(
            lambda rep: EXACT_COLOR in render_verification_map_svg(rep).split('<g id="vm-edges">')[1].split("</g>")[0],
            _report(exact),
            _report(_check("c", ["camps"], ["lab"])),
            what="exact-reference edge colour",
        )
        self.assertIn("`camps` ↔ `lab` (ED)", verification_matrix_markdown(_report(exact)))

    def test_worst_check_treats_uncomputable_ratio_as_worst(self):
        checks = [_check("ok", ["camps"], ["lab"]), _check("nan", ["camps"], ["lab"], measured=math.nan)]
        self.assertEqual(_worst_ratio_check(checks)["name"], "nan")
        self.assertIsNone(_worst_ratio_check([]))


class TestModuleFamilies(unittest.TestCase):
    def test_every_package_module_has_one_family(self):
        self.assertEqual(check_module_families(), {"unmapped": [], "unknown": [], "duplicates": []})


class TestCommittedVerificationMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = _committed_report()

    def test_covers_every_registered_suite(self):
        self.assertEqual([it["suite"] for it in self.report["items"]], [m["suite"] for m in list_cross_check_suites()])
        self.assertTrue(self.report["all_passed"])
        self.assertIn("provenance", self.report)

    def test_every_check_is_declared_with_known_modules(self):
        import ast

        self.assertEqual(build_verification_graph(self.report)["unknown_modules"], [])
        json_names = set()
        for it in self.report["items"]:
            self.assertTrue(it["checks"], it["suite"])
            for c in it["checks"]:
                json_names.add(c["name"])
                self.assertTrue(c["subject"], c["name"])
                if c["reference_kind"] == "independent_implementation":
                    self.assertTrue(c["against"], c["name"])

        # definition (Q5): every static string-literal CheckRecord("name", ...) in cross_check.py
        # must appear in docs/verification_map.json (prevents stale published verification data).
        tree = ast.parse((ROOT / "src" / "equipoise" / "cross_check.py").read_text(encoding="utf-8"))
        static_names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                is_cr = (isinstance(fn, ast.Name) and fn.id == "CheckRecord") or (
                    isinstance(fn, ast.Attribute) and fn.attr == "CheckRecord"
                )
                if is_cr and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    static_names.add(node.args[0].value)
        missing = sorted(static_names - json_names)
        self.assertEqual(missing, [], f"docs/verification_map.json is missing checks from cross_check.py: {missing}")

    def test_committed_drawings_match_the_json(self):
        # Fails if docs/verification_map.json (or docs/references.md, which the page links) changed without
        # `python tools/update_verification_map.py`.
        for lang, fname in (("en", "verification_map.svg"), ("ja", "verification_map.ja.svg")):
            expected = render_verification_map_svg(self.report, lang=lang) + "\n"
            self.assertEqual((DOCS / fname).read_text(encoding="utf-8"), expected, fname)
        self.assertEqual((DOCS / "verification_map.html").read_text(encoding="utf-8"), render_verification_map_html(self.report))

    def test_svg_is_well_formed(self):
        for lang in ("en", "ja"):
            root = ET.fromstring(render_verification_map_svg(self.report, lang=lang))
            self.assertTrue(root.tag.endswith("svg"))

    def test_readme_tables_match_the_json(self):
        for readme, lang in (("README.md", "en"), ("README.ja.md", "ja")):
            text = (ROOT / readme).read_text(encoding="utf-8")
            m = re.search(re.escape(BEGIN) + r"\n(.*?)\n" + re.escape(END), text, flags=re.S)
            self.assertIsNotNone(m, readme)
            table = verification_matrix_markdown(self.report, lang=lang)
            self.assertEqual(m.group(1), table, f"{readme}: run python tools/update_verification_map.py")
            n_rows = sum(1 for line in table.splitlines() if line.startswith("| `"))
            self.assertEqual(n_rows, len(self.report["items"]))


_BIB = (
    "## Section\n"
    '- A. W. Sandvik, "Finite-size scaling of the ground-state parameters of the two-dimensional Heisenberg model," '
    "*Phys. Rev. B* **56**, 11678 (1997). [doi:10.1103/PhysRevB.56.11678](https://doi.org/10.1103/PhysRevB.56.11678), "
    "[arXiv:cond-mat/9707123](https://arxiv.org/abs/cond-mat/9707123) — a note after the links.\n"
)
_SANDVIK_DOI = "https://doi.org/10.1103/PhysRevB.56.11678"


def _page_data(page):
    m = re.search(r'<script id="vm-data" type="application/json">(.*?)</script>', page, flags=re.S)
    return m.group(1), json.loads(m.group(1))


class TestHoverCards(unittest.TestCase):
    """The explorer page: a card per module, line and anchor, with the publications behind the checks."""

    def test_citation_is_found_by_volume_page_and_year(self):
        idx = citation_index(_BIB)
        cites = find_citations("Sandvik, PRB 56, 11678 (1997), Table I", idx)
        self.assertEqual([c["doi"] for c in cites], [_SANDVIK_DOI])
        self.assertEqual(cites[0]["arxiv"], "https://arxiv.org/abs/cond-mat/9707123")
        self.assertTrue(cites[0]["entry"].startswith("A. W. Sandvik, "), cites[0]["entry"])
        self.assertNotIn("*", cites[0]["entry"])
        self.assertNotIn("note after the links", cites[0]["entry"])
        # Negative controls: a citation with another year or another page links nothing.
        for wrong in ("PRB 56, 11678 (1998)", "PRB 56, 11679 (1997)", "PRB 57, 11678 (1997)"):
            assert_falsifiable(lambda t: bool(find_citations(t, idx)), "PRB 56, 11678 (1997)", wrong, what="citation lookup")

    def test_repository_bibliography_resolves_published_references(self):
        idx = citation_index()
        for text, doi in (
            ("Kitaev, Ann. Phys. 321, 2 (2006), App. A", "https://doi.org/10.1016/j.aop.2005.10.005"),
            ("Golinelli, Jolicoeur & Lacaze, PRB 50, 3037 (1994), Table I", "https://doi.org/10.1103/PhysRevB.50.3037"),
            ("Sandvik, PRB 56, 11678 (1997), Table I", _SANDVIK_DOI),
        ):
            self.assertEqual([c["doi"] for c in find_citations(text, idx)], [doi], text)

    def test_suite_table_and_card_link_the_publication(self):
        lit = dict(_check("e_vs_sandvik", ["plateaus"], kind="literature"), reference="Sandvik, PRB 56, 11678 (1997), Table I")
        rep = _report(lit)
        page = render_verification_map_html(rep, citations=citation_index(_BIB))
        raw, data = _page_data(page)
        self.assertEqual(data["checks"][0]["cites"][0]["doi"], _SANDVIK_DOI)
        self.assertEqual(data["anchors"]["@literature"]["cids"], [0])
        # Negative control: without the bibliography entry the page links nothing.
        assert_falsifiable(
            lambda bib: f'href="{_SANDVIK_DOI}"' in render_verification_map_html(rep, citations=citation_index(bib)),
            _BIB,
            "",
            what="DOI link in the suite table",
        )

    def test_page_data_covers_every_check_and_line(self):
        rep = _committed_report()
        page = render_verification_map_html(rep)
        raw, data = _page_data(page)
        self.assertNotIn("</", raw)
        names = [c["name"] for it in rep["items"] for c in it["checks"]]
        self.assertEqual([c["name"] for c in data["checks"]], names)
        hit_ids = [int(x) for x in re.findall(r'class="vm-hit" data-edge="(\d+)"', page)]
        self.assertEqual(sorted(hit_ids), list(range(len(data["edges"]))))
        on_card = {k for e in data["edges"] for k in e["cids"]} | {k for a in data["anchors"].values() for k in a["cids"]}
        self.assertEqual(on_card, set(range(len(names))), "a check that no card shows")
        self.assertEqual(set(data["nodes"]), {n["id"] for n in build_verification_graph(rep)["nodes"]})
        # The card replaces the browser tooltip inside the page; the standalone SVG keeps its tooltips.
        self.assertNotIn("<title>", page.split('<div class="map">')[1].split("</svg>")[0])
        self.assertIn("<title>", render_verification_map_svg(rep))
        lit = [c for c in data["checks"] if c["kind"] == "literature value"]
        self.assertTrue(any(c["cites"] for c in lit))


class TestVerifyCliGraph(unittest.TestCase):
    def test_graph_from_saved_report(self):
        from equipoise.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "report.json"
            src.write_text(json.dumps(_report(_check("c", ["camps"], ["lab"]))), encoding="utf-8")
            out = pathlib.Path(tmp) / "map.svg"
            rc = main(["verify", "--from-json", str(src), "--graph", str(out), "--json"])
            self.assertEqual(rc, 0)
            ET.fromstring(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
