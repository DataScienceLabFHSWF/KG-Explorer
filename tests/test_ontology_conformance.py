"""Unit tests for analysis.ontology_conformance (no Neo4j required)."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from analysis import ontology_conformance as oc
from analysis import ontology_validation as ov

TTL = """
@prefix : <http://ex.org/o#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Entity a owl:Class .
:Device a owl:Class ; rdfs:subClassOf :Entity ; rdfs:label "Device" .
:Tokamak a owl:Class ; rdfs:subClassOf :Device ; rdfs:label "Tokamak" .
:Heating a owl:Class ; rdfs:subClassOf :Entity ; rdfs:label "Heating Method" .
:HeatingDup a owl:Class ; rdfs:subClassOf :Entity ; rdfs:label "heating method" .
:Person a owl:Class ; rdfs:subClassOf :Entity ; rdfs:label "Person" ;
    owl:disjointWith :Device .
:A a owl:Class ; rdfs:subClassOf :B .
:B a owl:Class ; rdfs:subClassOf :A .

:uses a owl:ObjectProperty ; rdfs:domain :Device ; rdfs:range :Heating .
:improves a owl:ObjectProperty ; rdfs:domain :Entity ; rdfs:range :Entity .
:comparesTo a owl:ObjectProperty, owl:SymmetricProperty .
"""


@pytest.fixture
def onto(tmp_path):
    p = tmp_path / "o.ttl"
    p.write_text(TTL, encoding="utf-8")
    return oc.load_ontology(p)


def _kinds(issues):
    return {i.kind for i in issues}


def test_ontology_pitfalls(onto):
    issues = oc.check_ontology_structure(onto)
    kinds = _kinds(issues)
    assert {"near_duplicate_class", "subclass_cycle", "vacuous_signature"} <= kinds
    assert "missing_disjointness" not in kinds
    vacuous = {i.relation for i in issues if i.kind == "vacuous_signature"}
    assert vacuous == {"improves", "comparesTo"}


def test_domain_range_uses_subclass_closure(onto):
    kg = oc.KGView(
        entity_types={"jet": {"Tokamak"}, "ecrh": {"Heating"}, "bob": {"Person"}},
        edges=[("jet", "USES", "ecrh", 1.0), ("bob", "USES", "jet", 1.0)],
    )
    issues = oc.check_domain_range(kg, onto)
    assert {(i.kind, i.subject) for i in issues} == {
        ("domain_violation", "bob"), ("range_violation", "bob")}


def test_disjoint_violation(onto):
    kg = oc.KGView(entity_types={"x": {"Tokamak", "Person"}}, edges=[])
    assert _kinds(oc.check_disjointness(kg, onto)) == {"disjoint_violation"}


def test_relation_logic_fallacies(onto):
    kg = oc.KGView(
        entity_types={},
        edges=[
            ("a", "IS_TYPE_OF", "a", 1.0),
            ("a", "CONTAINS", "b", 1.0), ("b", "CONTAINS", "a", 0.4),
            ("x", "IS_TYPE_OF", "y", 1.0), ("y", "IS_TYPE_OF", "z", 1.0),
            ("z", "IS_TYPE_OF", "x", 0.3),
            ("p", "COMPARES_TO", "q", 1.0), ("q", "COMPARES_TO", "p", 1.0),
        ],
    )
    issues = oc.check_relation_logic(kg, onto)
    kinds = [i.kind for i in issues]
    assert kinds.count("self_loop") == 1
    assert kinds.count("asymmetry_violation") == 1
    cycles = [i for i in issues if i.kind == "relation_cycle"]
    assert len(cycles) == 1 and "z -> x" in cycles[0].evidence
    assert not any(i.relation == "COMPARES_TO" for i in issues)


def test_sdtype_suggests_missing_type():
    types = {f"dev{i}": {"Device"} for i in range(6)} | {f"h{i}": {"Heating"} for i in range(6)}
    edges = [(f"dev{i}", "USES", f"h{i}", 1.0) for i in range(6)]
    edges.append(("mystery", "USES", "h0", 1.0))
    kg = oc.KGView(entity_types=types, edges=edges)
    issues = oc.check_types_sdtype(kg, threshold=0.6, min_support=3)
    missing = [i for i in issues if i.kind == "missing_type"]
    assert [(i.subject, i.obj) for i in missing] == [("mystery", "Device")]


def test_relative_completeness_flags_peer_gap():
    types = {f"d{i}": {"Device"} for i in range(10)}
    edges = [(f"d{i}", "USES", "ecrh", 1.0) for i in range(8)]
    edges += [("d8", "CONTAINS", "coil", 1.0), ("d9", "CONTAINS", "coil", 1.0)]
    kg = oc.KGView(entity_types=types, edges=edges)
    gaps = oc.check_relative_completeness(kg, min_peers=8, min_ratio=0.5)
    assert {i.subject for i in gaps if i.relation == "USES (out)"} == {"d8", "d9"}


def test_class_pair_gap_reports_schema_support(onto):
    kg = oc.KGView(
        entity_types={"jet": {"Tokamak"}, "ecrh": {"Heating"}, "bob": {"Person"}},
        edges=[("bob", "IMPROVES", "bob", 1.0)],
        class_cooccurrence={
            frozenset(("Device", "Heating")): 100.0,
            frozenset(("Person",)): 5.0,
            frozenset(("Person", "Device")): 5.0,
            frozenset(("Heating",)): 5.0,
        },
    )
    gaps = oc.check_class_pair_gaps(kg, onto, min_lift=1.2, min_weight=20)
    assert len(gaps) == 1 and "uses" in gaps[0].evidence


def test_topological_cavity_distinguishes_schema_and_kg_gaps(onto):
    kg = oc.KGView(
        entity_types={"jet": {"Tokamak"}, "iter": {"Tokamak"}, "ecrh": {"Heating"},
                      "alice": {"Person"}, "bob": {"Person"}},
        edges=[("jet", "USES", "ecrh", 1.0)],
    )
    feats = [
        {"entities": ["jet", "iter", "ecrh"], "persistence": 0.5, "type": "loop"},
        {"entities": ["alice", "bob", "iter"], "persistence": 0.5, "type": "loop"},
    ]
    kg_gap, schema_gap = oc.annotate_topological_gaps(feats, kg, onto)
    assert "KG gap" in kg_gap.evidence and "uses" in kg_gap.evidence
    assert "schema gap" in schema_gap.evidence


def _validation_inputs(tmp_path, ontology=TTL):
    source = tmp_path / "curated.ttl"
    source.write_text(ontology, encoding="utf-8")
    return ["--ontology", str(source), "--output-dir", str(tmp_path / "review")]


def _validation_report(tmp_path):
    return json.loads((tmp_path / "review" / "ontology_conformance.json").read_text(
        encoding="utf-8"
    ))


def test_curated_ontology_distinguishes_lint_from_logic(tmp_path):
    args = _validation_inputs(tmp_path, TTL + """
        @prefix other: <http://other.example/> .
        other:Person a owl:Class .
        :Impossible owl:equivalentClass :Both .
        :Both rdfs:subClassOf :Person, :Device .
        :valid a :Device, other:Person .
        :invalid a :Impossible .
    """)
    result = subprocess.run([sys.executable, "-m", "analysis.ontology_validation", *args],
                            capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    issues = _validation_report(tmp_path)["top_issues"]
    errors = {(i["kind"], i["subject"]) for i in issues if i["level"] == "error"}
    assert errors == {
        ("unsatisfiable_named_class", "http://ex.org/o#Both"),
        ("unsatisfiable_named_class", "http://ex.org/o#Impossible"),
        ("inconsistent_asserted_types", "http://ex.org/o#invalid"),
    }
    assert {i["level"] for i in issues if i["kind"] == "subclass_cycle"} == {"warning"}


def test_curated_review_can_gate_on_warnings(tmp_path):
    args = _validation_inputs(tmp_path)
    assert ov.main(args) == 0
    assert ov.main([*args, "--fail-on", "warning"]) == 1


def test_shacl_reports_missing_data_and_respects_shape_severity(tmp_path):
    args = _validation_inputs(tmp_path)
    data = tmp_path / "data.ttl"
    shapes = tmp_path / "shapes.ttl"
    data.write_text(TTL + "\n:experiment a :Device .", encoding="utf-8")
    template = """
        @prefix : <http://ex.org/o#> .
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        :DeviceShape a sh:NodeShape ; sh:targetClass :Device ; sh:property :UseRequired .
        :UseRequired sh:path :uses ; sh:minCount 1 ; sh:severity sh:%s .
    """
    flags = [*args, "--data", str(data), "--shapes", str(shapes)]
    shapes.write_text(template % "Violation", encoding="utf-8")
    assert ov.main(flags) == 1
    report = _validation_report(tmp_path)
    assert report["summary"]["shacl"] == {"conforms": False, "inference": "none", "results": 1}
    [issue] = [i for i in report["top_issues"] if i["kind"] == "shacl_result"]
    assert (issue["subject"], issue["relation"], issue["level"]) == (
        "http://ex.org/o#experiment", "http://ex.org/o#uses", "error"
    )
    shapes.write_text(template % "Warning", encoding="utf-8")
    assert ov.main(flags) == 0
    assert ov.main([*flags, "--fail-on", "warning"]) == 1
    data.write_text(TTL + "\n:experiment a :Device ; :uses :heating .", encoding="utf-8")
    assert ov.main(flags) == 0
    assert _validation_report(tmp_path)["summary"]["shacl"]["conforms"] is True


def test_curated_checker_fails_on_unresolved_imports_and_invalid_shapes(tmp_path, caplog):
    args = _validation_inputs(tmp_path, TTL + "\n:o owl:imports <https://example.org/other> .")
    assert ov.main(args) == 2
    assert "unresolved owl:imports" in caplog.text
    args = _validation_inputs(tmp_path)
    shapes = tmp_path / "shapes.ttl"
    shapes.write_text("""
        @prefix : <http://ex.org/o#> .
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        :Shape a sh:PropertyShape ; sh:targetNode :x ; sh:minCount "invalid" .
    """, encoding="utf-8")
    assert ov.main([*args, "--shapes", str(shapes)]) == 2
    assert "SHACL validation could not run" in caplog.text
    assert not (tmp_path / "review").exists()


# ── Generic review hints (analysis.kg_review_hints) ──────────────────────────

HINT_ONTO = """
@prefix ex: <http://ex.org/g#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Agent a owl:Class .
ex:Drug a owl:Class ; rdfs:subClassOf ex:Agent .
ex:Gene a owl:Class ; rdfs:subClassOf ex:Agent .
ex:Disease a owl:Class ; owl:disjointWith ex:Drug .
ex:treats a owl:ObjectProperty ; rdfs:domain ex:Drug ; rdfs:range ex:Disease .
ex:targets a owl:ObjectProperty ; rdfs:domain ex:Drug ; rdfs:range ex:Gene .
ex:partOf a owl:ObjectProperty, owl:TransitiveProperty, owl:AsymmetricProperty .
ex:hasCode a owl:ObjectProperty, owl:FunctionalProperty .
ex:betterThan a owl:ObjectProperty .
ex:mentionedIn a owl:ObjectProperty .
"""

HINT_KG = """
@prefix ex: <http://ex.org/g#> .
@prefix d: <http://data.org/> .
d:aspirin a ex:Drug . d:ibuprofen a ex:Drug . d:pain a ex:Disease . d:cox a ex:Gene .
d:aspirin ex:treats d:pain .
d:a ex:partOf d:b . d:b ex:partOf d:c . d:c ex:partOf d:a .
d:x ex:hasCode d:c1, d:c2 .
d:p ex:betterThan d:q . d:q ex:betterThan d:r . d:r ex:betterThan d:p .
d:aspirin ex:mentionedIn d:doc1, d:doc2 . d:ibuprofen ex:mentionedIn d:doc1, d:doc3 .
d:pain ex:mentionedIn d:doc1, d:doc3, d:doc4 . d:cox ex:mentionedIn d:doc2, d:doc3, d:doc4 .
d:aspirin ex:mentionedIn d:doc5 . d:ibuprofen ex:mentionedIn d:doc5 .
d:x ex:unknownLink d:q .
"""


def _write_hint_inputs(tmp_path, kg=HINT_KG, suffix=".ttl"):
    onto_path, kg_path = tmp_path / "onto.ttl", tmp_path / f"kg{suffix}"
    onto_path.write_text(HINT_ONTO, encoding="utf-8")
    kg_path.write_text(kg, encoding="utf-8")
    return onto_path, kg_path


def _hints(tmp_path, *extra):
    from analysis import kg_review_hints as rh

    onto_path, kg_path = _write_hint_inputs(tmp_path)
    out = tmp_path / "out"
    code = rh.main(["--ontology", str(onto_path), "--kg", str(kg_path), "--output-dir", str(out),
                    *extra])
    return code, json.loads((out / "review_hints.json").read_text(encoding="utf-8"))


def test_review_hints_generic_logic_and_hodge(tmp_path):
    code, report = _hints(tmp_path, "--graded", "ex:betterThan")
    assert code == 0 and report["schema_version"] == "kg-review-hints/1"
    assert len(report["snapshot"]["kg"]["sha256"]) == 64
    by_kind = {}
    for h in report["hints"]:
        by_kind.setdefault(h["kind"], []).append(h)
    assert by_kind["relation_cycle"][0]["relation"] == "ex:partOf"
    assert by_kind["functional_conflict"][0]["subject"] == "d:x"
    assert by_kind["undeclared_property"][0]["relation"] == "ex:unknownLink"
    cycle = by_kind["comparison_cycle"][0]
    assert "1 cyclic triad" in cycle["evidence"] and set(cycle["members"]) == {"d:p", "d:q", "d:r"}
    assert report["summary"]["topology"]["graded"]["ex:betterThan"]["inconsistency_ratio"] == 1.0
    assert "contexts" not in report["summary"]["topology"]
    assert cycle["decisions"] == ["fix_kg", "change_ontology", "accept_as_intended"]


def test_review_hints_context_gaps_and_stable_ids(tmp_path):
    code, report = _hints(tmp_path, "--context-predicate", "ex:mentionedIn",
                          "--min-pair-support", "1")
    assert code == 0
    kinds = {h["kind"]: h for h in report["hints"]}
    pair = next(h for h in report["hints"] if h["kind"] == "unlinked_context_pair"
                and {h["subject"], h["object"]} == {"d:aspirin", "d:cox"})
    assert "KG gap" in pair["evidence"] and "ex:targets" in pair["evidence"]
    schema_gap = next(h for h in report["hints"] if h["kind"] == "unlinked_context_pair"
                      and {h["subject"], h["object"]} == {"d:cox", "d:pain"})
    assert "schema gap" in schema_gap["evidence"]
    triangle = next(h for h in report["hints"] if h["kind"] == "open_context_triangle"
                    and set(h["members"]) == {"d:aspirin", "d:ibuprofen", "d:cox"})
    assert "no context contains all three" in triangle["evidence"]
    assert "unsupported_relation" not in kinds
    _, again = _hints(tmp_path, "--context-predicate", "ex:mentionedIn",
                      "--min-pair-support", "1")
    assert [h["id"] for h in again["hints"]] == [h["id"] for h in report["hints"]]


def test_review_hints_triadic_closure_without_contexts(tmp_path):
    from analysis import kg_review_hints as rh

    onto = oc.Ontology({"A": "A", "B": "B", "C": "C"}, {}, {})
    edges = []
    for i in range(6):
        a, b, c = f"a{i}", f"b{i}", f"c{i}"
        edges += [(a, "r", b, 1.0), (b, "r", c, 1.0)]
        if i:
            edges.append((a, "r", c, 1.0))
    types = {f"{k}{i}": {k.upper()} for i in range(6) for k in "abc"}
    issues, stats = rh.check_triadic_closure(oc.KGView(types, edges), onto, min_support=5)
    assert [(i.subject, i.obj) for i in issues] == [("a0", "c0")]
    assert "5/6" in issues[0].evidence and stats["patterns_flagged"] == 1


def test_review_hints_named_graph_contexts_and_input_errors(tmp_path):
    from analysis import kg_review_hints as rh

    trig = """
@prefix ex: <http://ex.org/g#> .
@prefix d: <http://data.org/> .
d:g1 { d:aspirin ex:treats d:pain . d:cox a ex:Gene . }
d:g2 { d:aspirin a ex:Drug . d:pain a ex:Disease . }
"""
    onto_path, kg_path = _write_hint_inputs(tmp_path, trig, ".trig")
    out = tmp_path / "out"
    assert rh.main(["--ontology", str(onto_path), "--kg", str(kg_path), "--output-dir", str(out),
                    "--named-graph-contexts"]) == 0
    report = json.loads((out / "review_hints.json").read_text(encoding="utf-8"))
    assert report["summary"]["topology"]["contexts"]["contexts"] == 2
    assert rh.main(["--ontology", str(onto_path), "--kg", str(kg_path), "--output-dir", str(out),
                    "--context-predicate", "ex:missing"]) == 2
    (tmp_path / "plain").mkdir()
    ttl_onto, ttl_kg = _write_hint_inputs(tmp_path / "plain")
    assert rh.main(["--ontology", str(ttl_onto), "--kg", str(ttl_kg), "--output-dir", str(out),
                    "--named-graph-contexts"]) == 2

def test_review_hints_datatype_properties_and_rdf_property(tmp_path):
    from analysis import kg_review_hints as rh

    onto = HINT_ONTO + """
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
ex:dose a owl:DatatypeProperty, owl:FunctionalProperty ; rdfs:domain ex:Drug ; rdfs:range xsd:decimal .
ex:approvedOn a owl:DatatypeProperty ; rdfs:range xsd:date .
ex:note a rdf:Property ; rdfs:range xsd:string .
ex:relatedTo a rdf:Property ; rdfs:domain ex:Agent ; rdfs:range ex:Agent .
"""
    kg = """
@prefix ex: <http://ex.org/g#> .
@prefix d: <http://data.org/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
d:aspirin a ex:Drug ; ex:dose 5, "5.0"^^xsd:decimal ; ex:note "fine" ; skos:prefLabel "ASA" .
d:ibuprofen a ex:Drug ; ex:dose 1.5, 2.5 ; ex:approvedOn "soon"^^xsd:date .
d:pain a ex:Disease ; ex:dose 3.0 ; ex:approvedOn "1990-01-01T00:00:00"^^xsd:dateTime ;
    ex:treats "pain relief" ; ex:color "red" .
d:cox a ex:Gene ; ex:relatedTo d:aspirin ; ex:note d:pain .
"""
    onto_path, kg_path = tmp_path / "onto.ttl", tmp_path / "kg.ttl"
    onto_path.write_text(onto, encoding="utf-8")
    kg_path.write_text(kg, encoding="utf-8")
    out = tmp_path / "out"
    assert rh.main(["--ontology", str(onto_path), "--kg", str(kg_path),
                    "--output-dir", str(out)]) == 0
    report = json.loads((out / "review_hints.json").read_text(encoding="utf-8"))
    found = {(h["kind"], h["subject"], h["relation"]) for h in report["hints"]}
    assert ("functional_conflict", "d:ibuprofen", "ex:dose") in found
    assert ("functional_conflict", "d:aspirin", "ex:dose") not in found  # 5 == 5.0 (decimal)
    assert ("ill_typed_literal", "d:ibuprofen", "ex:approvedOn") in found
    assert ("domain_violation", "d:pain", "ex:dose") in found
    assert ("datatype_mismatch", "d:pain", "ex:approvedOn") in found
    assert ("ill_typed_literal", "d:pain", "ex:approvedOn") not in found
    assert ("datatype_mismatch", "d:aspirin", "ex:dose") not in found  # xsd:integer <= decimal
    assert ("property_kind_mismatch", "d:pain", "ex:treats") in found
    assert ("property_kind_mismatch", "d:cox", "ex:note") in found
    undeclared = {h["relation"] for h in report["hints"] if h["kind"] == "undeclared_property"}
    assert "ex:color" in undeclared
    assert not undeclared & {"ex:relatedTo", "ex:note", "ex:dose", "skos:prefLabel"}
    assert report["summary"]["kg"]["literal_triples"] == 8


def test_review_hints_context_holes_persistence_and_typed_filling():
    from collections import Counter

    from analysis import kg_review_hints as rh

    onto = oc.Ontology({}, {}, {})
    pair = Counter({("a", "b"): 5, ("b", "c"): 6, ("c", "d"): 5, ("a", "d"): 7, ("a", "c"): 1,
                    ("w", "x"): 3, ("x", "y"): 3, ("y", "z"): 3, ("w", "z"): 3,
                    ("w", "y"): 3, ("x", "z"): 3})  # second ring is a filled 4-clique
    issues, stats = rh.check_context_holes(pair, oc.KGView({}, []), onto, min_support=2)
    assert [i.subject for i in issues] == ["a, b, c, d"]
    assert "persists for support levels 2-5" in issues[0].evidence
    assert stats["holes"] == 1 and stats["max_persistence"] == 4
    typed = oc.KGView({}, [("b", "r", "d", 1.0)])
    issues, stats = rh.check_context_holes(pair, typed, onto, min_support=2)
    assert not issues and stats["holes_filled_by_typed_relations"] == 1


def test_export_kg_rdf_maps_to_ontology_and_feeds_review_hints(tmp_path):
    from rdflib import Graph

    from analysis import export_kg_rdf as ex
    from analysis import kg_review_hints as rh

    onto_ttl = """
@prefix fusionkg: <http://fusionkg.2026/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
fusionkg:Device a owl:Class ; rdfs:label "Nuclear fusion device" .
fusionkg:Fuel a owl:Class ; rdfs:label "Fuel" .
fusionkg:neo4jRelType a owl:AnnotationProperty .
fusionkg:uses a owl:ObjectProperty ; fusionkg:neo4jRelType "USES" ;
    rdfs:domain fusionkg:Device ; rdfs:range fusionkg:Fuel .
fusionkg:contains a owl:ObjectProperty ; fusionkg:neo4jRelType "CONTAINS" .
"""
    onto_path = tmp_path / "onto.ttl"
    onto_path.write_text(onto_ttl, encoding="utf-8")
    onto = Graph().parse(onto_path)
    graph = ex.build_kg_graph(
        onto,
        {"tokamak": ["Nuclear Fusion Device"], "deuterium": ["Fuel"], "2010": ["Time reference"]},
        [("tokamak", "USES", "deuterium"), ("deuterium", "USES", "tokamak"),
         ("tokamak", "CONTAINS", "2010"), ("2010", "CONTAINS", "tokamak")],
        [("p1", "tokamak"), ("p1", "deuterium"), ("p2", "2010")],
        [("p1", "Tokamak fuels", 2020)],
    )
    kg_path = tmp_path / "kg.ttl"
    graph.serialize(kg_path, format="turtle")
    args = ex.review_args(onto_path, kg_path, onto, tmp_path / "out")
    assert "--acyclic" in args and "<http://fusionkg.2026/ontology#contains>" in args
    assert rh.main(args) == 0
    report = json.loads((tmp_path / "out" / "review_hints.json").read_text(encoding="utf-8"))
    found = {(h["kind"], h["subject"], h["relation"]) for h in report["hints"]}
    assert ("domain_violation", "fusionkb:deuterium", "fusionkg:uses") in found
    assert any(h["kind"] == "relation_cycle" and h["relation"] == "fusionkg:contains"
               for h in report["hints"])
    assert any(h["kind"] == "undeclared_class" and h["subject"] == "fusionkg:Time_reference"
               for h in report["hints"])
    assert any(h["kind"] == "unsupported_relation" and h["relation"] == "fusionkg:contains"
               for h in report["hints"])
    assert report["summary"]["topology"]["contexts"]["contexts"] == 2
