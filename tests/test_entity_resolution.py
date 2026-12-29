import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from services.entity_resolution import resolve_entities, resolve_normalized_file
from services import neo4j_graph_builder
from services.neo4j_graph_builder import (
    _apply_graph_sync,
    _build_entity_rows,
    _build_relationship_rows,
    _build_sync_plan,
    _read_sync_state,
)


class EntityResolutionTests(unittest.TestCase):
    def test_acronym_match_merges_sources_and_remaps_duplicate_relationships(self):
        data = {
            "filename": "current.pdf",
            "entities": [
                {
                    "name": "knowledge graph",
                    "type": "RESEARCH_TOPIC",
                    "description": "A structured network for representing knowledge.",
                    "aliases": ["Knowledge Graph"],
                    "sources": [{"chunk_id": 1, "page_number": 2}],
                },
                {
                    "name": "kg",
                    "type": "RESEARCH_TOPIC",
                    "description": "A structured network for representing knowledge.",
                    "aliases": ["KG"],
                    "sources": [{"chunk_id": 2, "page_number": 3}],
                },
                {
                    "name": "semantic web",
                    "type": "RESEARCH_TOPIC",
                    "description": "A web of linked data.",
                    "aliases": ["Semantic Web"],
                    "sources": [{"chunk_id": 3, "page_number": 4}],
                },
            ],
            "relationships": [
                {
                    "source": "knowledge graph",
                    "source_type": "RESEARCH_TOPIC",
                    "relation": "USES",
                    "target": "semantic web",
                    "target_type": "RESEARCH_TOPIC",
                    "description": "",
                    "sources": [{"chunk_id": 1, "page_number": 2}],
                },
                {
                    "source": "kg",
                    "source_type": "RESEARCH_TOPIC",
                    "relation": "USES",
                    "target": "semantic web",
                    "target_type": "RESEARCH_TOPIC",
                    "description": "",
                    "sources": [{"chunk_id": 2, "page_number": 3}],
                },
            ],
        }

        result, report = resolve_entities(data)

        self.assertEqual(len(result["entities"]), 2)
        knowledge_graph = next(
            entity for entity in result["entities"]
            if entity["name"].casefold() == "knowledge graph"
        )
        self.assertIn("KG", knowledge_graph["aliases"])
        self.assertEqual(len(knowledge_graph["sources"]), 2)
        self.assertEqual(
            {source["paper_name"] for source in knowledge_graph["sources"]},
            {"current.pdf"},
        )
        self.assertEqual(len(result["relationships"]), 1)
        self.assertEqual(
            result["relationships"][0]["source"].casefold(),
            knowledge_graph["name"].casefold(),
        )
        self.assertEqual(len(result["relationships"][0]["sources"]), 2)
        self.assertEqual(len(report["automatically_merged_entities"]), 1)

    def test_name_similarity_alone_requires_manual_review(self):
        data = {
            "filename": "current.pdf",
            "entities": [
                {
                    "name": "knowledge graph",
                    "type": "RESEARCH_TOPIC",
                    "description": "",
                    "aliases": ["Knowledge Graph"],
                    "sources": [],
                },
                {
                    "name": "knowledge graph",
                    "type": "METHOD",
                    "description": "",
                    "aliases": ["Knowledge Graph"],
                    "sources": [],
                },
            ],
            "relationships": [],
        }

        result, report = resolve_entities(data)

        self.assertEqual(len(result["entities"]), 2)
        self.assertEqual(report["automatically_merged_entities"], [])
        self.assertEqual(len(report["entities_requiring_manual_review"]), 1)
        self.assertFalse(report["entities_requiring_manual_review"][0]["same_type"])

    def test_matching_name_without_description_is_not_auto_merged(self):
        data = {
            "filename": "current.pdf",
            "entities": [
                {
                    "name": "knowledge graph",
                    "type": "RESEARCH_TOPIC",
                    "description": "",
                    "aliases": ["Knowledge Graph"],
                    "sources": [],
                }
            ],
            "relationships": [],
        }
        corpus = [{
            "filename": "older.pdf",
            "entities": [{
                "name": "knowledge graph",
                "type": "RESEARCH_TOPIC",
                "description": "",
                "aliases": ["Knowledge Graph"],
                "sources": [{"chunk_id": 4, "page_number": 1}],
            }],
        }]

        result, report = resolve_entities(data, corpus)

        self.assertEqual(len(result["entities"]), 1)
        self.assertEqual(report["automatically_merged_entities"], [])
        self.assertEqual(len(report["entities_requiring_manual_review"]), 1)
        self.assertEqual(data["entities"][0]["sources"], [])

    def test_historical_anchor_preserves_paper_provenance(self):
        data = {
            "filename": "current.pdf",
            "entities": [{
                "name": "kg",
                "type": "RESEARCH_TOPIC",
                "description": "A structured network for representing knowledge.",
                "aliases": ["KG"],
                "sources": [{"chunk_id": 1, "page_number": 2}],
            }],
            "relationships": [],
        }
        corpus = [{
            "filename": "older.pdf",
            "entities": [{
                "name": "knowledge graph",
                "type": "RESEARCH_TOPIC",
                "description": "A structured network for representing knowledge.",
                "aliases": ["Knowledge Graph"],
                "sources": [{"chunk_id": 4, "page_number": 6}],
            }],
        }]

        result, report = resolve_entities(data, corpus)

        self.assertEqual(result["entities"][0]["name"], "knowledge graph")
        self.assertEqual(
            {source["paper_name"] for source in result["entities"][0]["sources"]},
            {"current.pdf", "older.pdf"},
        )
        self.assertIn("KG", result["entities"][0]["aliases"])
        self.assertEqual(
            report["automatically_merged_entities"][0]["canonical_anchor_papers"],
            ["older.pdf"],
        )

    def test_case_variant_historical_anchor_preserves_current_graph_key(self):
        data = {
            "filename": "current.pdf",
            "entities": [{
                "name": "lsa",
                "type": "ALGORITHM",
                "description": "A least-squares algorithm.",
                "aliases": ["LSA"],
                "sources": [{"chunk_id": 1, "page_number": 1}],
            }],
            "relationships": [],
        }
        corpus = [{
            "filename": "older.pdf",
            "entities": [{
                "name": "LSA",
                "type": "ALGORITHM",
                "description": "A least-squares algorithm.",
                "aliases": ["lsa"],
                "sources": [{"chunk_id": 2, "page_number": 2}],
            }],
        }]

        result, _ = resolve_entities(data, corpus)

        self.assertEqual(
            (result["entities"][0]["name"], result["entities"][0]["type"]),
            ("lsa", "ALGORITHM"),
        )

    def test_same_canonical_anchor_key_is_consolidated_before_relationship_resolution(self):
        data = {
            "filename": "current.pdf",
            "entities": [
                {
                    "name": "first technique",
                    "type": "method",
                    "description": "A canonical research technique.",
                    "aliases": ["Alpha"],
                    "sources": [{"chunk_id": 1, "page_number": 1}],
                },
                {
                    "name": "second framework",
                    "type": "METHOD",
                    "description": "A canonical research technique.",
                    "aliases": ["Beta"],
                    "sources": [{"chunk_id": 2, "page_number": 2}],
                },
                {
                    "name": "dataset",
                    "type": "DATASET",
                    "description": "A research dataset.",
                    "aliases": [],
                    "sources": [{"chunk_id": 3, "page_number": 3}],
                },
            ],
            "relationships": [{
                "source": "Alpha",
                "source_type": "METHOD",
                "relation": "APPLIED_TO",
                "target": "dataset",
                "target_type": "DATASET",
                "description": "Applies the method to the dataset.",
                "sources": [{"chunk_id": 1, "page_number": 1}],
            }],
        }
        corpus = [{
            "filename": "older.pdf",
            "entities": [{
                "name": "Canonical technique",
                "type": "METHOD",
                "description": "A canonical research technique.",
                "aliases": ["Alpha", "Beta"],
                "sources": [{"chunk_id": 4, "page_number": 4}],
            }],
        }]

        result, _ = resolve_entities(data, corpus)

        canonical = next(
            entity for entity in result["entities"]
            if entity["name"] == "Canonical technique"
        )
        self.assertEqual(canonical["type"], "METHOD")
        self.assertTrue({"Alpha", "Beta"}.issubset(canonical["aliases"]))
        self.assertEqual(
            {source["paper_name"] for source in canonical["sources"]},
            {"current.pdf", "older.pdf"},
        )
        self.assertEqual(len(result["entities"]), 2)
        entity_rows = _build_entity_rows(result["entities"], "current.pdf")
        relationship_rows = _build_relationship_rows(
            result["relationships"], entity_rows
        )
        self.assertEqual(len(entity_rows), len(result["entities"]))
        self.assertEqual(
            (
                relationship_rows[0]["source"],
                relationship_rows[0]["source_type"],
                relationship_rows[0]["relation"],
            ),
            ("Canonical technique", "METHOD", "APPLIES_TO"),
        )

    def test_relationships_use_resolved_aliases_and_merge_provenance(self):
        data = {
            "filename": "current.pdf",
            "entities": [
                {
                    "name": "Alpha",
                    "type": "METHOD",
                    "description": "A method.",
                    "aliases": ["A"],
                    "sources": [
                        {"chunk_id": 1, "page_number": 1},
                        {"chunk_id": 2, "page_number": 2},
                    ],
                },
                {
                    "name": "Beta",
                    "type": "DATASET",
                    "description": "A dataset.",
                    "aliases": ["B"],
                    "sources": [
                        {"chunk_id": 1, "page_number": 1},
                        {"chunk_id": 2, "page_number": 2},
                    ],
                },
            ],
            "relationships": [
                {
                    "source": "A",
                    "source_type": "MODEL",
                    "relation": "USES",
                    "target": "B",
                    "target_type": "METHOD",
                    "description": "Used in one experiment.",
                    "sources": [{"chunk_id": 1, "page_number": 1}],
                },
                {
                    "source": "Alpha",
                    "source_type": "METHOD",
                    "relation": "USES",
                    "target": "Beta",
                    "target_type": "DATASET",
                    "description": "Used in a second experiment.",
                    "sources": [{"chunk_id": 2, "page_number": 2}],
                },
            ],
            "validation_summary": {
                "total_entities": 10,
                "unique_entities": 2,
                "total_relationships": 1,
                "unique_relationships": 2,
                "invalid_entities": 0,
                "invalid_relationships": 0,
                "unchecked_relationships": 0,
            },
        }

        result, report = resolve_entities(data)

        self.assertEqual(len(result["relationships"]), 1)
        relationship = result["relationships"][0]
        self.assertEqual(
            (relationship["source"], relationship["source_type"]),
            ("Alpha", "METHOD"),
        )
        self.assertEqual(
            (relationship["target"], relationship["target_type"]),
            ("Beta", "DATASET"),
        )
        self.assertEqual(len(relationship["sources"]), 2)
        self.assertEqual(
            relationship["descriptions"],
            [
                "Used in one experiment.",
                "Used in a second experiment.",
            ],
        )
        self.assertEqual(result["validation_summary"]["total_entities"], 2)
        self.assertEqual(result["validation_summary"]["total_relationships"], 2)
        self.assertEqual(result["validation_summary"]["unique_relationships"], 1)
        self.assertEqual(report["relationships_corrected"], 1)
        self.assertEqual(report["relationships_deduplicated"], 1)
        self.assertEqual(report["relationships_requiring_manual_review"], [])

    def test_ambiguous_relationship_endpoint_is_retained_for_manual_review(self):
        data = {
            "filename": "current.pdf",
            "entities": [
                {
                    "name": "lsa",
                    "type": "METHOD",
                    "description": "A method.",
                    "aliases": ["LSA"],
                    "sources": [{"chunk_id": 1, "page_number": 1}],
                },
                {
                    "name": "lsa",
                    "type": "MODEL",
                    "description": "A model.",
                    "aliases": ["LSA"],
                    "sources": [{"chunk_id": 2, "page_number": 2}],
                },
                {
                    "name": "dataset",
                    "type": "DATASET",
                    "description": "A dataset.",
                    "aliases": [],
                    "sources": [{"chunk_id": 3, "page_number": 3}],
                },
            ],
            "relationships": [{
                "source": "LSA",
                "source_type": "ALGORITHM",
                "relation": "USES",
                "target": "dataset",
                "target_type": "DATASET",
                "description": "Uses a dataset.",
                "sources": [{"chunk_id": 3, "page_number": 3}],
            }],
        }

        result, report = resolve_entities(data)

        self.assertEqual(result["relationships"], [])
        self.assertEqual(len(report["relationships_requiring_manual_review"]), 1)
        review_item = report["relationships_requiring_manual_review"][0]
        self.assertEqual(review_item["relationship"], data["relationships"][0])
        self.assertEqual(
            review_item["unresolved_endpoints"][0]["endpoint"],
            "source",
        )
        self.assertEqual(
            review_item["unresolved_endpoints"][0]["type"],
            "ALGORITHM",
        )
        self.assertEqual(
            result["validation_summary"]["invalid_relationships"],
            1,
        )
        self.assertEqual(
            result["validation_summary"]["unchecked_relationships"],
            0,
        )
        self.assertEqual(
            _build_relationship_rows(
                result["relationships"],
                _build_entity_rows(result["entities"], "current.pdf"),
            ),
            [],
        )

    def test_graph_entity_rows_deduplicate_exact_identity_only(self):
        rows = _build_entity_rows([
            {
                "name": "lsa",
                "type": "METHOD",
                "description": "A method.",
                "aliases": ["LSA"],
                "sources": [
                    {
                        "paper_name": "current.pdf",
                        "chunk_id": 1,
                        "page_number": 1,
                    },
                ],
            },
            {
                "name": "lsa",
                "type": "METHOD",
                "description": "A second description.",
                "aliases": ["Least Squares"],
                "sources": [
                    {
                        "paper_name": "older.pdf",
                        "chunk_id": 2,
                        "page_number": 2,
                    },
                ],
            },
            {
                "name": "LSA",
                "type": "MODEL",
                "description": "A model.",
                "aliases": [],
                "sources": [],
            },
            {
                "name": "lsa",
                "type": "ALGORITHM",
                "description": "An algorithm.",
                "aliases": [],
                "sources": [],
            },
        ], "current.pdf")

        self.assertEqual(
            {(row["name"], row["type"]) for row in rows},
            {
                ("lsa", "METHOD"),
                ("LSA", "MODEL"),
                ("lsa", "ALGORITHM"),
            },
        )
        method_row = next(row for row in rows if row["type"] == "METHOD")
        self.assertEqual(method_row["aliases"], ["LSA", "Least Squares"])
        self.assertEqual(len(method_row["sources"]), 2)
        self.assertEqual(
            method_row["paper_sources"],
            ["paper:current.pdf,chunk:1,page:1"],
        )

    def test_sync_plan_keeps_shared_stale_entity_nodes(self):
        plan = _build_sync_plan(
            "current.pdf",
            [{"name": "current", "type": "METHOD"}],
            [],
            [
                {
                    "node_id": "shared-node",
                    "name": "old shared",
                    "type": "METHOD",
                    "other_papers": ["older.pdf"],
                    "other_relationship_count": 0,
                },
                {
                    "node_id": "orphan-node",
                    "name": "old orphan",
                    "type": "METHOD",
                    "other_papers": [],
                    "other_relationship_count": 0,
                },
            ],
            [],
        )

        self.assertEqual(len(plan["stale_entity_links"]), 2)
        self.assertEqual(
            [row["node_id"] for row in plan["shared_stale_entity_links"]],
            ["shared-node"],
        )
        self.assertEqual(
            [
                row["node_id"]
                for row in plan["orphan_after_detach_candidates"]
            ],
            ["orphan-node"],
        )

    def test_sync_plan_only_prunes_stale_current_paper_relationships(self):
        expected = {
            "source": "method",
            "source_type": "METHOD",
            "relation": "USES",
            "target": "dataset",
            "target_type": "DATASET",
            "sources": ["paper:current.pdf,chunk:1,page:1"],
        }
        stale = {
            "relationship_id": "stale-edge",
            "source": "method",
            "source_type": "METHOD",
            "relation": "USES",
            "target": "old dataset",
            "target_type": "DATASET",
            "sources": ["paper:current.pdf,chunk:2,page:2"],
        }
        historical = {
            "relationship_id": "historical-edge",
            "source": "method",
            "source_type": "METHOD",
            "relation": "USES",
            "target": "old dataset",
            "target_type": "DATASET",
            "sources": ["paper:older.pdf,chunk:2,page:2"],
        }
        legacy = {
            "relationship_id": "legacy-edge",
            "source": "method",
            "source_type": "METHOD",
            "relation": "USES",
            "target": "legacy dataset",
            "target_type": "DATASET",
            "sources": ["chunk:3,page:3"],
        }
        plan = _build_sync_plan(
            "current.pdf",
            [
                {"name": "method", "type": "METHOD"},
                {"name": "dataset", "type": "DATASET"},
            ],
            [expected],
            [],
            [expected, stale, historical, legacy],
        )

        self.assertEqual(
            [row["relationship_id"] for row in plan["stale_relationships"]],
            ["stale-edge"],
        )
        self.assertEqual(
            [
                row["relationship_id"]
                for row in plan["legacy_unattributed_relationships"]
            ],
            ["legacy-edge"],
        )
        self.assertEqual(plan["legacy_expected_relationships"], [])
        self.assertEqual(plan["missing_relationship_keys"], [])

    def test_sync_plan_flags_expected_legacy_relationships(self):
        expected = {
            "source": "method",
            "source_type": "METHOD",
            "relation": "USES",
            "target": "dataset",
            "target_type": "DATASET",
            "sources": ["paper:current.pdf,chunk:1,page:1"],
        }
        legacy = {
            "relationship_id": "legacy-edge",
            "source": "method",
            "source_type": "METHOD",
            "relation": "USES",
            "target": "dataset",
            "target_type": "DATASET",
            "sources": ["chunk:1,page:1"],
        }
        plan = _build_sync_plan(
            "current.pdf",
            [
                {"name": "method", "type": "METHOD"},
                {"name": "dataset", "type": "DATASET"},
            ],
            [expected],
            [],
            [legacy],
        )

        self.assertEqual(
            [
                row["relationship_id"]
                for row in plan["legacy_expected_relationships"]
            ],
            ["legacy-edge"],
        )
        self.assertEqual(plan["missing_relationship_keys"], [])

    def test_sync_state_reads_expected_unattributed_relationships(self):
        transaction = MagicMock()
        transaction.run.side_effect = [[], [], []]
        relationship_rows = [{
            "source": "method",
            "source_type": "METHOD",
            "relation": "USES",
            "target": "dataset",
            "target_type": "DATASET",
            "sources": ["paper:current.pdf,chunk:1,page:1"],
        }]

        _read_sync_state(
            transaction,
            "current.pdf",
            [],
            relationship_rows,
        )

        relationship_read = transaction.run.call_args_list[1]
        self.assertIn(
            "OR any(expected IN $relationships",
            relationship_read.args[0],
        )
        self.assertEqual(
            relationship_read.kwargs["relationships"],
            relationship_rows,
        )

    def test_apply_sync_preserves_existing_legacy_relationships(self):
        transaction = MagicMock()
        _apply_graph_sync(
            transaction,
            "current.pdf",
            1,
            [],
            [],
            [],
        )

        relationship_upsert_query = transaction.run.call_args_list[3].args[0]
        self.assertIn("ON CREATE SET r.description", relationship_upsert_query)
        self.assertIn(
            "WHERE any(source_ref IN coalesce(r.sources, [])",
            relationship_upsert_query,
        )
        self.assertIn(
            "source_ref STARTS WITH 'paper:'",
            relationship_upsert_query,
        )
        stale_relationship_query = transaction.run.call_args_list[2].args[0]
        self.assertIn(
            "source_ref STARTS WITH $paper_source_prefix",
            stale_relationship_query,
        )
        self.assertIn("WHERE size(remaining_sources) = 0", stale_relationship_query)
        orphan_cleanup_query = transaction.run.call_args_list[5].args[0]
        self.assertIn("AND NOT (e)-[]-()", orphan_cleanup_query)

    def test_graph_builder_rejects_unresolved_relationship_endpoints(self):
        with self.assertRaisesRegex(ValueError, "unresolved endpoint"):
            _build_relationship_rows(
                [{
                    "source": "lsa",
                    "source_type": "ALGORITHM",
                    "target": "dataset",
                    "target_type": "DATASET",
                    "relation": "USES",
                }],
                [{"name": "dataset", "type": "DATASET"}],
            )

    def test_sync_preview_does_not_write_to_neo4j(self):
        graph_data = {
            "filename": "current.pdf",
            "processed_chunks": 1,
            "entities": [{
                "name": "method",
                "type": "METHOD",
                "description": "",
                "aliases": [],
                "sources": [],
            }],
            "relationships": [],
        }
        resolution_report = {
            "total_entities_examined": 1,
            "potential_duplicate_groups": [],
            "automatically_merged_entities": [],
            "entities_requiring_manual_review": [],
            "final_unique_entity_count": 1,
            "relationships_requiring_manual_review": [],
        }
        existing_state = {
            "entities": [],
            "relationships": [],
            "duplicate_database_entity_keys": [],
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            extracted_dir = Path(temporary_directory) / "extracted_data"
            extracted_dir.mkdir()
            (extracted_dir / "current_normalized_knowledge.json").touch()
            session = MagicMock()
            session.execute_read.return_value = existing_state
            driver = MagicMock()
            driver.session.return_value.__enter__.return_value = session
            with (
                patch.object(neo4j_graph_builder, "ROOT_DIR", Path(temporary_directory)),
                patch.object(neo4j_graph_builder, "driver", driver),
                patch.object(
                    neo4j_graph_builder,
                    "resolve_normalized_file",
                    return_value=(graph_data, resolution_report),
                ),
            ):
                plan = neo4j_graph_builder.build_graph("current", sync=True)

        self.assertTrue(plan["safe_to_apply"])
        session.execute_write.assert_not_called()
        session.run.assert_not_called()

    def test_normalized_file_run_writes_report_without_replacing_input(self):
        data = {
            "filename": "paper.pdf",
            "entities": [],
            "relationships": [],
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            normalized_dir = Path(temporary_directory)
            normalized_file = normalized_dir / "paper_normalized_knowledge.json"
            original = json.dumps(data)
            normalized_file.write_text(original, encoding="utf-8")

            _, report = resolve_normalized_file(normalized_file, normalized_dir)

            report_file = normalized_dir / "paper_entity_resolution_report.json"
            self.assertTrue(report_file.is_file())
            self.assertEqual(normalized_file.read_text(encoding="utf-8"), original)
            saved_report = json.loads(report_file.read_text(encoding="utf-8"))
            self.assertEqual(saved_report, report)
            self.assertEqual(report["final_unique_entity_count"], 0)


if __name__ == "__main__":
    unittest.main()
