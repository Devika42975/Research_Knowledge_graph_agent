import argparse
import os
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path

# Project directory
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from services.entity_resolution import resolve_normalized_file

try:
    GraphDatabase = import_module("neo4j").GraphDatabase
except ModuleNotFoundError as error:
    if error.name != "neo4j":
        raise
    GraphDatabase = None

# Load environment variables
def load_dotenv(dotenv_path, override=False):
    """Load simple KEY=VALUE entries without requiring python-dotenv."""
    try:
        with open(dotenv_path, "r", encoding="utf-8") as env_file:
            for line in env_file:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                if line.startswith("export "):
                    line = line[7:].lstrip()
                key, separator, value = line.partition("=")
                key = key.strip()
                if not separator or not key:
                    continue

                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                    value = value[1:-1]
                elif " #" in value:
                    value = value.split(" #", 1)[0].rstrip()

                if override or key not in os.environ:
                    os.environ[key] = value
    except FileNotFoundError:
        return False
    return True


load_dotenv(ROOT_DIR / ".env", override=True)
if os.getenv("SSL_CERT_FILE"):
    os.environ["SSL_CERT_FILE"] = os.getenv("SSL_CERT_FILE")

URI = os.getenv("NEO4J_URI")
USERNAME = os.getenv("NEO4J_USERNAME")
PASSWORD = os.getenv("NEO4J_PASSWORD")
DATABASE = os.getenv("NEO4J_DATABASE")

driver = (
    GraphDatabase.driver(URI, auth=(USERNAME, PASSWORD))
    if GraphDatabase is not None
    else None
)


def convert_sources(sources):
    """Convert source dictionaries into Neo4j-compatible strings."""

    converted = []

    for source in sources:
        if isinstance(source, dict):
            fields = []
            if source.get("paper_name"):
                fields.append(f"paper:{source['paper_name']}")
            if source.get("chunk_id") is not None:
                fields.append(f"chunk:{source['chunk_id']}")
            if source.get("page_number") is not None:
                fields.append(f"page:{source['page_number']}")
            reference = ",".join(fields)
        else:
            reference = str(source)

        if reference and reference not in converted:
            converted.append(reference)

    return converted


def _append_unique(values, value):
    if value not in values:
        values.append(value)


def _build_entity_rows(entities, filename):
    rows_by_key = {}
    for entity in entities:
        if not isinstance(entity, dict):
            raise ValueError("Resolved entities must be objects.")

        key = (entity["name"], entity["type"])
        row = rows_by_key.setdefault(key, {
            "name": entity["name"],
            "type": entity["type"],
            "description": "",
            "aliases": [],
            "sources": [],
            "paper_sources": [],
        })
        description = entity.get("description", "")
        if not row["description"] and description:
            row["description"] = description
        for alias in entity.get("aliases", []):
            _append_unique(row["aliases"], alias)
        for source in convert_sources(entity.get("sources", [])):
            _append_unique(row["sources"], source)
        paper_sources = convert_sources([
            source for source in entity.get("sources", [])
            if not isinstance(source, dict)
            or source.get("paper_name", filename) == filename
        ])
        for source in paper_sources:
            _append_unique(row["paper_sources"], source)
    return list(rows_by_key.values())


def _relationship_key(relationship):
    return (
        relationship["source"],
        relationship["source_type"],
        relationship["relation"],
        relationship["target"],
        relationship["target_type"],
    )


def _build_relationship_rows(relationships, entity_rows):
    entity_keys = {
        (entity["name"], entity["type"])
        for entity in entity_rows
    }
    rows = []
    for relationship in relationships:
        if not isinstance(relationship, dict):
            raise ValueError("Resolved relationships must be objects.")
        source_key = (relationship["source"], relationship["source_type"])
        target_key = (relationship["target"], relationship["target_type"])
        if source_key not in entity_keys or target_key not in entity_keys:
            raise ValueError(
                "Refusing to graph a relationship with an unresolved endpoint: "
                f"{source_key} -> {target_key}"
            )
        rows.append({
            "source": relationship["source"],
            "source_type": relationship["source_type"],
            "target": relationship["target"],
            "target_type": relationship["target_type"],
            "relation": relationship["relation"],
            "description": relationship.get("description", ""),
            "sources": convert_sources(relationship.get("sources", [])),
        })
    return rows


def _build_sync_plan(
    filename,
    entity_rows,
    relationship_rows,
    existing_entities,
    existing_relationships,
    duplicate_database_entity_keys=None,
):
    expected_entity_keys = {
        (entity["name"], entity["type"])
        for entity in entity_rows
    }
    existing_entity_keys = {
        (entity["name"], entity["type"])
        for entity in existing_entities
    }
    stale_entity_links = [
        entity for entity in existing_entities
        if (entity["name"], entity["type"]) not in expected_entity_keys
    ]
    expected_relationship_keys = {
        _relationship_key(relationship)
        for relationship in relationship_rows
    }
    existing_relationship_keys = {
        _relationship_key(relationship)
        for relationship in existing_relationships
    }
    paper_source_prefix = f"paper:{filename}"
    stale_relationships = []
    legacy_unattributed_relationships = []
    for relationship in existing_relationships:
        sources = relationship.get("sources") or []
        if not isinstance(sources, list):
            sources = [sources]
        has_current_source = any(
            isinstance(source, str)
            and source.startswith(paper_source_prefix)
            for source in sources
        )
        has_any_paper_source = any(
            isinstance(source, str) and source.startswith("paper:")
            for source in sources
        )
        if (
            has_current_source
            and _relationship_key(relationship) not in expected_relationship_keys
        ):
            stale_relationships.append(relationship)
        elif not has_any_paper_source:
            legacy_unattributed_relationships.append(relationship)

    shared_stale_entity_links = [
        entity for entity in stale_entity_links if entity.get("other_papers")
    ]
    legacy_expected_relationships = [
        relationship for relationship in legacy_unattributed_relationships
        if _relationship_key(relationship) in expected_relationship_keys
    ]
    orphan_after_detach_candidates = [
        entity for entity in stale_entity_links
        if not entity.get("other_papers")
        and not entity.get("other_relationship_count", 0)
    ]
    duplicate_database_entity_keys = duplicate_database_entity_keys or []
    duplicate_relationship_keys = [
        {"key": key, "count": count}
        for key, count in Counter(
            _relationship_key(relationship)
            for relationship in existing_relationships
        ).items()
        if count > 1
    ]
    return {
        "paper": filename,
        "stale_entity_links": stale_entity_links,
        "shared_stale_entity_links": shared_stale_entity_links,
        "orphan_after_detach_candidates": orphan_after_detach_candidates,
        "missing_entity_keys": sorted(
            expected_entity_keys - existing_entity_keys
        ),
        "stale_relationships": stale_relationships,
        "legacy_unattributed_relationships": (
            legacy_unattributed_relationships
        ),
        "legacy_expected_relationships": legacy_expected_relationships,
        "missing_relationship_keys": sorted(
            expected_relationship_keys - existing_relationship_keys
        ),
        "duplicate_database_entity_keys": duplicate_database_entity_keys,
        "duplicate_relationship_keys": duplicate_relationship_keys,
        "safe_to_apply": (
            not duplicate_database_entity_keys
            and not duplicate_relationship_keys
        ),
    }


def _read_sync_state(transaction, filename, entity_rows, relationship_rows):
    entity_rows_result = transaction.run("""
        MATCH (e:Entity)-[m:MENTIONED_IN]->(p:Paper {filename: $filename})
        OPTIONAL MATCH (e)-[:MENTIONED_IN]->(other:Paper)
        WHERE other.filename <> $filename
        WITH e, m, collect(DISTINCT other.filename) AS other_papers
        OPTIONAL MATCH (e)-[other_relationship]-()
        WHERE other_relationship <> m
        RETURN elementId(e) AS node_id, e.name AS name, e.type AS type,
               other_papers,
               count(DISTINCT other_relationship) AS other_relationship_count
    """, filename=filename)
    existing_entities = [dict(record) for record in entity_rows_result]

    entity_ids = [entity["node_id"] for entity in existing_entities]
    relationship_rows_result = transaction.run("""
        MATCH (source:Entity)-[r:RELATED_TO]->(target:Entity)
        WHERE elementId(source) IN $entity_ids
           OR elementId(target) IN $entity_ids
           OR any(source_ref IN coalesce(r.sources, [])
                  WHERE source_ref STARTS WITH $paper_source_prefix)
           OR any(expected IN $relationships
                  WHERE expected.source = source.name
                    AND expected.source_type = source.type
                    AND expected.relation = r.relation
                    AND expected.target = target.name
                    AND expected.target_type = target.type)
        RETURN elementId(r) AS relationship_id,
               source.name AS source, source.type AS source_type,
               r.relation AS relation,
               target.name AS target, target.type AS target_type,
               r.sources AS sources
    """,
        entity_ids=entity_ids,
        paper_source_prefix=f"paper:{filename}",
        relationships=relationship_rows,
    )
    existing_relationships = [
        dict(record) for record in relationship_rows_result
    ]

    duplicate_rows_result = transaction.run("""
        UNWIND $entity_keys AS desired
        MATCH (e:Entity {name: desired.name, type: desired.type})
        WITH desired, collect(elementId(e)) AS node_ids
        WHERE size(node_ids) > 1
        RETURN desired.name AS name, desired.type AS type, node_ids
    """, entity_keys=[
        {"name": entity["name"], "type": entity["type"]}
        for entity in entity_rows
    ])
    duplicate_database_entity_keys = [
        dict(record) for record in duplicate_rows_result
    ]
    return {
        "entities": existing_entities,
        "relationships": existing_relationships,
        "duplicate_database_entity_keys": duplicate_database_entity_keys,
    }


def _print_sync_plan(plan):
    print("\nNeo4j synchronization plan (read-only)")
    print("Stale paper links:", len(plan["stale_entity_links"]))
    print("Shared stale links (keep nodes):", len(plan["shared_stale_entity_links"]))
    print("Possible orphan nodes after detach:", len(plan["orphan_after_detach_candidates"]))
    print("Missing entity links:", len(plan["missing_entity_keys"]))
    print("Stale paper-tagged relationships:", len(plan["stale_relationships"]))
    print(
        "Legacy relationships without paper attribution (keep for review):",
        len(plan["legacy_unattributed_relationships"]),
    )
    print(
        "Expected relationship keys already backed by legacy relationships "
        "(leave unchanged):",
        len(plan["legacy_expected_relationships"]),
    )
    print("Missing relationship keys:", len(plan["missing_relationship_keys"]))
    print(
        "Duplicate database entity keys:",
        len(plan["duplicate_database_entity_keys"]),
    )
    print("Duplicate relationship keys:", len(plan["duplicate_relationship_keys"]))
    print(
        "Relationships requiring manual review:",
        plan["relationships_requiring_manual_review"],
    )
    print("Safe to apply:", plan["safe_to_apply"])
    if plan["stale_entity_links"]:
        print("Stale entity links:")
        for entity in plan["stale_entity_links"]:
            print(
                " -",
                entity["node_id"],
                entity["name"],
                entity["type"],
                "shared with:",
                entity.get("other_papers", []),
            )
    if plan["stale_relationships"]:
        print("Stale paper-tagged relationships:")
        for relationship in plan["stale_relationships"]:
            print(
                " -",
                relationship["relationship_id"],
                _relationship_key(relationship),
            )


def _apply_graph_sync(
    transaction,
    filename,
    processed_chunks,
    entity_rows,
    relationship_rows,
    stale_node_ids,
):
    transaction.run("""
        MERGE (p:Paper {filename: $filename})
        SET p.processed_chunks = $processed_chunks
    """, filename=filename, processed_chunks=processed_chunks).consume()

    transaction.run("""
        UNWIND $entities AS entity
        MERGE (e:Entity {name: entity.name, type: entity.type})
        SET e.description =
            CASE
                WHEN entity.description <> ''
                THEN entity.description
                ELSE coalesce(e.description, '')
            END
        SET e.aliases = reduce(
            acc = coalesce(e.aliases, []), item IN entity.aliases |
            CASE WHEN item IN acc THEN acc ELSE acc + item END
        )
        SET e.sources = reduce(
            acc = [source IN coalesce(e.sources, [])
                   WHERE NOT source STARTS WITH $paper_source_prefix],
            item IN entity.sources |
            CASE WHEN item IN acc THEN acc ELSE acc + item END
        )
        WITH e, entity
        MATCH (p:Paper {filename: $filename})
        MERGE (e)-[m:MENTIONED_IN]->(p)
        SET m.sources = entity.paper_sources
    """,
        entities=entity_rows,
        filename=filename,
        paper_source_prefix=f"paper:{filename}",
    ).consume()

    transaction.run("""
        MATCH (source:Entity)-[r:RELATED_TO]->(target:Entity)
        WHERE any(source_ref IN coalesce(r.sources, [])
                  WHERE source_ref STARTS WITH $paper_source_prefix)
          AND NOT any(expected IN $relationships
                      WHERE expected.source = source.name
                        AND expected.source_type = source.type
                        AND expected.relation = r.relation
                        AND expected.target = target.name
                        AND expected.target_type = target.type)
        WITH r, [source_ref IN coalesce(r.sources, [])
                 WHERE NOT source_ref STARTS WITH $paper_source_prefix]
             AS remaining_sources
        SET r.sources = remaining_sources
        WITH r, remaining_sources
        WHERE size(remaining_sources) = 0
        DELETE r
    """,
        paper_source_prefix=f"paper:{filename}",
        relationships=relationship_rows,
    ).consume()

    transaction.run("""
        UNWIND $relationships AS rel
        MATCH (source:Entity {name: rel.source, type: rel.source_type})
        MATCH (target:Entity {name: rel.target, type: rel.target_type})
        MERGE (source)-[r:RELATED_TO {relation: rel.relation}]->(target)
        ON CREATE SET r.description =
            CASE
                WHEN rel.description <> ''
                THEN rel.description
                ELSE coalesce(r.description, '')
            END,
            r.sources = rel.sources
        WITH r, rel
        WHERE any(source_ref IN coalesce(r.sources, [])
                  WHERE source_ref STARTS WITH 'paper:')
        SET r.description =
            CASE
                WHEN rel.description <> ''
                THEN rel.description
                ELSE coalesce(r.description, '')
            END
        SET r.sources = reduce(
            acc = coalesce(r.sources, []), item IN rel.sources |
            CASE WHEN item IN acc THEN acc ELSE acc + item END
        )
    """, relationships=relationship_rows).consume()

    transaction.run("""
        MATCH (e:Entity)-[m:MENTIONED_IN]->(p:Paper {filename: $filename})
        WHERE NOT any(desired IN $entities
                      WHERE desired.name = e.name
                        AND desired.type = e.type)
        DELETE m
    """, filename=filename, entities=entity_rows).consume()

    transaction.run("""
        UNWIND $stale_node_ids AS stale_node_id
        MATCH (e:Entity)
        WHERE elementId(e) = stale_node_id
          AND NOT (e)-[]-()
        DELETE e
    """, stale_node_ids=stale_node_ids).consume()


def build_graph(paper_name=None, sync=False, apply_sync=False):

    if apply_sync and not sync:
        raise ValueError("--apply-sync requires --sync.")

    if paper_name is None:
        paper_name = input("Enter paper name (without extension): ").strip()

    if not paper_name:
        print("Paper name cannot be empty.")
        return

    # Dynamic input file
    file_path = (
        ROOT_DIR
        / "extracted_data"
        / f"{paper_name}_normalized_knowledge.json"
    )

    if not file_path.exists():
        print("Normalized knowledge file not found:", file_path)
        return

    data, resolution_report = resolve_normalized_file(
        file_path, ROOT_DIR / "extracted_data"
    )

    filename = data["filename"]
    entities = data["entities"]
    relationships = data["relationships"]
    print("\nEntity resolution report")
    print("Entities examined:", resolution_report["total_entities_examined"])
    print("Potential duplicate groups:", len(resolution_report["potential_duplicate_groups"]))
    print("Automatically merged:", len(resolution_report["automatically_merged_entities"]))
    print("Manual review:", len(resolution_report["entities_requiring_manual_review"]))
    print("Final unique entities:", resolution_report["final_unique_entity_count"])
    if resolution_report["relationships_requiring_manual_review"]:
        print(
            "Relationships requiring manual review:",
            len(resolution_report["relationships_requiring_manual_review"]),
        )

    entity_rows = _build_entity_rows(entities, filename)
    relationship_rows = _build_relationship_rows(relationships, entity_rows)
    print("Graph entity keys:", len(entity_rows))

    if sync:
        if driver is None:
            raise RuntimeError("Neo4j driver is not installed.")
        with driver.session(database=DATABASE) as session:
            state = session.execute_read(
                _read_sync_state,
                filename,
                entity_rows,
                relationship_rows,
            )
            plan = _build_sync_plan(
                filename,
                entity_rows,
                relationship_rows,
                state["entities"],
                state["relationships"],
                state["duplicate_database_entity_keys"],
            )
            plan["relationships_requiring_manual_review"] = len(
                resolution_report["relationships_requiring_manual_review"]
            )
            _print_sync_plan(plan)
            if not apply_sync:
                print("Preview only; no Neo4j data was changed.")
                return plan
            if not plan["safe_to_apply"]:
                raise RuntimeError(
                    "Sync is blocked by duplicate database entity or "
                    "relationship keys. Review the plan before retrying."
                )
            session.execute_write(
                _apply_graph_sync,
                filename,
                data["processed_chunks"],
                entity_rows,
                relationship_rows,
                [entity["node_id"] for entity in plan["stale_entity_links"]],
            )
        print("\nKnowledge graph synchronized successfully!")
        print("Paper:", filename)
        print("Entities processed:", len(entity_rows))
        print("Relationships processed:", len(relationship_rows))
        return plan

    with driver.session(database=DATABASE) as session:

        # 1. Create or update Paper node
        session.run("""
            MERGE (p:Paper {filename: $filename})
            SET p.processed_chunks = $processed_chunks
        """,
            filename=filename,
            processed_chunks=data["processed_chunks"]
        )

        # 2. Create or update all Entity nodes in one batch.
        session.run("""
            UNWIND $entities AS entity
            MERGE (e:Entity {name: entity.name, type: entity.type})
            SET e.description =
                CASE
                    WHEN entity.description <> ''
                    THEN entity.description
                    ELSE coalesce(e.description, '')
                END
            SET e.aliases = reduce(
                acc = coalesce(e.aliases, []), item IN entity.aliases |
                CASE WHEN item IN acc THEN acc ELSE acc + item END
            )
            SET e.sources = reduce(
                acc = coalesce(e.sources, []), item IN entity.sources |
                CASE WHEN item IN acc THEN acc ELSE acc + item END
            )
            WITH e, entity
            MATCH (p:Paper {filename: $filename})
            MERGE (e)-[m:MENTIONED_IN]->(p)
            SET m.sources = reduce(
                acc = coalesce(m.sources, []), item IN entity.paper_sources |
                CASE WHEN item IN acc THEN acc ELSE acc + item END
            )
        """, entities=entity_rows, filename=filename).consume()

        # 3. Create or update all relationships in one batch.
        session.run("""
            UNWIND $relationships AS rel
            MATCH (source:Entity {name: rel.source, type: rel.source_type})
            MATCH (target:Entity {name: rel.target, type: rel.target_type})
            MERGE (source)-[r:RELATED_TO {relation: rel.relation}]->(target)
            SET r.description =
                CASE
                    WHEN rel.description <> ''
                    THEN rel.description
                    ELSE coalesce(r.description, '')
                END
            SET r.sources = reduce(
                acc = coalesce(r.sources, []), item IN rel.sources |
                CASE WHEN item IN acc THEN acc ELSE acc + item END
            )
        """, relationships=relationship_rows).consume()

    print("\nKnowledge graph updated successfully!")
    print("Paper:", filename)
    print("Entities processed:", len(entities))
    print("Relationships processed:", len(relationships))


def main():
    parser = argparse.ArgumentParser(description="Build or synchronize the Neo4j graph.")
    parser.add_argument("paper_name", nargs="?", help="Paper name without extension.")
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Preview a safe per-paper synchronization plan without writing.",
    )
    parser.add_argument(
        "--apply-sync",
        action="store_true",
        help="Apply the sync plan. Requires --sync.",
    )
    args = parser.parse_args()
    if args.apply_sync and not args.sync:
        parser.error("--apply-sync requires --sync.")
    build_graph(
        args.paper_name,
        sync=args.sync,
        apply_sync=args.apply_sync,
    )


if __name__ == "__main__":

    try:
        if driver is None:
            raise RuntimeError(
                "Neo4j driver is not installed. Install it with: pip install neo4j"
            )
        driver.verify_connectivity()
        main()

    except Exception as error:
        print("Error:", error)

    finally:
        if driver is not None:
            driver.close()
