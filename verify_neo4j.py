from services.neo4j_graph_builder import driver, DATABASE

try:
    with driver.session(database=DATABASE) as session:
        print("LSA NODES:")
        result = session.run("""
            MATCH (e:Entity)
            WHERE toLower(e.name) = 'lsa'
            RETURN e.name AS name, e.type AS type
        """)
        for record in result:
            print(dict(record))

        print("\nKNOWLEDGEGRAPH PAPER:")
        result = session.run("""
            MATCH (p:Paper {filename: 'KnowledgeGraph.pdf'})
            OPTIONAL MATCH (e:Entity)-[:MENTIONED_IN]->(p)
            RETURN p.filename AS paper, count(DISTINCT e) AS entities
        """)
        for record in result:
            print(dict(record))
finally:
    if driver:
        driver.close()
