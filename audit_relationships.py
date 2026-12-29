from services.neo4j_graph_builder import driver, DATABASE

try:
    with driver.session(database=DATABASE) as session:
        print("KNOWLEDGEGRAPH RELATIONSHIP COUNT:")
        result = session.run("""
            MATCH (e:Entity)-[r:RELATED_TO]->(t:Entity)
            MATCH (e)-[:MENTIONED_IN]->(p:Paper {filename: 'KnowledgeGraph.pdf'})
            RETURN count(r) AS relationships
        """)
        for record in result:
            print(dict(record))

        print("\nLSA CONNECTIONS:")
        result = session.run("""
            MATCH (e:Entity)
            WHERE toLower(e.name) = 'lsa'
            OPTIONAL MATCH (e)-[r:RELATED_TO]-(other:Entity)
            RETURN e.name AS name, e.type AS type,
                   count(r) AS connections
        """)
        for record in result:
            print(dict(record))
finally:
    if driver:
        driver.close()
