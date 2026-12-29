import os
import importlib

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv():
        """Load basic KEY=VALUE entries when python-dotenv is unavailable."""
        env_file = os.path.join(os.getcwd(), ".env")
        if not os.path.isfile(env_file):
            return False

        with open(env_file, encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip("\"'")
                if key:
                    os.environ.setdefault(key, value)
        return True

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")


def get_driver():
    if not all([NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD]):
        raise ValueError("Neo4j credentials are missing in .env")

    try:
        GraphDatabase = importlib.import_module("neo4j").GraphDatabase
    except ImportError as exc:
        raise ImportError(
            "The Neo4j Python driver is not installed. Install it with 'pip install neo4j'."
        ) from exc

    driver = GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
    )

    driver.verify_connectivity()

    return driver


if __name__ == "__main__":
    try:
        driver = get_driver()
        print("Successfully connected to Neo4j!")

        with driver.session(database=NEO4J_DATABASE) as session:
            result = session.run("RETURN 'Knowledge Graph Database Connected' AS message")
            print(result.single()["message"])

        driver.close()

    except Exception:
            import traceback
            traceback.print_exc()