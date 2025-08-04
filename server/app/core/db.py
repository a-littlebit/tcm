from py2neo import Graph
from typing import Generator
from .config import settings
from graphapi.common import connect

db = None


def get_db() -> Generator[Graph, None, None]:
    """获取Neo4j数据库连接的依赖项

    Yields:
        Generator[Graph, None, None]: Neo4j数据库连接实例
    """
    global db
    if db is None:
        try:
            db = connect()
        except Exception as e:
            db = None
            print(f"Failed to connect to Neo4j: {e}")
            raise e
    yield db