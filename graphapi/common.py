import os
from py2neo import Graph, Node, Relationship
from tqdm import tqdm
from typing import List

url = os.getenv('NEO4J_URL', 'bolt://localhost:7687')
username = os.getenv('NEO4J_USER', 'neo4j')
password = os.getenv('NEO4J_PASSWORD', 'neo4j-123456')

def connect(url=url, username=username, password=password) -> Graph:
    """
    连接 Neo4j 数据库服务.
    
    :param url: Neo4j 数据库服务的 URL.
    :param username: 认证用户名.
    :param password: 认证密码.
    :return: 连接到 Neo4j 数据库服务的 Graph 对象.
    """
    graph = Graph(url, auth=(username, password))
    return graph


def batch_create_subgraph(
    graph: Graph,
    nodes: List[Node] | None = None,
    relationships: List[Relationship] | None = None,
    batch_size: int = 1000
) -> None:
    """
    高效批量创建子图，分别接收节点和关系列表
    
    参数:
    graph: 连接到Neo4j的Graph对象
    nodes: 包含Node对象的列表
    relationships: 包含Relationship对象的列表
    batch_size: 每批处理的实体数量，默认为1000
    
    返回:
    None
    """
    nodes = nodes or []
    relationships = relationships or []
    
    # 使用事务分批处理节点
    if nodes:
        tx = graph.begin()
        for i, node in enumerate(tqdm(nodes, total=len(nodes), desc=f"正在创建 {len(nodes)} 个节点...")):
            if i > 0 and i % batch_size == 0:
                graph.commit(tx)
                tx = graph.begin()
            tx.create(node)
        graph.commit(tx)
    
    # 使用事务分批处理关系
    if relationships:
        tx = graph.begin()
        for i, rel in enumerate(tqdm(relationships, total=len(relationships), desc=f"正在创建 {len(relationships)} 个关系...")):
            if i > 0 and i % batch_size == 0:
                graph.commit(tx)
                tx = graph.begin()
            tx.create(rel)
        graph.commit(tx)