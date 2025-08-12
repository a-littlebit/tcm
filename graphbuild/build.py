import os
from tqdm import tqdm
import json
from py2neo import Graph, Node, Relationship, NodeMatcher
from typing import List

def datapath(filename: str) -> str:
    """
    获取数据文件的绝对路径
    """
    return os.path.join(os.path.dirname(__file__), '../data', filename)

tqdm_config = {
    "leave": True,
    "bar_format": "{l_bar}{bar}| {n_fmt}/{total_fmt} ({rate_fmt}) [{elapsed}<{remaining}]",
}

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
        print(f"正在创建 {len(nodes)} 个节点...")
        tx = graph.begin()
        for i, node in enumerate(tqdm(nodes, total=len(nodes), **tqdm_config)):
            if i > 0 and i % batch_size == 0:
                graph.commit(tx)
                tx = graph.begin()
            tx.create(node)
        graph.commit(tx)
    
    # 使用事务分批处理关系
    if relationships:
        print(f"正在创建 {len(relationships)} 个关系...")
        tx = graph.begin()
        for i, rel in enumerate(tqdm(relationships, total=len(relationships), **tqdm_config)):
            if i > 0 and i % batch_size == 0:
                graph.commit(tx)
                tx = graph.begin()
            tx.create(rel)
        graph.commit(tx)


neo_username = 'neo4j'
neo_pwd = os.getenv('NEO4J_PASSWORD', 'neo4j-123456')  # Default password if not set

link = Graph(
    "bolt://localhost:7687",
    auth=("neo4j", neo_pwd)
)

print('Connected to Neo4j database: ', link)
print('Loading data...')

with open(datapath('graphbuild/prescriptions.json'), 'r', encoding='utf-8') as f:
    prescriptions : list[dict] = json.load(f)

with open(datapath('graphbuild/symptoms.json'), 'r', encoding='utf-8') as f:
    symptoms = json.load(f)

with open(datapath('graphbuild/herbs.json'), 'r', encoding='utf-8') as f:
    herbs = json.load(f)
    

print('Data loaded successfully.')

print('Clearing existing data in neo4j...')
link.delete_all()
print('Existing data cleared.')

print('Building graph nodes and relationships...')
# 提前初始化 NodeMatcher
matcher = NodeMatcher(link)

print('Creating Prescription and PrescriptionItem nodes...')
total = len(prescriptions)

prescription_nodes = []
prescription_item_nodes = []
relationships = []

# 收集所有节点和关系
for prescription in tqdm(prescriptions, desc="Collecting Prescription and items", **tqdm_config):
    items = prescription.pop('items', [])
    prescription_node = Node('Prescription', **prescription)
    prescription_nodes.append(prescription_node)
    
    for item in items:
        item_node = Node('PrescriptionItem', **item)
        prescription_item_nodes.append(item_node)
        relationships.append(Relationship(prescription_node, 'HAS_ITEM', item_node))

print('Submitting nodes and relationships to Neo4j...')
batch_create_subgraph(
    link,
    nodes=prescription_nodes + prescription_item_nodes,
    relationships=relationships
)

print('Creating SymptomType and Symptom nodes...')

symptom_type_nodes = []
symptom_nodes = []
relationships = []

prescription_nodes_map = {node['id']: node for node in matcher.match("PrescriptionItem")}

# 收集所有节点和关系
for i, symptom_type in enumerate(symptoms):
    print(f"Processing symptom type {i+1}/{len(symptoms)}: {symptom_type['prefix']}")
    type_node = Node('SymptomType', **{
        "name": symptom_type['prefix']
    })
    symptom_type_nodes.append(type_node)

    for symptom in tqdm(
        symptom_type['value'],
        desc=f"Collecting Symptom nodes of {symptom_type['prefix']} ({i+1}/{len(symptoms)})",
        **tqdm_config
    ):
        symptom_node = Node('Symptom', **{
            "name": symptom['name'],
            "aliases": symptom["aliases"],
            "id": symptom["id"]
        })
        symptom_nodes.append(symptom_node)
        relationships.append(Relationship(type_node, 'INCLUDE_SYMPTOM', symptom_node))


print('Submitting SymptomType, Symptom, and related nodes and relationships to Neo4j...')
batch_create_subgraph(
    link,
    nodes=symptom_type_nodes + symptom_nodes,
    relationships=relationships
)

# 关联 PrescriptionItem 和 Symptom (如果一个PrescriptionItem的function包含该症状的任何一个alias)
print('Creating FUNCTIONS relationships between PrescriptionItem and Symptom...')
link.run("""
    MATCH (pi:PrescriptionItem), (s:Symptom)
    WHERE (pi.function CONTAINS s.name OR any(alias IN coalesce(s.aliases, []) WHERE pi.function CONTAINS alias))
    MERGE (pi)-[:FUNCTIONS]->(s)
""")

print('Creating SymptomAlias nodes and relationships...')
link.run("""
    MATCH (s:Symptom)
    UNWIND s.aliases AS aliasName
    WITH s, aliasName WHERE aliasName IS NOT NULL AND trim(aliasName) <> ""
    MERGE (a:SymptomAlias {name: aliasName})
    MERGE (a)-[:ALIAS_FOR_SYMPTOM]->(s);
""")


print('Creating Herb nodes and relationships...')
total = len(herbs)

herb_nodes = []

# 收集所有节点和关系
for herb in tqdm(herbs, desc="Collecting Herb nodes and relationships", **tqdm_config):
    herb_node = Node('Herb', **{
        "name": herb['name'],
        'aliases': herb['aliases']
    })
    herb_nodes.append(herb_node)

print('Submitting Herb nodes to Neo4j...')
batch_create_subgraph(
    link,
    nodes=herb_nodes
)

print('Creating relationships between PrescriptionItem and Herb...')
link.run("""
    MATCH (pi:PrescriptionItem), (h:Herb)
    WHERE any(alias IN coalesce(h.aliases, []) WHERE pi.ingredient CONTAINS alias)
    MERGE (pi)-[:CONSIST_OF_HERB]->(h)
""")

print('All data has been successfully loaded into Neo4j.')
