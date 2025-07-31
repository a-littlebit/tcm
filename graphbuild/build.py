import os
from tqdm import tqdm
import json
from py2neo import Graph, Node, Relationship, NodeMatcher
from typing import List

tqdm_config = {
    "mininterval": 10,
    "leave": True,
    "bar_format": "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]\n"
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

with open('prescriptions.json', 'r', encoding='utf-8') as f:
    prescriptions : list[dict] = json.load(f)

with open('symptoms.json', 'r', encoding='utf-8') as f:
    symptoms = json.load(f)

with open('herbs.json', 'r', encoding='utf-8') as f:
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
symptom_alias_nodes = []
relationships = []

prescription_nodes_map = {node['id']: node for node in matcher.match("PrescriptionItem")}

# 收集所有节点和关系
for symptom_type in tqdm(symptoms, desc="Collecting SymptomType and Symptom nodes", **tqdm_config):
    type_node = Node('SymptomType', **{
        "name": symptom_type['prefix']
    })
    symptom_type_nodes.append(type_node)

    for symptom in tqdm(symptom_type['value'], desc=f"Collecting Symptom nodes of {symptom_type['prefix']}", **tqdm_config):
        symptom_node = Node('Symptom', **{
            "name": symptom['name'],
            "aliases": '，'.join(symptom["aliases"]),
        })
        symptom_nodes.append(symptom_node)
        relationships.append(Relationship(type_node, 'INCLUDE_SYMPTOM', symptom_node))

        for alias in symptom['aliases']:
            alias_node = Node("SymptomAlias", alias=alias)
            symptom_alias_nodes.append(alias_node)
            relationships.append(Relationship(alias_node, "ALIAS_FOR_SYMPTOM", symptom_node))

        # 找到每个对应方剂
        for prescription_id in symptom['matched_medicine']:
            prescription_node = prescription_nodes_map.get(prescription_id)
            if prescription_node:
                relationships.append(Relationship(prescription_node, 'FUNCTIONS', symptom_node))

print('Submitting SymptomType, Symptom, and related nodes and relationships to Neo4j...')
batch_create_subgraph(
    link,
    nodes=symptom_type_nodes + symptom_nodes + symptom_alias_nodes,
    relationships=relationships
)


print('Creating Herb nodes and relationships...')
total = len(herbs)

herb_nodes = []
relationships = []

# 收集所有节点和关系
for herb in tqdm(herbs, desc="Collecting Herb nodes and relationships", **tqdm_config):
    herb_node = Node('Herb', **{
        "name": herb['name'],
        'aliases': '，'.join(herb['aliases'])
    })
    herb_nodes.append(herb_node)

    for node in prescription_nodes_map.values():
        for alias in herb['aliases']:
            if alias in node['ingredient']:
                relationships.append(Relationship(node, 'CONSIST_OF_HERB', herb_node))
                break

print('Submitting Herb nodes and relationships to Neo4j...')
batch_create_subgraph(
    link,
    nodes=herb_nodes,
    relationships=relationships
)
