from tqdm import tqdm
import os
import json
from py2neo import Graph, Node, Relationship, NodeMatcher

def datapath(filename: str) -> str:
    """
    获取数据文件的绝对路径
    """
    return os.path.join(os.path.dirname(__file__), '../data', filename)


print("Loading taboo data...")
with open(datapath("graphbuild/taboo.json"), "r", encoding="utf-8") as f:
    data = json.load(f)


graph = Graph("bolt://localhost:7687", auth=("neo4j", "neo4j-123456"))


RELATION_NAME = "TABOO_WITH"

matcher = NodeMatcher(graph)
print("Loading symptom nodes...")
symptom_nodes = graph.run("MATCH (t:SymptomType)-[:INCLUDE_SYMPTOM]->(n:Symptom) with n, t.name as symptom_type RETURN n, symptom_type").data()
symptom_nodes = [{"node": item["n"], "type": item["symptom_type"]} for item in symptom_nodes]
print(f"Found {len(symptom_nodes)} symptom nodes.")
print("Loading herb nodes...")
herb_nodes = list(matcher.match("Herb").all())
print(f"Found {len(herb_nodes)} herb nodes.")


def find_symptom_nodes(expr):
    nodes = []
    if '.' in expr:
        secs = expr.split('.')
        type_name = secs[0]
        name = secs[1]
    else:
        type_name = None
        name = expr
    for item in symptom_nodes:
        node = item["node"]
        type_name_in_node = item["type"]
        if name in node["aliases"] and (type_name is None or type_name in type_name_in_node):
            nodes.append(node)
    return nodes


def find_herb_nodes(name):
    nodes = []
    for node in herb_nodes:
        if name in node["aliases"]:
            nodes.append(node)
    return nodes


print("Clearing existing taboo relationships...")
graph.run(f"MATCH ()-[r:{RELATION_NAME}]->() DELETE r")


for i, taboo in enumerate(data):
    print(f"Processing taboo {i+1}/{len(data)}")
    symptom = taboo["symptom"]
    herbs = taboo["taboo"]
    from_nodes = []
    for s in tqdm(symptom, desc="Finding symptom nodes"):
        from_nodes.extend(find_symptom_nodes(s))
    to_nodes = []
    for h in tqdm(herbs, desc="Finding herb nodes"):
        to_nodes.extend(find_herb_nodes(h))
    rels = []
    for from_node in from_nodes:
        for to_node in to_nodes:
            rel = Relationship(from_node, RELATION_NAME, to_node)
            rels.append(rel)
    
    for rel in tqdm(rels, desc="Creating relationships"):
        graph.merge(rel)


