from py2neo import Graph, Node, Relationship
import random
import json
from typing import Dict, List, Tuple

class KnowledgeGraphExplorer:
    def __init__(self, graph: Graph):
        """初始化        初始化图谱连接，接受Graph类型参数
        """
        self.graph = graph
        
    def get_random_start_node(self) -> str:
        """获取一个随机的起始节点ID"""
        result = self.graph.run("MATCH (n) RETURN id(n) AS node_id ORDER BY rand() LIMIT 1").data()
        return result[0]["node_id"] if result else None
    
    def get_subgraph(self, depth: int = 10, max_nodes: int = 100) -> Tuple[List[Node], List[Relationship]]:
        """
        获取一个随机子图，不依赖APOC插件
        
        参数:
            depth: 子图扩展深度
            max_nodes: 最大节点数量
            
        返回:
            节点列表和关系列表
        """
        start_node_id = self.get_random_start_node()
        if not start_node_id:
            return [], []
        
        # 构建查询，确保语法正确
        query = f"""
            // 首先获取从起点出发的所有相关节点
            MATCH (start) WHERE id(start) = {start_node_id}
            MATCH p = (start)-[*0..{depth}]-(related)
            WITH COLLECT(DISTINCT nodes(p)) AS nodeCollections
            // 展平节点集合并去重，得到所有相关节点
            UNWIND nodeCollections AS nc
            UNWIND nc AS node
            WITH DISTINCT node AS all_nodes
            LIMIT {max_nodes}  // 限制节点数量（根据需要调整）
            // 现在匹配所有两端都在all_nodes中的关系
            WITH COLLECT(all_nodes) AS nodes_list
            MATCH (n)-[r]-(m)
            WHERE n IN nodes_list AND m IN nodes_list
            RETURN nodes_list AS nodes, COLLECT(DISTINCT r) AS relationships
        """
        
        try:
            result = self.graph.run(query).data()
            
            if not result or not result[0]["nodes"]:
                print("查询失败，尝试增加深度或扩大节点限制")
                # 如果第一次查询失败，尝试增加深度或扩大节点限制
                query = f"""
                MATCH (start) WHERE id(start) = {start_node_id}
                MATCH p = (start)-[*0..{min(depth + 1, 5)}]-(related)
                WITH nodes(p) AS all_nodes, relationships(p) AS all_rels
                UNWIND all_nodes AS node
                UNWIND all_rels AS rel
                WITH DISTINCT node, rel
                LIMIT {min(max_nodes * 2, 50)}
                RETURN collect(DISTINCT node) AS nodes, collect(DISTINCT rel) AS relationships
                """
                result = self.graph.run(query).data()
                
            if not result or not result[0]["nodes"]:
                return [], []
                
            nodes = result[0]["nodes"]
            relationships = result[0]["relationships"]
            
        except Exception as e:
            print(f"查询执行出错: {str(e)}")
            return [], []
            
        return nodes, relationships

# 使用示例
if __name__ == "__main__":
    import os
    import sys
    from pprint import pprint

    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

    from graphapi import connect
    
    try:
        # 创建Graph实例
        graph = connect()
        # 初始化探索器
        explorer = KnowledgeGraphExplorer(graph)
        
        # 获取子图（可以调整深度和最大节点数）
        nodes, relationships = explorer.get_subgraph(depth=2, max_nodes=20)
        
        # 构建结果字典
        result_dict = {
            "nodes": nodes,
            "relationships": relationships,
            "summary": {
                "node_count": len(nodes),
                "relationship_count": len(relationships)
            }
        }
        
        # 以带缩进的格式打印字典
        print("子图查询结果:")
        pprint(result_dict, indent=2, sort_dicts=False)
        
        # 可选：保存到文件
        # with open("subgraph_result.json", "w", encoding="utf-8") as f:
        #     json.dump(result_json, f, indent=2, ensure_ascii=False)
        
    except Exception as e:
        print(f"操作出错: {str(e)}")
