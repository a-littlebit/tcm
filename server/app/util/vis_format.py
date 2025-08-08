from py2neo import Node, Relationship
from typing import List, Dict, Any, Optional
import colorsys
import json
from types import FunctionType

def is_json_serializable(obj: Any) -> bool:
    """检查对象是否可JSON序列化"""
    try:
        json.dumps(obj)
        return True
    except (TypeError, OverflowError):
        return False

def convert_to_json_serializable(obj: Any) -> Any:
    """将对象转换为JSON可序列化的类型"""
    # 如果是函数，直接移除
    if isinstance(obj, FunctionType):
        return None
    
    # 如果是字典，递归处理
    if isinstance(obj, dict):
        return {k: convert_to_json_serializable(v) for k, v in obj.items() if v is not None}
    
    # 如果是列表或元组，递归处理
    if isinstance(obj, (list, tuple)):
        return [convert_to_json_serializable(item) for item in obj]
    
    # 检查是否可序列化，不可则转换为字符串
    if not is_json_serializable(obj):
        return str(obj)
    
    return obj

def vis_format(
    nodes: List[Node],
    relationships: List[Relationship],
    label_display_fields: Dict[str, str],
    default_display_field: str = "name",
    node_style: Optional[Dict[str, Any]] = None,
    edge_style: Optional[Dict[str, Any]] = None,
    predefined_label_colors: Optional[Dict[str, str]] = None
) -> Dict[str, List[Dict[str, Any]]]:
    """
    将py2neo查询得到的节点和关系转换为vis.js所需的数据格式，确保JSON可序列化
    
    参数:
        nodes: py2neo查询得到的节点列表
        relationships: py2neo查询得到的关系列表
        label_display_fields: 字典，键为节点标签，值为该标签节点要显示的字段名
        default_display_field: 当节点标签不在label_display_fields中时使用的默认字段
        node_style: 节点的默认样式字典
        edge_style: 边的默认样式字典
        predefined_label_colors: 预定义的标签-颜色映射
    
    返回:
        符合vis.js要求且可JSON序列化的字典
    """
    # 初始化样式 - 确保基础样式可序列化
    default_node_style = {
        "shape": "box",
        "size": 30,
        "font": {"size": 14},
        "color": {
            "border": "#333", 
            "highlight": {"background": "#ffcc00"},
            "background": "#cccccc"
        }
    }
    default_edge_style = {
        "width": 2,
        "font": {"size": 12},
        "color": "#666"
    }
    
    # 合并并过滤用户自定义样式
    if node_style:
        filtered_node_style = convert_to_json_serializable(node_style)
        if isinstance(filtered_node_style, dict):
            default_node_style.update(filtered_node_style)
    
    if edge_style:
        filtered_edge_style = convert_to_json_serializable(edge_style)
        if isinstance(filtered_edge_style, dict):
            default_edge_style.update(filtered_edge_style)
    
    # 收集所有独特的节点标签
    all_labels = set()
    for node in nodes:
        all_labels.update(list(node.labels))
    all_labels = list(all_labels)
    num_labels = len(all_labels)
    
    # 为每个标签生成独特的颜色
    label_color_map = {}
    for i, label in enumerate(all_labels):
        hue = i / num_labels if num_labels > 0 else 0
        saturation = 0.7
        value = 0.9
        
        r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
        hex_color = '#{:02x}{:02x}{:02x}'.format(
            int(r * 255),
            int(g * 255),
            int(b * 255)
        )
        label_color_map[label] = hex_color
    
    # 应用预定义的颜色
    if predefined_label_colors:
        safe_colors = convert_to_json_serializable(predefined_label_colors)
        if isinstance(safe_colors, dict):
            for label, color in safe_colors.items():
                if label in label_color_map:
                    label_color_map[label] = color
    
    # 处理节点
    vis_nodes = []
    node_id_map = {}
    
    for node in nodes:
        node_id = node.identity
        node_id_map[node_id] = True
        
        node_labels = list(node.labels)
        primary_label = node_labels[0] if node_labels else "Node"
        
        display_field = label_display_fields.get(primary_label, default_display_field)
        
        # 获取显示文本
        if display_field in node:
            display_value = node[display_field]
            display_text = str(display_value) if display_value is not None else f"{primary_label}: {node_id}"
        else:
            display_text = f"{primary_label}: {node_id}"
        
        # 处理节点属性
        properties = {}
        for k, v in dict(node).items():
            safe_value = convert_to_json_serializable(v)
            if safe_value is not None:
                properties[k] = safe_value
        
        # 创建节点样式
        node_color = default_node_style["color"].copy()
        node_color["background"] = label_color_map.get(primary_label, "#cccccc")
        
        # 构建节点对象并确保可序列化
        vis_node = convert_to_json_serializable({
            "id": node_id,
            "label": display_text,
            "title": f"{primary_label}\n" + "\n".join([f"{k}: {v}" for k, v in properties.items()]),
            "labels": node_labels,
            "shape": default_node_style["shape"],
            "size": default_node_style["size"],
            "font": default_node_style["font"],
            "color": node_color
        })
        
        if vis_node:
            vis_nodes.append(vis_node)
    
    # 处理关系
    vis_edges = []
    for rel in relationships:
        start_id = rel.start_node.identity
        end_id = rel.end_node.identity
        
        if start_id in node_id_map and end_id in node_id_map:
            # 处理关系属性
            rel_properties = {}
            for k, v in dict(rel).items():
                safe_value = convert_to_json_serializable(v)
                if safe_value is not None:
                    rel_properties[k] = safe_value
            
            # 构建边对象并确保可序列化
            vis_edge = convert_to_json_serializable({
                "id": rel.identity,
                "from": start_id,
                "to": end_id,
                "label": rel.type,
                "width": default_edge_style["width"],
                "font": default_edge_style["font"],
                "color": default_edge_style["color"],
                "title": "\n".join([f"{k}: {v}" for k, v in rel_properties.items()])
            })
            
            if vis_edge:
                vis_edges.append(vis_edge)
    
    # 最终检查并转换整个结果
    result = convert_to_json_serializable({
        "nodes": vis_nodes,
        "edges": vis_edges
    })
    
    return result if result else {"nodes": [], "edges": []}


# 使用示例
if __name__ == "__main__":
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

    from py2neo import Node, Relationship
    from graphapi import connect
    
    # 获取测试节点和关系
    graph = connect()
    result = graph.run("MATCH (n:Symptom)<-[rel]-(m:SymptomType) RETURN n, rel, m LIMIT 10").data()
    nodes = [record["n"] for record in result] + [record["m"] for record in result]
    relationships = [record["rel"] for record in result]

    print("Nodes:", nodes, "Relationships:", relationships)
    
    # 转换为vis.js格式
    result = vis_format(
        nodes=[node for node in nodes if isinstance(node, Node)],
        relationships=[rel for rel in relationships if isinstance(rel, Relationship)],
        label_display_fields={
            "Symptom": "name",
            "Prescription": "name"
        }
    )
    
    # 打印转换结果
    print(json.dumps(result, indent=2, ensure_ascii=False))
    