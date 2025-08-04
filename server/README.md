# TCM Symptom API Service

基于FastAPI构建的中医症状与方剂知识图谱API服务，提供症状类型查询、症状列表获取等功能接口。

## 项目结构

```
server/
├── app/
│   ├── api/
│   │   └── v1/
│   │       ├── api.py           # API路由聚合
│   │       └── endpoints/
│   │           └── symptom.py    # 症状相关接口
│   ├── core/
│   │   ├── config.py            # 配置管理
│   │   └── db.py                # 数据库连接
│   └── main.py                  # 应用入口
├── .env                         # 环境变量配置
├── requirements.txt             # 依赖管理
├── run.py                       # 启动脚本
└── README.md                    # 项目说明
```

## 环境要求

- Python 3.8+
- Neo4j 4.4+

## 安装步骤

1. 克隆项目并进入server目录
```bash
cd d:\workspace\src\tcm\server
```

2. 创建并激活虚拟环境
```bash
python -m venv venv
venv\Scripts\activate
```

3. 安装依赖
```bash
pip install -r requirements.txt
```

4. 配置环境变量（可选）
创建.env文件，覆盖默认配置：
```
NEO4J_URL=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
API_V1_STR=/api/v1
```

## 运行服务

```bash
python run.py
# 或启用热重载
python run.py --reload
```

服务默认运行在 http://localhost:8000

## API文档

- Swagger UI: http://localhost:8000/api/v1/docs
- ReDoc: http://localhost:8000/api/v1/redoc

## 已实现接口

### 症状相关接口
- `GET /api/v1/symptoms/types` - 获取所有症状类型
- `GET /api/v1/symptoms/types/{id}` - 获取指定类型下的症状列表
- `GET /api/v1/symptoms/types/{id}/count` - 获取指定类型下的症状数量

## 扩展指南

### 添加新接口
1. 在`app/api/v1/endpoints`目录下创建新的接口文件
2. 在`app/api/v1/api.py`中注册新的路由
3. 实现接口逻辑并添加适当的Pydantic模型

### 配置管理
所有配置项在`app/core/config.py`中定义，支持通过环境变量或.env文件覆盖

### 数据库连接
数据库连接逻辑在`app/core/db.py`中实现，使用FastAPI的依赖注入系统提供数据库连接