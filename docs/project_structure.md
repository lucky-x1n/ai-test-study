# AI 测试研究 - 项目结构

本文档概述了项目结构，解释了每个目录和文件的用途。

## 项目概述

```
ai-test-study/
├── README.md                 # 项目文档和概述
├── pyproject.toml           # Python 项目配置和依赖项
├── requirements.txt         # Python 依赖项（遗留版本）
├── .env.example            # 环境变量模板
├── .gitignore              # Git 忽略规则
├── pytest.ini              # Pytest 配置
├── config/                 # 配置文件
│   └── mcp_config.yaml    # MCP 和测试配置
├── core/                   # 核心实现模块
│   ├── __init__.py
│   ├── mcp_client.py      # MCP 协议客户端和测试
│   ├── agent_tester.py    # 智能体行为测试框架
│   └── evaluator.py       # 大语言模型（LLM）评估和幻觉检测
├── tests/                  # 测试套件
│   ├── __init__.py
│   ├── test_mcp_protocol.py    # MCP 协议测试
│   ├── test_agent_behavior.py  # 智能体行为测试
│   └── test_hallucination.py   # 幻觉检测测试
├── data/                   # 示例数据集
│   ├── sample_questions.json     # 用于评估的示例问题
│   └── fact_checking_dataset.csv # 事实核查数据集
├── scripts/                # 实用脚本
│   └── run_evaluation.py  # 命令行评估工具
├── examples/               # 示例实现
│   └── mcp_server_example.py  # 简单的 MCP 服务器示例
└── docs/                   # 文档
    ├── evaluation_metrics.md  # 详细的评估指标说明
    └── project_structure.md   # 本文件
```

## 详细说明

### 根目录

| 文件 | 用途 |
|------|---------|
| `README.md` | 主要项目文档，包含安装、使用方法、示例等 |
| `pyproject.toml` | 现代 Python 项目配置文件，包含依赖项管理 |
| `requirements.txt` | 遗留依赖项文件（用于兼容） |
| `.env.example` | 环境变量模板文件 |
| `.gitignore` | Git 需忽略的文件和目录规则 |
| `pytest.ini` | 用于测试执行的 Pytest 配置 |

### config/ - 配置文件

包含项目的所有配置文件。

| 文件 | 用途 |
|------|---------|
| `mcp_config.yaml` | MCP 测试、智能体评估和幻觉检测的综合配置 |

### core/ - 核心实现

包含主要的实现模块。

#### `core/mcp_client.py`
- MCP（模型上下文协议）客户端实现
- 连接管理和协议处理
- MCP 服务器合规性测试运行器
- 性能测量和报告生成

#### `core/agent_tester.py`
- 智能体行为测试框架
- 对话流程测试
- 工具使用验证
- 上下文保留评估
- 错误处理评估

#### `core/evaluator.py`
- 大语言模型（LLM）响应评估和幻觉检测
- 事实准确性评估
- 响应质量指标（相关性、连贯性、流畅性）
- 批量评估和报告生成

### tests/ - 测试套件

包含每个模块的综合测试套件。

#### `tests/test_mcp_protocol.py`
- MCP 协议合规性测试
- 连接和消息验证
- 会话管理测试
- 性能和负载测试

#### `tests/test_agent_behavior.py`
- 智能体对话流程测试
- 工具使用准确性测试
- 上下文保留验证
- 错误处理场景测试
- 性能和边界案例测试

#### `tests/test_hallucination.py`
- 幻觉检测测试
- 事实准确性验证
- 数值和时间一致性检查
- 逻辑连贯性检查
- 批量评估测试

### data/ - 示例数据集

包含用于测试和演示的示例数据。

#### `data/sample_questions.json`
- 用于大语言模型评估的精选问题
- 多类别（事实类、数值类、时间类、逻辑类）
- 参考答案和基准事实
- 难度级别和元数据

#### `data/fact_checking_dataset.csv`
- 用于训练/评估的事实核查数据集
- 分类后的问题和响应
- 事实正确性标签
- 置信度分数

### scripts/ - 实用脚本

包含命令行工具和实用程序。

#### `scripts/run_evaluation.py`
- 用于运行评估的命令行界面
- 支持多种评估类型
- 可配置的阈值和参数
- 报告生成和输出格式化

### examples/ - 示例实现

包含示例代码和实现。

#### `examples/mcp_server_example.py`
- 简单的 MCP 服务器实现
- 演示 MCP 协议处理
- 会话管理和错误处理
- 可直接运行的示例

### docs/ - 文档

包含项目文档。

#### `docs/evaluation_metrics.md`
- 评估指标的详细说明
- 计算方法和阈值
- 性能基准
- 实现说明

#### `docs/project_structure.md`
- 本文件：项目结构文档

## 模块依赖

```
core/mcp_client.py
├── httpx (HTTP 客户端)
├── pydantic (数据验证)
└── asyncio (异步操作)

core/agent_tester.py
├── pydantic (数据模型)
├── typing (类型提示)
└── logging (日志记录)

core/evaluator.py
├── sentence-transformers (语义相似度)
├── scikit-learn (指标计算)
├── spacy (自然语言处理)
├── nltk (文本处理)
└── rouge-score (文本相似度)
```

## 测试组织

测试按类别组织，并使用 pytest 标记进行标注：

- `@pytest.mark.mcp` - MCP 协议测试
- `@pytest.mark.agent` - 智能体行为测试  
- `@pytest.mark.hallucination` - 幻觉检测测试
- `@pytest.mark.integration` - 集成测试
- `@pytest.mark.performance` - 性能测试
- `@pytest.mark.boundary` - 边界/边缘案例测试

## 配置层级

1. **环境变量**（最高优先级）
   - 从 `.env` 文件加载
   - 覆盖其他配置

2. **YAML 配置文件**
   - `config/mcp_config.yaml`
   - 带分区的结构化配置

3. **代码默认值**（最低优先级）
   - 代码中的硬编码默认值
   - 无其他配置时使用

## 数据流

1. **输入**：测试查询、智能体响应、MCP 消息
2. **处理**：评估模块应用指标和检查规则
3. **分析**：结果聚合和统计分析
4. **输出**：报告、指标、通过/失败判定

## 扩展点

项目设计为可扩展架构：

1. **新评估指标**：添加至 `core/evaluator.py`
2. **新测试类型**：添加至相应的测试文件
3. **新协议**：参照 MCP 模式在 `core/` 中创建新模块
4. **新数据集**：按统一格式添加至 `data/`
5. **新脚本**：添加至 `scripts/` 并实现命令行界面

## 开发工作流

1. **环境搭建**：`pip install -e ".[dev]"`
2. **测试执行**：`pytest -v --cov=core`
3. **代码格式化**：`black . && flake8`
4. **类型检查**：`mypy core/ tests/`
5. **文档更新**：更新相关 `.md` 文件

## 部署方式

项目支持多种使用方式：

1. **库引用**：在其他项目中导入模块
2. **命令行工具**：使用 `scripts/run_evaluation.py`
3. **测试框架**：集成至 CI/CD 流水线
4. **学习工具**：研究 AI 测试方法论

## 版本兼容性

- Python 3.8+
- 已在 macOS、Linux、Windows (WSL) 系统测试
- 跨平台依赖项
- 定期更新以保证依赖项兼容性

---

*最后更新时间：2024年1月*  
*版本：1.0.0*  
*维护者：AI 测试研究团队*