# AI 测试研究项目

一个用于测试 AI 系统的综合性框架，专注于 MCP 协议合规性、智能体行为验证以及大语言模型幻觉率评估。使用 Python 和 pytest 构建，旨在提供专业的 AI 测试工作流。

## 🎯 项目概览

本项目为测试 AI 系统提供工具和方法论，重点关注：

- **MCP（模型上下文协议）合规性测试**
- **AI 智能体行为与交互验证**
- **大语言模型幻觉率与准确性评估**
- **自动化测试编排与报告生成**

本项目专为需要为现代 AI 应用构建健壮测试框架的 AI 测试工程师、研究人员和开发者设计。

## ✨ 核心特性

### 1. MCP 协议测试
- 全面的 MCP 服务器/客户端合规性验证
- 协议消息格式校验
- 上下文管理测试
- 错误处理与边界情况场景

### 2. AI 智能体测试
- 多轮对话测试
- 工具使用验证
- 记忆与上下文持久化
- 响应一致性验证

### 3. 大语言模型评估指标
- 幻觉率计算
- 准确率与精确率测量
- 响应相关性评分
- 事实一致性检查

### 4. 专业测试框架
- 集成 pytest 并包含自定义 Fixtures
- 参数化测试场景
- 自动化测试数据生成
- 全面的报告输出（Allure、HTML、JSON）

## 📁 项目结构

```
ai-test-study/
├── config/                 # 配置文件
│   ├── mcp_config.yaml    # 协议设置
│   └── evaluation_config.yaml # 评估指标配置
├── core/                   # 核心框架模块
│   ├── mcp_client.py      # MCP 协议客户端
│   ├── agent_tester.py    # AI 智能体测试工具
│   ├── evaluator.py       # 大语言模型评估指标
├── tests/                  # 测试套件
│   ├── test_mcp_protocol.py
│   ├── test_agent_behavior.py
│   ├── test_hallucination.py
│   └── fixtures/          # 自定义 pytest Fixtures
├── data/                  # 测试数据集
│   ├── sample_questions.json
│   ├── fact_checking_dataset.csv
│   └── agent_scenarios.yaml
├── scripts/               # 实用脚本
│   ├── run_evaluation.py
│   ├── generate_report.py
│   └── benchmark_compare.py
├── examples/              # 使用示例
│   ├── basic_mcp_test.py
│   ├── agent_evaluation.py
│   └── hallucination_analysis.py
├── docs/                  # 文档
│   ├── evaluation_metrics.md
│   └── mcp_testing_guide.md
├── requirements.txt       # Python 依赖项
├── pytest.ini            # pytest 配置
├── .env.example          # 环境变量模板
└── README.md             # 本文件
```

## 🚀 快速开始

### 环境要求
- Python 3.8+
- pip（Python 包管理器）
- 对 MCP 协议和 AI 测试概念有基本了解

### 安装步骤

```bash
# 克隆仓库
git clone <your-repo-url>
cd ai-test-study

# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# macOS/Linux:
source venv/bin/activate
# Windows:
# venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# 设置环境配置
cp .env.example .env
# 根据你的设置编辑 .env 文件
```

### 基本用法

#### 1.运行 MCP 协议测试
```bash
# 运行所有 MCP 协议测试
pytest tests/test_mcp_protocol.py -v

# 使用特定标记运行
pytest tests/ -m mcp -v
```

#### 2.评估 AI 智能体行为
```bash
# 运行智能体行为测试
pytest tests/test_agent_behavior.py -v

# 生成评估报告
python scripts/run_evaluation.py --test-type agent --output reports/
```

#### 3.测量大语言模型幻觉率
```bash
# 运行幻觉评估
pytest tests/test_hallucination.py -v

# 分析特定数据集
python scripts/run_evaluation.py --dataset data/fact_checking_dataset.csv --metrics hallucination
```

## 📊评估指标

### 幻觉率
计算包含虚构或无法核实信息的响应百分比：
```
幻觉率 = (产生幻觉的响应数 / 总响应数) × 100%
```

### 准确度指标
- **精确率**: 正确正向预测 / 总正向预测
- **召回率**: 正确正向预测 / 实际正向样本
- **F1 分数**: 精确率和召回率的调和平均数

### 响应质量
- **相关性得分**: 响应对查询的回应程度
- **连贯性得分**: 响应内部的逻辑一致性
- **事实一致性**: 与已验证事实的吻合度

### 智能体性能
- **工具使用准确性**: 正确选择和执行工具的能力
- **上下文保留度**: 维持对话上下文的能力
- **错误恢复率**: 处理错误或模糊输入的能力

## 🧪测试场景

### MCP 协议测试
- 服务器初始化与握手
- 上下文管理操作
- 消息序列化/反序列化
- 错误响应处理
- 连接稳定性与重连机制

### 智能体行为测试
- 单轮与多轮对话
- 工具调用与参数验证
- 跨会话的记忆持久性
- 边界情况处理（空输入、最大长度等）
- 安全与隐私合规性

### 幻觉检测测试
- 事实陈述验证
- 数值准确性校验
- 时序一致性检查
- 逻辑矛盾检测
- 来源归属验证

## 🔧配置说明

### MCP 配置 (config/mcp_config.yaml)
```yaml
mcp:
  server:
    host: "localhost"
    port: 8000
    protocol: "http"
  
  client:
    timeout: 30
    retry_attempts: 3
    connection_pool: 10
  
  testing:
    message_size_limit: 1048576  # 1MB
    context_window: 8192
    validation_strictness: "high"
```

### 评估配置 (config/evaluation_config.yaml)
```yaml
evaluation:
  hallucination:
    threshold: 0.15  # 最大可接受比例 15%
    metrics: ["factual", "numerical", "temporal", "logical"]
  
  accuracy:
    precision_weight: 0.4
    recall_weight: 0.4
    f1_weight: 0.2
  
  reporting:
    format: ["json", "html", "csv"]
    output_dir: "./reports"
    include_details: true
```

## 📈结果示例

### 幻觉率分析
```json
{
  "total_queries": 1000,
  "hallucinated_responses": 85,
  "hallucination_rate": "8.5%",
  "breakdown": {
    "factual_errors": 45,
    "numerical_errors": 20,
    "temporal_errors": 12,
    "logical_errors": 8
  },
  "confidence_interval": ["7.2%", "9.8%"]
}
```

### 智能体性能报告
```json
{
  "agent_id": "test_agent_v1",
  "total_interactions": 500,
  "success_rate": "94.2%",
  "average_response_time": 1.45,
  "tool_usage_accuracy": "96.8%",
  "context_retention_score": "92.3/100",
  "error_recovery_rate": "88.7%"
}
```

## 👨‍💻开发指南

### 添加新的测试用例
```python
import pytest
from core.evaluator import HallucinationEvaluator

class TestNewScenario:
    @pytest.fixture
    def evaluator(self):
        return HallucinationEvaluator()
    
    def test_factual_consistency(self, evaluator):
        query = "法国的首都是哪里？"
        response = "法国的首都是巴黎。"
        facts = ["巴黎是法国的首都"]
        
        result = evaluator.check_factual_consistency(query, response, facts)
        assert result["is_factual"] == True
        assert result["confidence"] > 0.95
```

### 扩展评估指标
```python
from core.evaluator import BaseEvaluator

class CustomEvaluator(BaseEvaluator):
    def calculate_novelty_score(self, response, training_data):
        """计算响应相对于训练数据的新颖度得分。"""
        # 在此处实现
        pass
    
    def assess_creativity(self, query, response):
        """评估响应的创造性。"""
        # 在此处实现
        pass
```

## 🎯面试亮点

### 技术深度展示
1. **MCP 协议专业知识**: 完整的协议实现与测试
2. **AI 测试方法论**: 系统化的 AI 系统验证方法
3. **指标设计**: 针对幻觉和准确性的自定义评估指标
4. **框架架构**: 可扩展、可维护的测试框架设计

### 实际应用场景
- **AI 产品质量保障**: 确保 AI 行为的可靠性
- **模型对比**: 用于模型选择的客观指标
- **持续集成**: AI 开发流程中的自动化测试
- **合规性验证**: 确保 AI 系统满足监管要求

### 技能展示
- Python 编程与 pytest 框架
- 协议设计与测试 (MCP)
- 统计分析与指标设计
- 测试自动化与编排
- 文档编写与报告生成

## 📚学习资源

### 项目内包含
- **docs/mcp_testing_guide.md**：全面的 MCP 测试教程
- **docs/evaluation_metrics.md**：详细的指标说明
- **examples/**：可运行的代码示例
- **data/**：用于练习的样本数据集

### 推荐阅读
1. [模型上下文协议规范](https:// spec.Modelcontextprotocol.io/)
2. 《测试 AI 系统：实用指南》
3. 《大语言模型评估：方法与指标》
4. 《基于智能体的系统测试模式》

## 🤝贡献

1. Fork 本仓库
2. 创建特性分支 (git checkout -b feature/amazing-feature)
3. 提交更改 (git commit -m '添加了某某功能')
4. 推送到分支 (git push origin feature/amazing-feature)
5. 开启一个 Pull Request

### 开发指南
- 为新功能编写测试
- 同步更新文档
- 遵循现有代码风格
- 为新函数添加类型注解
- 在 docs/ 中包含使用示例

## 📄许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。
## 🙏致谢

- MCP 协议社区
- AI 测试研究社区
- 贡献者与测试者
- 使之成为可能的开源项目

## 📞联系

对于问题、建议或合作:
- GitHub Issues: [项目问题](https://github.com/lucky-x1n/ai测试一下研究/问题)
- 邮箱: huangcheng57@126.com

---

**如果你觉得这个项目有用，请给个 Star！** ⭐

*为 AI 测试社区用❤️构建*