# AI Testing Study Project

A comprehensive framework for testing AI systems, focusing on MCP protocol compliance, Agent behavior validation, and LLM hallucination rate evaluation. Built with Python and pytest for professional AI testing workflows.

## 🎯 Project Overview

This project provides tools and methodologies for testing AI systems, with a focus on:

- **MCP (Model Context Protocol) compliance testing**
- **AI Agent behavior and interaction validation**
- **LLM hallucination rate and accuracy evaluation**
- **Automated test orchestration and reporting**

Designed for AI test engineers, researchers, and developers who need robust testing frameworks for modern AI applications.

## ✨ Key Features

### 1. **MCP Protocol Testing**
- Full MCP server/client compliance validation
- Protocol message format verification
- Context management testing
- Error handling and edge case scenarios

### 2. **AI Agent Testing**
- Multi-turn conversation testing
- Tool usage verification
- Memory and context persistence
- Response consistency validation

### 3. **LLM Evaluation Metrics**
- Hallucination rate calculation
- Accuracy and precision measurement
- Response relevance scoring
- Factual consistency checking

### 4. **Professional Test Framework**
- pytest integration with custom fixtures
- Parameterized test scenarios
- Automated test data generation
- Comprehensive reporting (Allure, HTML, JSON)

## 📁 Project Structure

```
ai-test-study/
├── config/                 # Configuration files
│   ├── mcp_config.yaml    # MCP protocol settings
│   └── evaluation_config.yaml # Evaluation metrics
├── core/                   # Core framework modules
│   ├── mcp_client.py      # MCP protocol client
│   ├── agent_tester.py    # AI Agent testing utilities
│   ├── evaluator.py       # LLM evaluation metrics
│   └── test_orchestrator.py # Test orchestration
├── tests/                  # Test suites
│   ├── test_mcp_protocol.py
│   ├── test_agent_behavior.py
│   ├── test_hallucination.py
│   └── fixtures/          # Custom pytest fixtures
├── data/                  # Test datasets
│   ├── sample_questions.json
│   ├── fact_checking_dataset.csv
│   └── agent_scenarios.yaml
├── scripts/               # Utility scripts
│   ├── run_evaluation.py
│   ├── generate_report.py
│   └── benchmark_compare.py
├── examples/              # Example usage
│   ├── basic_mcp_test.py
│   ├── agent_evaluation.py
│   └── hallucination_analysis.py
├── docs/                  # Documentation
│   ├── evaluation_metrics.md
│   └── mcp_testing_guide.md
├── requirements.txt       # Python dependencies
├── pytest.ini            # pytest configuration
├── .env.example          # Environment template
└── README.md             # This file
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip (Python package manager)
- Basic understanding of MCP protocol and AI testing concepts

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd ai-test-study

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment configuration
cp .env.example .env
# Edit .env with your settings
```

### Basic Usage

#### 1. Running MCP Protocol Tests
```bash
# Run all MCP protocol tests
pytest tests/test_mcp_protocol.py -v

# Run with specific markers
pytest tests/ -m mcp -v
```

#### 2. Evaluating AI Agent Behavior
```bash
# Run agent behavior tests
pytest tests/test_agent_behavior.py -v

# Generate evaluation report
python scripts/run_evaluation.py --test-type agent --output reports/
```

#### 3. Measuring LLM Hallucination Rate
```bash
# Run hallucination evaluation
pytest tests/test_hallucination.py -v

# Analyze specific dataset
python scripts/run_evaluation.py --dataset data/fact_checking_dataset.csv --metrics hallucination
```

## 📊 Evaluation Metrics

### Hallucination Rate
Calculates the percentage of responses containing fabricated or unverifiable information:
```
Hallucination Rate = (Number of hallucinated responses / Total responses) × 100%
```

### Accuracy Metrics
- **Precision**: Correct positive predictions / Total positive predictions
- **Recall**: Correct positive predictions / Actual positives
- **F1-Score**: Harmonic mean of precision and recall

### Response Quality
- **Relevance Score**: How well response addresses the query
- **Coherence Score**: Logical consistency within response
- **Factual Consistency**: Alignment with verified facts

### Agent Performance
- **Tool Usage Accuracy**: Correct tool selection and execution
- **Context Retention**: Ability to maintain conversation context
- **Error Recovery**: Handling of incorrect or ambiguous inputs

## 🧪 Test Scenarios

### MCP Protocol Tests
- Server initialization and handshake
- Context management operations
- Message serialization/deserialization
- Error response handling
- Connection stability and reconnection

### Agent Behavior Tests
- Single-turn and multi-turn conversations
- Tool invocation and parameter validation
- Memory persistence across sessions
- Boundary case handling (empty inputs, max length, etc.)
- Security and privacy compliance

### Hallucination Detection Tests
- Factual statement verification
- Numerical accuracy validation
- Temporal consistency checking
- Logical contradiction detection
- Source attribution verification

## 🔧 Configuration

### MCP Configuration (`config/mcp_config.yaml`)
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

### Evaluation Configuration (`config/evaluation_config.yaml`)
```yaml
evaluation:
  hallucination:
    threshold: 0.15  # 15% max acceptable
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

## 📈 Sample Results

### Hallucination Rate Analysis
```json
{
  "total_queries": 1000,
  "hallucinated_responses": 85,
  "hallucination_rate": 8.5%,
  "breakdown": {
    "factual_errors": 45,
    "numerical_errors": 20,
    "temporal_errors": 12,
    "logical_errors": 8
  },
  "confidence_interval": [7.2%, 9.8%]
}
```

### Agent Performance Report
```json
{
  "agent_id": "test_agent_v1",
  "total_interactions": 500,
  "success_rate": 94.2%,
  "average_response_time": 1.45,
  "tool_usage_accuracy": 96.8%,
  "context_retention_score": 92.3/100,
  "error_recovery_rate": 88.7%
}
```

## 👨‍💻 Development

### Adding New Test Cases
```python
import pytest
from core.evaluator import HallucinationEvaluator

class TestNewScenario:
    @pytest.fixture
    def evaluator(self):
        return HallucinationEvaluator()
    
    def test_factual_consistency(self, evaluator):
        query = "What is the capital of France?"
        response = "The capital of France is Paris."
        facts = ["Paris is the capital of France"]
        
        result = evaluator.check_factual_consistency(query, response, facts)
        assert result["is_factual"] == True
        assert result["confidence"] > 0.95
```

### Extending Evaluation Metrics
```python
from core.evaluator import BaseEvaluator

class CustomEvaluator(BaseEvaluator):
    def calculate_novelty_score(self, response, training_data):
        """Calculate how novel the response is compared to training data."""
        # Implementation here
        pass
    
    def assess_creativity(self, query, response):
        """Evaluate the creativity of the response."""
        # Implementation here
        pass
```

## 🎯 Interview Highlights

### Technical Depth Demonstrated
1. **MCP Protocol Expertise**: Full protocol implementation and testing
2. **AI Testing Methodology**: Systematic approach to AI system validation
3. **Metrics Design**: Custom evaluation metrics for hallucination and accuracy
4. **Framework Architecture**: Scalable, maintainable test framework design

### Real-World Applications
- **Quality Assurance for AI Products**: Ensure reliable AI behavior
- **Model Comparison**: Objective metrics for model selection
- **Continuous Integration**: Automated testing for AI development pipelines
- **Compliance Verification**: Ensure AI systems meet regulatory requirements

### Skills Showcased
- Python programming and pytest framework
- Protocol design and testing (MCP)
- Statistical analysis and metric design
- Test automation and orchestration
- Documentation and reporting

## 📚 Learning Resources

### Included in Project
- `docs/mcp_testing_guide.md`: Comprehensive MCP testing tutorial
- `docs/evaluation_metrics.md`: Detailed metric explanations
- `examples/`: Working code examples
- `data/`: Sample datasets for practice

### Recommended Reading
1. [Model Context Protocol Specification](https://spec.modelcontextprotocol.io/)
2. "Testing AI Systems: A Practical Guide"
3. "LLM Evaluation: Methods and Metrics"
4. "Agent-Based System Testing Patterns"

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Guidelines
- Write tests for new features
- Update documentation accordingly
- Follow existing code style
- Add type hints for new functions
- Include example usage in docs/

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- MCP Protocol community
- AI testing research community
- Contributors and testers
- Open source projects that made this possible

## 📞 Contact

For questions, suggestions, or collaborations:
- GitHub Issues: [Project Issues](https://github.com/yourusername/ai-test-study/issues)
- Email: your.email@example.com

---

**Star this repo if you find it useful!** ⭐

*Built with ❤️ for the AI testing community*