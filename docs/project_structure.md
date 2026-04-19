# AI Testing Study - Project Structure

This document outlines the project structure, explaining the purpose of each directory and file.

## Project Overview

```
ai-test-study/
├── README.md                 # Project documentation and overview
├── pyproject.toml           # Python project configuration and dependencies
├── requirements.txt         # Python dependencies (legacy)
├── .env.example            # Environment variables template
├── .gitignore              # Git ignore rules
├── pytest.ini              # Pytest configuration
├── config/                 # Configuration files
│   └── mcp_config.yaml    # MCP and testing configuration
├── core/                   # Core implementation modules
│   ├── __init__.py
│   ├── mcp_client.py      # MCP protocol client and testing
│   ├── agent_tester.py    # Agent behavior testing framework
│   └── evaluator.py       # LLM evaluation and hallucination detection
├── tests/                  # Test suites
│   ├── __init__.py
│   ├── test_mcp_protocol.py    # MCP protocol tests
│   ├── test_agent_behavior.py  # Agent behavior tests
│   └── test_hallucination.py   # Hallucination detection tests
├── data/                   # Sample datasets
│   ├── sample_questions.json     # Sample questions for evaluation
│   └── fact_checking_dataset.csv # Fact-checking dataset
├── scripts/                # Utility scripts
│   └── run_evaluation.py  # Command-line evaluation tool
├── examples/               # Example implementations
│   └── mcp_server_example.py  # Simple MCP server example
└── docs/                   # Documentation
    ├── evaluation_metrics.md  # Detailed evaluation metrics
    └── project_structure.md   # This file
```

## Detailed Description

### Root Directory

| File | Purpose |
|------|---------|
| `README.md` | Main project documentation, installation, usage, examples |
| `pyproject.toml` | Modern Python project configuration with dependencies |
| `requirements.txt` | Legacy dependencies file (for compatibility) |
| `.env.example` | Template for environment variables |
| `.gitignore` | Files and directories to ignore in Git |
| `pytest.ini` | Pytest configuration for test execution |

### config/ - Configuration Files

Contains all configuration files for the project.

| File | Purpose |
|------|---------|
| `mcp_config.yaml` | Comprehensive configuration for MCP testing, agent evaluation, and hallucination detection |

### core/ - Core Implementation

Contains the main implementation modules.

#### `core/mcp_client.py`
- MCP (Model Context Protocol) client implementation
- Connection management and protocol handling
- Test runner for MCP server compliance
- Performance measurement and reporting

#### `core/agent_tester.py`
- Agent behavior testing framework
- Conversation flow testing
- Tool usage validation
- Context retention assessment
- Error handling evaluation

#### `core/evaluator.py`
- LLM response evaluation and hallucination detection
- Factual accuracy assessment
- Response quality metrics (relevance, coherence, fluency)
- Batch evaluation and reporting

### tests/ - Test Suites

Contains comprehensive test suites for each module.

#### `tests/test_mcp_protocol.py`
- MCP protocol compliance tests
- Connection and message validation
- Session management tests
- Performance and load testing

#### `tests/test_agent_behavior.py`
- Agent conversation flow tests
- Tool usage accuracy tests
- Context retention validation
- Error handling scenarios
- Performance and edge cases

#### `tests/test_hallucination.py`
- Hallucination detection tests
- Factual accuracy validation
- Numerical and temporal consistency
- Logical coherence checks
- Batch evaluation tests

### data/ - Sample Datasets

Contains sample data for testing and demonstration.

#### `data/sample_questions.json`
- Curated questions for LLM evaluation
- Multiple categories (factual, numerical, temporal, logical)
- Reference answers and ground truth
- Difficulty levels and metadata

#### `data/fact_checking_dataset.csv`
- Fact-checking dataset for training/evaluation
- Categorized questions and responses
- Factual correctness labels
- Confidence scores

### scripts/ - Utility Scripts

Contains command-line tools and utilities.

#### `scripts/run_evaluation.py`
- Command-line interface for running evaluations
- Supports multiple evaluation types
- Configurable thresholds and parameters
- Report generation and output formatting

### examples/ - Example Implementations

Contains example code and implementations.

#### `examples/mcp_server_example.py`
- Simple MCP server implementation
- Demonstrates MCP protocol handling
- Session management and error handling
- Ready-to-run example

### docs/ - Documentation

Contains project documentation.

#### `docs/evaluation_metrics.md`
- Detailed explanation of evaluation metrics
- Calculation methods and thresholds
- Performance benchmarks
- Implementation notes

#### `docs/project_structure.md`
- This file: project structure documentation

## Module Dependencies

```
core/mcp_client.py
├── httpx (HTTP client)
├── pydantic (data validation)
└── asyncio (async operations)

core/agent_tester.py
├── pydantic (data models)
├── typing (type hints)
└── logging (logging)

core/evaluator.py
├── sentence-transformers (semantic similarity)
├── scikit-learn (metrics calculation)
├── spacy (NLP processing)
├── nltk (text processing)
└── rouge-score (text similarity)
```

## Test Organization

Tests are organized by category and marked with pytest markers:

- `@pytest.mark.mcp` - MCP protocol tests
- `@pytest.mark.agent` - Agent behavior tests  
- `@pytest.mark.hallucination` - Hallucination detection tests
- `@pytest.mark.integration` - Integration tests
- `@pytest.mark.performance` - Performance tests
- `@pytest.mark.boundary` - Boundary/edge case tests

## Configuration Hierarchy

1. **Environment Variables** (highest priority)
   - Loaded from `.env` file
   - Override other configurations

2. **YAML Configuration Files**
   - `config/mcp_config.yaml`
   - Structured configuration with sections

3. **Code Defaults** (lowest priority)
   - Hardcoded defaults in code
   - Used when no other configuration exists

## Data Flow

1. **Input**: Test queries, agent responses, MCP messages
2. **Processing**: Evaluation modules apply metrics and checks
3. **Analysis**: Results aggregation and statistical analysis
4. **Output**: Reports, metrics, pass/fail determinations

## Extension Points

The project is designed to be extensible:

1. **New Evaluation Metrics**: Add to `core/evaluator.py`
2. **New Test Types**: Add to appropriate test file
3. **New Protocols**: Create new module in `core/` following MCP pattern
4. **New Datasets**: Add to `data/` with consistent format
5. **New Scripts**: Add to `scripts/` with CLI interface

## Development Workflow

1. **Setup**: `pip install -e ".[dev]"`
2. **Testing**: `pytest -v --cov=core`
3. **Linting**: `black . && flake8`
4. **Type Checking**: `mypy core/ tests/`
5. **Documentation**: Update relevant `.md` files

## Deployment

The project can be used in multiple ways:

1. **Library**: Import modules in other projects
2. **CLI Tool**: Use `scripts/run_evaluation.py`
3. **Test Framework**: Integrate with CI/CD pipelines
4. **Learning Tool**: Study AI testing methodologies

## Version Compatibility

- Python 3.8+
- Tested on macOS, Linux, Windows (WSL)
- Cross-platform dependencies
- Regular updates for dependency compatibility

---

*Last Updated: January 2024*  
*Version: 1.0.0*  
*Maintainer: AI Testing Study Team*