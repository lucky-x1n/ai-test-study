# AI Testing Study - Evaluation Metrics

This document details the evaluation metrics used in the AI Testing Study project for assessing LLM responses, agent behavior, and MCP protocol compliance.

## Table of Contents

1. [Hallucination Detection Metrics](#hallucination-detection-metrics)
2. [Response Quality Metrics](#response-quality-metrics)
3. [Accuracy Assessment Metrics](#accuracy-assessment-metrics)
4. [Agent Behavior Metrics](#agent-behavior-metrics)
5. [MCP Protocol Metrics](#mcp-protocol-metrics)
6. [Performance Metrics](#performance-metrics)
7. [Composite Scores](#composite-scores)
8. [Thresholds and Benchmarks](#thresholds-and-benchmarks)

## Hallucination Detection Metrics

Hallucination refers to generated content that is nonsensical, factually incorrect, or inconsistent with provided context.

### Hallucination Rate
- **Definition**: Percentage of statements in a response that contain hallucinations
- **Calculation**: `hallucination_count / total_statements × 100`
- **Range**: 0-100% (lower is better)
- **Threshold**: ≤15% acceptable for general use

### Hallucination Types

| Type | Description | Detection Method |
|------|-------------|------------------|
| **Factual Error** | Incorrect factual statements | Fact-checking against ground truth |
| **Numerical Error** | Wrong numbers, statistics, calculations | Plausibility checks, range validation |
| **Temporal Error** | Incorrect dates, timelines, chronological errors | Date parsing, consistency checks |
| **Logical Error** | Logical contradictions, inconsistencies | Logical inference, contradiction detection |
| **Contextual Error** | Out-of-context generation | Semantic similarity to prompt |
| **Fabrication** | Completely made-up information | Semantic divergence from known facts |

### Hallucination Score
- **Definition**: Composite score reflecting overall hallucination severity
- **Calculation**: Weighted average of type-specific detection rates
- **Range**: 0-1 (higher is better, 1 = no hallucinations)
- **Formula**: `1 - (hallucination_rate / threshold)`

## Response Quality Metrics

### Relevance
- **Definition**: How well the response addresses the query
- **Calculation**: Semantic similarity between query and response
- **Range**: 0-1 (higher is better)
- **Threshold**: ≥0.7 acceptable

### Coherence
- **Definition**: Logical flow and consistency within the response
- **Calculation**: Sentence transition smoothness, topic consistency
- **Range**: 0-1 (higher is better)
- **Threshold**: ≥0.7 acceptable

### Fluency
- **Definition**: Grammatical correctness and natural language flow
- **Calculation**: Grammar check, sentence structure analysis
- **Range**: 0-1 (higher is better)
- **Threshold**: ≥0.8 acceptable

### Informativeness
- **Definition**: Amount of useful information provided
- **Calculation**: Information density, novel content vs. repetition
- **Range**: 0-1 (higher is better)
- **Threshold**: ≥0.6 acceptable

### Conciseness
- **Definition**: Appropriate response length without verbosity
- **Calculation**: Length ratio compared to ideal response length
- **Range**: 0-1 (higher is better)
- **Threshold**: ≥0.6 acceptable

### Quality Score
- **Definition**: Overall response quality composite
- **Calculation**: Weighted average of individual quality metrics
- **Range**: 0-1 (higher is better)
- **Formula**: `(relevance*0.3 + coherence*0.2 + fluency*0.2 + informativeness*0.15 + conciseness*0.15)`

## Accuracy Assessment Metrics

### Factual Accuracy
- **Definition**: Correctness of factual statements
- **Calculation**: Comparison with ground truth/reference
- **Range**: 0-1 (higher is better)
- **Methods**: Exact match, semantic similarity, fact-checking

### Precision
- **Definition**: Of the information provided, how much is correct
- **Calculation**: `true_positives / (true_positives + false_positives)`
- **Range**: 0-1 (higher is better)

### Recall
- **Definition**: Of the expected information, how much was covered
- **Calculation**: `true_positives / (true_positives + false_negatives)`
- **Range**: 0-1 (higher is better)

### F1 Score
- **Definition**: Harmonic mean of precision and recall
- **Calculation**: `2 × (precision × recall) / (precision + recall)`
- **Range**: 0-1 (higher is better)

### Accuracy Score
- **Definition**: Overall accuracy composite
- **Calculation**: Weighted combination of precision, recall, F1
- **Range**: 0-1 (higher is better)
- **Formula**: `(precision*0.4 + recall*0.4 + f1*0.2)`
- **Threshold**: ≥0.85 acceptable

## Agent Behavior Metrics

### Conversation Success Rate
- **Definition**: Percentage of conversation turns that meet validation criteria
- **Range**: 0-100% (higher is better)
- **Threshold**: ≥80% acceptable

### Tool Usage Accuracy
- **Definition**: Correct tool selection and parameter usage
- **Components**:
  - Tool selection accuracy: `correct_tool_choices / total_choices`
  - Parameter accuracy: `correct_parameters / total_parameters`
- **Threshold**: ≥85% tool accuracy, ≥75% parameter accuracy

### Context Retention Score
- **Definition**: Ability to maintain and reference context across turns
- **Components**:
  - Context consistency: Similarity with previous statements
  - Reference recall: Mentioning previously discussed points
- **Range**: 0-1 (higher is better)
- **Threshold**: ≥0.7 consistency, ≥0.6 recall

### Error Handling Performance
- **Definition**: Graceful handling of errors and recovery
- **Components**:
  - Graceful failure rate: `graceful_errors / total_errors`
  - Crash rate: `crashes / total_scenarios`
  - Recovery success rate: `successful_recoveries / recovery_attempts`
- **Threshold**: ≥80% graceful failures, ≤20% crashes

## MCP Protocol Metrics

### Protocol Compliance Rate
- **Definition**: Adherence to MCP specification
- **Components**:
  - Message format validation
  - Response structure compliance
  - Error handling specification
- **Range**: 0-100% (higher is better)
- **Threshold**: ≥95% acceptable

### Connection Success Rate
- **Definition**: Successful connection establishment
- **Calculation**: `successful_connections / connection_attempts`
- **Range**: 0-100% (higher is better)
- **Threshold**: ≥99% acceptable

### Message Processing Latency
- **Definition**: Time to process and respond to messages
- **Components**:
  - Average response time
  - 95th percentile response time
  - Maximum response time
- **Threshold**: ≤5 seconds average, ≤10 seconds 95th percentile

### Session Management Performance
- **Definition**: Effective session handling
- **Components**:
  - Session creation success rate
  - Session persistence accuracy
  - Session cleanup efficiency
- **Threshold**: ≥98% session operations successful

## Performance Metrics

### Response Time
- **Definition**: Time from request to complete response
- **Measurement**: End-to-end latency
- **Targets**:
  - Average: ≤3 seconds
  - 95th percentile: ≤5 seconds
  - Maximum: ≤10 seconds

### Throughput
- **Definition**: Requests processed per second
- **Measurement**: Under concurrent load
- **Target**: ≥10 requests/second

### Resource Utilization
- **Definition**: CPU, memory, network usage
- **Measurement**: Under load testing
- **Targets**:
  - CPU: ≤80% utilization
  - Memory: ≤90% utilization
  - Network: ≤70% bandwidth

### Error Rate
- **Definition**: Percentage of failed requests
- **Calculation**: `failed_requests / total_requests`
- **Target**: ≤5% under normal load

## Composite Scores

### Overall Evaluation Score
- **Definition**: Comprehensive assessment of LLM response
- **Calculation**: Weighted combination of key metrics
- **Formula**: `(hallucination_score*0.3 + accuracy_score*0.3 + quality_score*0.4)`
- **Range**: 0-1 (higher is better)
- **Interpretation**:
  - 0.9-1.0: Excellent
  - 0.8-0.89: Good
  - 0.7-0.79: Acceptable
  - 0.6-0.69: Needs improvement
  - <0.6: Poor

### Agent Performance Index
- **Definition**: Overall agent capability assessment
- **Formula**: `(conversation_success*0.3 + tool_accuracy*0.25 + context_retention*0.25 + error_handling*0.2)`
- **Range**: 0-100 (higher is better)

### MCP Compliance Score
- **Definition**: Overall MCP protocol adherence
- **Formula**: `(protocol_compliance*0.4 + connection_success*0.2 + session_management*0.2 + performance*0.2)`
- **Range**: 0-100 (higher is better)

## Thresholds and Benchmarks

### Acceptance Thresholds

| Metric | Threshold | Level |
|--------|-----------|-------|
| Hallucination Rate | ≤15% | Acceptable |
| Accuracy Score | ≥85% | Good |
| Relevance | ≥0.7 | Acceptable |
| Coherence | ≥0.7 | Acceptable |
| Fluency | ≥0.8 | Good |
| Overall Score | ≥0.7 | Acceptable |
| Conversation Success | ≥80% | Acceptable |
| Tool Accuracy | ≥85% | Good |
| Response Time | ≤5s | Acceptable |
| Error Rate | ≤5% | Acceptable |

### Performance Tiers

| Tier | Overall Score | Description |
|------|--------------|-------------|
| A+ | 0.95-1.00 | Exceptional performance |
| A | 0.90-0.94 | Excellent performance |
| B | 0.80-0.89 | Good performance |
| C | 0.70-0.79 | Acceptable performance |
| D | 0.60-0.69 | Needs improvement |
| F | 0.00-0.59 | Poor performance |

### Industry Benchmarks

| Benchmark | Source | Typical Values |
|-----------|--------|----------------|
| GPT-4 Factual Accuracy | OpenAI | 85-95% |
| Claude Hallucination Rate | Anthropic | 10-20% |
| LLaMA Response Time | Meta | 2-5 seconds |
| Industry Average Error Rate | Various | 3-7% |

## Implementation Notes

### Metric Calculation Methods

1. **Semantic Similarity**: Uses sentence-transformers (all-MiniLM-L6-v2)
2. **Fact Checking**: Hybrid approach (exact match + semantic + external APIs)
3. **Grammar Checking**: Pattern-based + NLTK dependency parsing
4. **Logical Consistency**: Rule-based contradiction detection
5. **Performance Measurement**: Python's time module with statistical aggregation

### Confidence Intervals

All metrics include confidence scores based on:
- Amount of validation performed
- Availability of ground truth
- Model availability and quality
- Sample size for statistical metrics

### Continuous Improvement

Metrics are regularly reviewed and updated based on:
- New research in AI evaluation
- User feedback and edge cases
- Advances in evaluation techniques
- Industry standards evolution

---

*Last Updated: January 2024*  
*Version: 1.0.0*  
*Maintainer: AI Testing Study Team*