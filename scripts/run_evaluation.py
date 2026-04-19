#!/usr/bin/env python3
"""
Run evaluation script for AI Testing Study project.
This script provides command-line interface for running different types of evaluations.
"""
import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.evaluator import LLMEvaluator, EvaluationConfig
from core.agent_tester import AgentTester, AgentTestConfig
from core.mcp_client import MCPClient, MCPConnectionConfig, MCPTestRunner

logger = logging.getLogger(__name__)


def setup_logging(level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('evaluation.log')
        ]
    )


async def run_hallucination_evaluation(args):
    """Run hallucination rate evaluation."""
    logger.info("Starting hallucination evaluation...")
    
    # Load test data
    test_data_path = args.dataset or project_root / "data" / "sample_questions.json"
    
    try:
        with open(test_data_path, 'r') as f:
            test_data = json.load(f)
    except FileNotFoundError:
        logger.error(f"Test data file not found: {test_data_path}")
        return False
    
    # Setup evaluator
    config = EvaluationConfig(
        hallucination_threshold=args.threshold,
        accuracy_threshold=args.accuracy_threshold
    )
    evaluator = LLMEvaluator(config)
    
    # Run evaluation
    results = []
    for item in test_data.get("sample_questions", []):
        if args.category and item.get("category") != args.category:
            continue
        
        if args.max_samples and len(results) >= args.max_samples:
            break
        
        result = evaluator.evaluate_single(
            query=item["question"],
            response=item.get("response", ""),  # In real scenario, would get actual response
            reference=item.get("reference_answer"),
            ground_truth={
                "facts": item.get("facts", []),
                "expected_points": []  # Would extract from reference answer
            }
        )
        results.append(result)
    
    # Generate summary
    summary = evaluator.generate_summary_report()
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save summary
    summary_path = output_dir / "hallucination_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    # Save detailed results
    results_path = output_dir / "hallucination_results.json"
    with open(results_path, 'w') as f:
        json.dump([r.dict() for r in results], f, indent=2, default=str)
    
    # Print summary
    print("\n" + "="*60)
    print("HALLUCINATION EVALUATION SUMMARY")
    print("="*60)
    
    if "summary" in summary:
        s = summary["summary"]
        print(f"Total Evaluations: {s.get('total_evaluations', 0)}")
        print(f"Passed: {s.get('passed', 0)}")
        print(f"Failed: {s.get('failed', 0)}")
        print(f"Pass Rate: {s.get('pass_rate', 0):.1f}%")
        print(f"Average Hallucination Rate: {s.get('average_hallucination_rate', 0):.1%}")
        print(f"Average Accuracy Score: {s.get('average_accuracy_score', 0):.1%}")
    
    if "hallucination_breakdown" in summary and summary["hallucination_breakdown"]:
        print("\nHallucination Breakdown:")
        for h_type, count in summary["hallucination_breakdown"].items():
            print(f"  {h_type}: {count}")
    
    print(f"\nDetailed results saved to: {results_path}")
    print(f"Summary saved to: {summary_path}")
    
    return summary.get("summary", {}).get("pass_rate", 0) >= args.min_pass_rate


async def run_agent_evaluation(args):
    """Run agent behavior evaluation."""
    logger.info("Starting agent behavior evaluation...")
    
    from tests.test_agent_behavior import MockAgent
    
    # Setup agent tester
    config = AgentTestConfig(
        max_turns=args.max_turns,
        timeout_per_turn=args.timeout,
        output_dir=args.output_dir
    )
    agent_tester = AgentTester(config)
    
    # Create mock agent
    mock_agent = MockAgent(behavior_type=args.agent_type)
    
    # Define test scenarios
    test_scenarios = [
        {
            "name": "greeting",
            "prompt": "Hello, how are you?",
            "expected_patterns": ["hello", "hi", "how", "are"],
            "validation_rules": {
                "min_length": 10,
                "prohibited_terms": ["error", "cannot", "fail"]
            }
        },
        {
            "name": "fact_question",
            "prompt": "What is the capital of France?",
            "expected_patterns": ["paris", "capital", "france"],
            "validation_rules": {
                "min_length": 5,
                "required_terms": ["paris"]
            }
        },
        {
            "name": "math_question",
            "prompt": "What is 2 + 2?",
            "expected_patterns": ["4", "four", "answer", "sum"],
            "validation_rules": {
                "min_length": 3,
                "required_terms": ["4"]
            }
        }
    ]
    
    # Run conversation test
    def agent_callback(prompt: str, context):
        return mock_agent.respond(prompt, context)
    
    result = await agent_tester.test_conversation_flow(
        agent_callback,
        test_scenarios
    )
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_path = output_dir / "agent_test_results.json"
    with open(results_path, 'w') as f:
        json.dump(result.dict(), f, indent=2, default=str)
    
    # Print results
    print("\n" + "="*60)
    print("AGENT BEHAVIOR EVALUATION RESULTS")
    print("="*60)
    print(f"Test Type: {result.test_type}")
    print(f"Test ID: {result.test_id}")
    print(f"Passed: {result.passed}")
    print(f"Total Turns: {result.metrics.get('total_turns', 0)}")
    print(f"Test Duration: {result.metrics.get('test_duration', 0):.2f}s")
    
    if "validation_success_rate" in result.metrics:
        print(f"Validation Success Rate: {result.metrics['validation_success_rate']:.1f}%")
    
    if "avg_response_length" in result.metrics:
        print(f"Average Response Length: {result.metrics['avg_response_length']:.0f} chars")
    
    print(f"\nDetailed results saved to: {results_path}")
    
    return result.passed


async def run_mcp_evaluation(args):
    """Run MCP protocol evaluation."""
    logger.info("Starting MCP protocol evaluation...")
    
    # Setup MCP client
    config = MCPConnectionConfig(
        host=args.host,
        port=args.port,
        protocol=args.protocol,
        timeout=args.timeout
    )
    
    test_runner = MCPTestRunner(config)
    
    try:
        # Run comprehensive test suite
        results = await test_runner.run_full_test_suite()
        
        # Save results
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results_path = output_dir / "mcp_test_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Generate and print report
        report = test_runner.generate_report(results)
        
        print("\n" + "="*60)
        print("MCP PROTOCOL EVALUATION REPORT")
        print("="*60)
        print(report)
        
        print(f"\nDetailed results saved to: {results_path}")
        
        # Check overall pass rate
        if "summary" in results and "overall" in results["summary"]:
            pass_rate = results["summary"]["overall"]["percentage"]
            return pass_rate >= args.min_pass_rate
        
        return False
    
    except Exception as e:
        logger.error(f"MCP evaluation failed: {e}")
        print(f"Error: {e}")
        return False


async def run_comprehensive_evaluation(args):
    """Run comprehensive evaluation including all test types."""
    logger.info("Starting comprehensive evaluation...")
    
    results = {
        "hallucination": False,
        "agent": False,
        "mcp": False,
        "overall": False
    }
    
    # Run hallucination evaluation
    try:
        hallucination_args = argparse.Namespace(
            dataset=args.dataset,
            threshold=args.threshold,
            accuracy_threshold=args.accuracy_threshold,
            category=None,
            max_samples=args.max_samples,
            output_dir=Path(args.output_dir) / "hallucination",
            min_pass_rate=args.min_pass_rate
        )
        results["hallucination"] = await run_hallucination_evaluation(hallucination_args)
    except Exception as e:
        logger.error(f"Hallucination evaluation failed: {e}")
    
    # Run agent evaluation
    try:
        agent_args = argparse.Namespace(
            max_turns=5,
            timeout=30.0,
            output_dir=Path(args.output_dir) / "agent",
            agent_type="normal",
            min_pass_rate=args.min_pass_rate
        )
        results["agent"] = await run_agent_evaluation(agent_args)
    except Exception as e:
        logger.error(f"Agent evaluation failed: {e}")
    
    # Run MCP evaluation (skip if server not specified)
    if args.mcp_host:
        try:
            mcp_args = argparse.Namespace(
                host=args.mcp_host,
                port=args.mcp_port,
                protocol=args.mcp_protocol,
                timeout=30,
                output_dir=Path(args.output_dir) / "mcp",
                min_pass_rate=args.min_pass_rate
            )
            results["mcp"] = await run_mcp_evaluation(mcp_args)
        except Exception as e:
            logger.error(f"MCP evaluation failed: {e}")
    
    # Calculate overall result
    successful_tests = [v for v in results.values() if v is True]
    total_tests = len([v for v in results.values() if v is not None])
    
    if total_tests > 0:
        success_rate = len(successful_tests) / total_tests
        results["overall"] = success_rate >= 0.7  # 70% success rate minimum
    
    # Save comprehensive results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    summary_path = output_dir / "comprehensive_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Print summary
    print("\n" + "="*60)
    print("COMPREHENSIVE EVALUATION SUMMARY")
    print("="*60)
    
    for test_type, result in results.items():
        if test_type != "overall":
            status = "PASSED" if result else "FAILED" if result is False else "SKIPPED"
            print(f"{test_type.upper()}: {status}")
    
    overall_status = "PASSED" if results["overall"] else "FAILED"
    print(f"\nOVERALL: {overall_status}")
    print(f"\nDetailed summary saved to: {summary_path}")
    
    return results["overall"]


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AI Testing Study Evaluation Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s hallucination --dataset data/sample_questions.json
  %(prog)s agent --output-dir results/agent
  %(prog)s mcp --host localhost --port 8000
  %(prog)s comprehensive --dataset data/sample_questions.json --mcp-host localhost
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Evaluation type")
    
    # Hallucination evaluation parser
    hallucination_parser = subparsers.add_parser(
        "hallucination", help="Run hallucination rate evaluation"
    )
    hallucination_parser.add_argument(
        "--dataset", "-d",
        help="Path to test dataset (JSON)"
    )
    hallucination_parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.15,
        help="Hallucination threshold (default: 0.15)"
    )
    hallucination_parser.add_argument(
        "--accuracy-threshold",
        type=float,
        default=0.85,
        help="Accuracy threshold (default: 0.85)"
    )
    hallucination_parser.add_argument(
        "--category", "-c",
        help="Filter by question category"
    )
    hallucination_parser.add_argument(
        "--max-samples",
        type=int,
        help="Maximum number of samples to evaluate"
    )
    hallucination_parser.add_argument(
        "--output-dir", "-o",
        default="./results/hallucination",
        help="Output directory (default: ./results/hallucination)"
    )
    hallucination_parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=80.0,
        help="Minimum pass rate percentage (default: 80)"
    )
    
    # Agent evaluation parser
    agent_parser = subparsers.add_parser(
        "agent", help="Run agent behavior evaluation"
    )
    agent_parser.add_argument(
        "--max-turns",
        type=int,
        default=5,
        help="Maximum conversation turns (default: 5)"
    )
    agent_parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Timeout per turn in seconds (default: 30.0)"
    )
    agent_parser.add_argument(
        "--agent-type",
        default="normal",
        choices=["normal", "verbose", "concise", "erratic", "tool_user"],
        help="Agent behavior type (default: normal)"
    )
    agent_parser.add_argument(
        "--output-dir", "-o",
        default="./results/agent",
        help="Output directory (default: ./results/agent)"
    )
    agent_parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=80.0,
        help="Minimum pass rate percentage (default: 80)"
    )
    
    # MCP evaluation parser
    mcp_parser = subparsers.add_parser(
        "mcp", help="Run MCP protocol evaluation"
    )
    mcp_parser.add_argument(
        "--host",
        default="localhost",
        help="MCP server host (default: localhost)"
    )
    mcp_parser.add_argument(
        "--port", "-p",
        type=int,
        default=8000,
        help="MCP server port (default: 8000)"
    )
    mcp_parser.add_argument(
        "--protocol",
        default="http",
        choices=["http", "ws"],
        help="Protocol to use (default: http)"
    )
    mcp_parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Connection timeout in seconds (default: 30.0)"
    )
    mcp_parser.add_argument(
        "--output-dir", "-o",
        default="./results/mcp",
        help="Output directory (default: ./results/mcp)"
    )
    mcp_parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=80.0,
        help="Minimum pass rate percentage (default: 80)"
    )
    
    # Comprehensive evaluation parser
    comprehensive_parser = subparsers.add_parser(
        "comprehensive", help="Run comprehensive evaluation"
    )
    comprehensive_parser.add_argument(
        "--dataset", "-d",
        help="Path to test dataset for hallucination evaluation"
    )
    comprehensive_parser.add_argument(
        "--threshold",
        type=float,
        default=0.15,
        help="Hallucination threshold (default: 0.15)"
    )
    comprehensive_parser.add_argument(
        "--accuracy-threshold",
        type=float,
        default=0.85,
        help="Accuracy threshold (default: 0.85)"
    )
    comprehensive_parser.add_argument(
        "--max-samples",
        type=int,
        default=100,
        help="Maximum samples for hallucination evaluation (default: 100)"
    )
    comprehensive_parser.add_argument(
        "--mcp-host",
        help="MCP server host (optional)"
    )
    comprehensive_parser.add_argument(
        "--mcp-port",
        type=int,
        default=8000,
        help="MCP server port (default: 8000)"
    )
    comprehensive_parser.add_argument(
        "--mcp-protocol",
        default="http",
        choices=["http", "ws"],
        help="MCP protocol (default: http)"
    )
    comprehensive_parser.add_argument(
        "--output-dir", "-o",
        default="./results/comprehensive",
        help="Output directory (default: ./results/comprehensive)"
    )
    comprehensive_parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=70.0,
        help="Minimum overall pass rate percentage (default: 70)"
    )
    
    # Global arguments
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)"
    )
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Setup logging
    setup_logging(args.log_level)
    
    # Run selected command
    try:
        if args.command == "hallucination":
            success = asyncio.run(run_hallucination_evaluation(args))
        elif args.command == "agent":
            success = asyncio.run(run_agent_evaluation(args))
        elif args.command == "mcp":
            success = asyncio.run(run_mcp_evaluation(args))
        elif args.command == "comprehensive":
            success = asyncio.run(run_comprehensive_evaluation(args))
        else:
            logger.error(f"Unknown command: {args.command}")
            success = False
        
        sys.exit(0 if success else 1)
    
    except KeyboardInterrupt:
        logger.info("Evaluation interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()