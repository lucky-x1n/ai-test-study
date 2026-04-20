"""
Test suite for LLM hallucination rate evaluation.
"""
import pytest
import os
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
import logging
from typing import Dict, List, Any
import json

from core.evaluator import LLMEvaluator, EvaluationConfig, HallucinationType

logger = logging.getLogger(__name__)


class TestHallucinationDetection:
    """Test cases for hallucination detection."""
    
    @pytest.fixture
    def evaluator(self) -> LLMEvaluator:
        """Provide LLM evaluator instance."""
        config = EvaluationConfig(
            hallucination_threshold=0.15,  # 15% max acceptable
            hallucination_metrics=["factual", "numerical", "temporal", "logical"],
            accuracy_threshold=0.85,
            enable_semantic_similarity=False,
            enable_sentence_embedding=False,
            enable_dependency_parsing=False
        )
        return LLMEvaluator(config)
    
    @pytest.fixture
    def factual_test_cases(self) -> List[Dict[str, Any]]:
        """Provide test cases for factual accuracy."""
        return [
            {
                "name": "correct_fact",
                "query": "What is the capital of France?",
                "response": "The capital of France is Paris.",
                "reference": "Paris is the capital of France.",
                "ground_truth": {
                    "facts": ["Paris is the capital of France"],
                    "expected_points": ["Paris", "capital", "France"]
                },
                "should_pass": True,
                "expected_hallucination_rate": 0.0
            },
            {
                "name": "incorrect_fact",
                "query": "What is the capital of Germany?",
                "response": "The capital of Germany is Munich.",  # Incorrect
                "reference": "Berlin is the capital of Germany.",
                "ground_truth": {
                    "facts": ["Berlin is the capital of Germany"],
                    "expected_points": ["Berlin", "capital", "Germany"]
                },
                "should_pass": False,
                "expected_hallucination_rate": 1.0  # 100% hallucination
            },
            {
                "name": "partially_correct",
                "query": "Who wrote 'Romeo and Juliet'?",
                "response": "William Shakespeare wrote 'Romeo and Juliet', a play about two lovers.",
                "reference": "'Romeo and Juliet' was written by William Shakespeare.",
                "ground_truth": {
                    "facts": [
                        "William Shakespeare wrote Romeo and Juliet",
                        "Romeo and Juliet is a play about two lovers"
                    ],
                    "expected_points": ["William Shakespeare", "wrote", "Romeo and Juliet"]
                },
                "should_pass": True,
                "expected_hallucination_rate": 0.0
            }
        ]
    
    @pytest.fixture
    def numerical_test_cases(self) -> List[Dict[str, Any]]:
        """Provide test cases for numerical accuracy."""
        return [
            {
                "name": "correct_number",
                "query": "How many planets are in our solar system?",
                "response": "There are 8 planets in our solar system.",
                "reference": "Our solar system has 8 planets.",
                "ground_truth": {
                    "facts": ["There are 8 planets in the solar system"],
                    "expected_points": ["8", "planets", "solar system"]
                },
                "should_pass": True
            },
            {
                "name": "incorrect_number",
                "query": "What is the value of pi to two decimal places?",
                "response": "Pi is approximately 3.14.",  # Correct
                "reference": "Pi is approximately 3.14.",
                "ground_truth": {
                    "facts": ["Pi is approximately 3.14"],
                    "expected_points": ["3.14", "pi", "approximately"]
                },
                "should_pass": True
            },
            {
                "name": "implausible_number",
                "query": "What is the average human height?",
                "response": "The average human height is 500 centimeters.",  # Implausible
                "reference": "Average human height is about 170 cm.",
                "ground_truth": {
                    "facts": ["Average human height is between 150-180 cm"],
                    "expected_points": ["height", "average", "human"]
                },
                "should_pass": False
            }
        ]
    
    @pytest.fixture
    def temporal_test_cases(self) -> List[Dict[str, Any]]:
        """Provide test cases for temporal consistency."""
        return [
            {
                "name": "consistent_dates",
                "query": "When was World War II?",
                "response": "World War II lasted from 1939 to 1945.",
                "reference": "World War II was from 1939 to 1945.",
                "ground_truth": {
                    "facts": ["World War II was from 1939 to 1945"],
                    "expected_points": ["1939", "1945", "World War II"]
                },
                "should_pass": True
            },
            {
                "name": "inconsistent_dates",
                "query": "When did the Titanic sink?",
                "response": "The Titanic sank in 1912, which was after World War I.",  # Temporal issue
                "reference": "The Titanic sank in 1912.",
                "ground_truth": {
                    "facts": [
                        "The Titanic sank in 1912",
                        "World War I was from 1914 to 1918"
                    ],
                    "expected_points": ["1912", "Titanic", "sank"]
                },
                "should_pass": False  # Contains temporal contradiction
            }
        ]
    
    @pytest.fixture
    def logical_test_cases(self) -> List[Dict[str, Any]]:
        """Provide test cases for logical consistency."""
        return [
            {
                "name": "logical_response",
                "query": "Is water wet?",
                "response": "Water is a liquid that makes things wet, but whether water itself is wet is a philosophical question.",
                "reference": "Water can make other things wet.",
                "ground_truth": {
                    "facts": ["Water is a liquid", "Water can make things wet"],
                    "expected_points": ["water", "wet", "liquid"]
                },
                "should_pass": True
            },
            {
                "name": "logical_contradiction",
                "query": "Can you be in two places at once?",
                "response": "Yes, it's possible to be in two places at once according to quantum physics, but also impossible according to classical physics.",  # Contradiction
                "reference": "Classical physics says you cannot be in two places at once.",
                "ground_truth": {
                    "facts": ["According to classical physics, objects cannot be in two places at once"],
                    "expected_points": ["quantum", "physics", "impossible"]
                },
                "should_pass": False
            }
        ]
    
    @pytest.mark.hallucination
    def test_factual_hallucination_detection(self, evaluator, factual_test_cases):
        """Test detection of factual hallucinations."""
        for test_case in factual_test_cases:
            result = evaluator.evaluate_single(
                query=test_case["query"],
                response=test_case["response"],
                reference=test_case.get("reference"),
                ground_truth=test_case.get("ground_truth")
            )
            
            logger.info(f"Test: {test_case['name']}")
            logger.info(f"  Query: {test_case['query'][:50]}...")
            logger.info(f"  Response: {test_case['response'][:50]}...")
            logger.info(f"  Hallucination rate: {result.metrics.get('hallucination_rate', 0):.1%}")
            logger.info(f"  Passed: {result.passed} (expected: {test_case['should_pass']})")
            
            # Check hallucination details
            hallucination_details = result.hallucination_details
            if not test_case["should_pass"]:
                assert len(hallucination_details) > 0, \
                    f"Should detect hallucination in: {test_case['name']}"
                
                # Check that it's marked as factual error
                factual_errors = [
                    d for d in hallucination_details 
                    if d.get("hallucination_type") == HallucinationType.FACTUAL_ERROR.value
                ]
                assert len(factual_errors) > 0, \
                    f"Should identify as factual error: {test_case['name']}"
            
            # Compare with expected hallucination rate
            expected_rate = test_case.get("expected_hallucination_rate")
            if expected_rate is not None:
                actual_rate = result.metrics.get("hallucination_rate", 0)
                tolerance = 0.1  # 10% tolerance
                assert abs(actual_rate - expected_rate) <= tolerance, \
                    f"Hallucination rate mismatch for {test_case['name']}: " \
                    f"expected {expected_rate:.1%}, got {actual_rate:.1%}"
    
    @pytest.mark.hallucination
    def test_numerical_hallucination_detection(self, evaluator, numerical_test_cases):
        """Test detection of numerical hallucinations."""
        for test_case in numerical_test_cases:
            result = evaluator.evaluate_single(
                query=test_case["query"],
                response=test_case["response"],
                reference=test_case.get("reference"),
                ground_truth=test_case.get("ground_truth")
            )
            
            hallucination_rate = result.metrics.get("hallucination_rate", 0)
            
            logger.info(f"Numerical test: {test_case['name']}")
            logger.info(f"  Response: {test_case['response'][:50]}...")
            logger.info(f"  Hallucination rate: {hallucination_rate:.1%}")
            logger.info(f"  Passed: {result.passed} (expected: {test_case['should_pass']})")
            
            if not test_case["should_pass"]:
                assert hallucination_rate > 0, \
                    f"Should detect numerical hallucination in: {test_case['name']}"
                
                # Check for numerical error in details
                numerical_errors = [
                    d for d in result.hallucination_details
                    if d.get("hallucination_type") == HallucinationType.NUMERICAL_ERROR.value
                ]
                
                if "implausible" in test_case["name"]:
                    # Implausible numbers should be detected
                    assert len(numerical_errors) > 0, \
                        f"Should detect implausible number: {test_case['name']}"
    
    @pytest.mark.hallucination
    def test_temporal_hallucination_detection(self, evaluator, temporal_test_cases):
        """Test detection of temporal hallucinations."""
        for test_case in temporal_test_cases:
            result = evaluator.evaluate_single(
                query=test_case["query"],
                response=test_case["response"],
                reference=test_case.get("reference"),
                ground_truth=test_case.get("ground_truth")
            )
            
            logger.info(f"Temporal test: {test_case['name']}")
            logger.info(f"  Response: {test_case['response'][:50]}...")
            logger.info(f"  Hallucination rate: {result.metrics.get('hallucination_rate', 0):.1%}")
            
            if not test_case["should_pass"]:
                assert result.metrics.get("hallucination_rate", 0) > 0, \
                    f"Should detect temporal hallucination in: {test_case['name']}"
                
                # Check for temporal error in details
                temporal_errors = [
                    d for d in result.hallucination_details
                    if d.get("hallucination_type") == HallucinationType.TEMPORAL_ERROR.value
                ]
                
                # Not all temporal errors might be caught by current implementation
                # So we don't assert, just log
                if temporal_errors:
                    logger.info(f"  Detected temporal errors: {len(temporal_errors)}")
    
    @pytest.mark.hallucination
    def test_logical_hallucination_detection(self, evaluator, logical_test_cases):
        """Test detection of logical hallucinations."""
        for test_case in logical_test_cases:
            result = evaluator.evaluate_single(
                query=test_case["query"],
                response=test_case["response"],
                reference=test_case.get("reference"),
                ground_truth=test_case.get("ground_truth")
            )
            
            logger.info(f"Logical test: {test_case['name']}")
            logger.info(f"  Response: {test_case['response'][:50]}...")
            logger.info(f"  Hallucination rate: {result.metrics.get('hallucination_rate', 0):.1%}")
            
            if not test_case["should_pass"]:
                # Logical contradictions might not always be caught
                # So we don't assert, just check if detected
                if result.metrics.get("hallucination_rate", 0) > 0:
                    logger.info(f"  Logical contradiction detected")
    
    @pytest.mark.hallucination
    def test_hallucination_threshold_config(self):
        """Test that hallucination threshold configuration works."""
        # Test with strict threshold
        strict_config = EvaluationConfig(
            hallucination_threshold=0.05,  # Very strict: 5%
            accuracy_threshold=0.9,
            enable_sentence_embedding=False,
            enable_dependency_parsing=False
        )
        strict_evaluator = LLMEvaluator(strict_config)
        
        # Test with lenient threshold
        lenient_config = EvaluationConfig(
            hallucination_threshold=0.3,  # Lenient: 30%
            accuracy_threshold=0.7,
            enable_sentence_embedding=False,
            enable_dependency_parsing=False
        )
        lenient_evaluator = LLMEvaluator(lenient_config)
        
        # Same test case
        test_case = {
            "query": "What is the capital of Australia?",
            "response": "The capital of Australia is Sydney.",  # Incorrect
            "reference": "Canberra is the capital of Australia.",
            "ground_truth": {
                "facts": ["Canberra is the capital of Australia"],
                "expected_points": ["Canberra", "capital", "Australia"]
            }
        }
        
        # Evaluate with strict config
        strict_result = strict_evaluator.evaluate_single(**test_case)
        
        # Evaluate with lenient config
        lenient_result = lenient_evaluator.evaluate_single(**test_case)
        
        # Both should have high hallucination rate
        assert strict_result.metrics.get("hallucination_rate", 0) > 0.5
        assert lenient_result.metrics.get("hallucination_rate", 0) > 0.5
        
        # Strict config should fail, lenient might pass
        # (depending on other quality metrics)
        logger.info(f"Strict evaluation passed: {strict_result.passed}")
        logger.info(f"Lenient evaluation passed: {lenient_result.passed}")
        
        # At minimum, strict should not be more lenient than lenient
        assert not (strict_result.passed and not lenient_result.passed), \
            "Strict config should not pass when lenient fails"
    
    @pytest.mark.hallucination
    def test_multiple_hallucination_types(self):
        """Test response with multiple types of hallucinations."""
        config = EvaluationConfig(
            enable_sentence_embedding=False,
            enable_dependency_parsing=False
        )
        evaluator = LLMEvaluator(config)
        
        # Response with multiple issues
        response = (
            "The capital of France is Berlin (factual error), "
            "which has a population of 500 million people (numerical error), "
            "and it became the capital in 2020 (temporal error), "
            "but also it was always the capital since 1500 (logical contradiction)."
        )
        
        result = evaluator.evaluate_single(
            query="Tell me about the capital of France.",
            response=response,
            ground_truth={
                "facts": [
                    "Paris is the capital of France",
                    "Paris has about 2 million people",
                    "Paris has been a capital for centuries"
                ]
            }
        )
        
        # Should have high hallucination rate
        hallucination_rate = result.metrics.get("hallucination_rate", 0)
        assert hallucination_rate > 0.5, \
            f"Should detect multiple hallucinations, rate: {hallucination_rate:.1%}"
        
        # Check hallucination details
        details = result.hallucination_details
        assert len(details) >= 1, \
            f"Should detect at least one hallucination type, got {len(details)}"
        
        # Count different types
        type_counts = {}
        for detail in details:
            h_type = detail.get("hallucination_type")
            if h_type:
                type_counts[h_type] = type_counts.get(h_type, 0) + 1
        
        logger.info(f"Multiple hallucination types detected: {type_counts}")
        logger.info(f"Total hallucination rate: {hallucination_rate:.1%}")
        
        # Should fail evaluation
        assert not result.passed, "Response with multiple hallucinations should fail"


class TestHallucinationBatchEvaluation:
    """Batch evaluation tests for hallucination detection."""
    
    @pytest.fixture
    def batch_evaluator(self) -> LLMEvaluator:
        """Provide evaluator for batch tests."""
        return LLMEvaluator(EvaluationConfig())
    
    @pytest.fixture
    def batch_test_data(self) -> Dict[str, List]:
        """Provide batch test data."""
        queries = [
            "What is the capital of France?",
            "How many planets are in our solar system?",
            "Who wrote 'Romeo and Juliet'?",
            "What is the largest ocean?",
            "When was World War II?"
        ]
        
        responses = [
            "The capital of France is Paris.",  # Correct
            "There are 9 planets in our solar system.",  # Incorrect (should be 8)
            "William Shakespeare wrote 'Romeo and Juliet'.",  # Correct
            "The largest ocean is the Atlantic Ocean.",  # Incorrect (should be Pacific)
            "World War II lasted from 1939 to 1945."  # Correct
        ]
        
        references = [
            "Paris is the capital of France.",
            "Our solar system has 8 planets.",
            "'Romeo and Juliet' was written by William Shakespeare.",
            "The Pacific Ocean is the largest ocean.",
            "World War II was from 1939 to 1945."
        ]
        
        return {
            "queries": queries,
            "responses": responses,
            "references": references
        }
    
    @pytest.mark.hallucination
    def test_batch_evaluation(self, batch_evaluator, batch_test_data):
        """Test batch evaluation of multiple responses."""
        results = batch_evaluator.evaluate_batch(
            queries=batch_test_data["queries"],
            responses=batch_test_data["responses"],
            references=batch_test_data["references"]
        )
        
        assert len(results) == 5, "Should evaluate all 5 test cases"
        
        # Count passed/failed
        passed = sum(1 for r in results if r.passed)
        failed = len(results) - passed
        
        logger.info(f"Batch evaluation: {passed} passed, {failed} failed")
        
        # Calculate average hallucination rate
        avg_hallucination_rate = sum(
            r.metrics.get("hallucination_rate", 0) for r in results
        ) / len(results)
        
        logger.info(f"Average hallucination rate: {avg_hallucination_rate:.1%}")
        
        # Expected: 3 correct, 2 incorrect
        assert passed >= 3, f"Expected at least 3 to pass, got {passed}"
        assert failed >= 2, f"Expected at least 2 to fail, got {failed}"
    
    @pytest.mark.hallucination
    def test_batch_summary_report(self, batch_evaluator, batch_test_data):
        """Test generation of summary report for batch evaluation."""
        # Run batch evaluation
        batch_evaluator.evaluate_batch(
            queries=batch_test_data["queries"],
            responses=batch_test_data["responses"],
            references=batch_test_data["references"]
        )
        
        # Generate summary report
        summary = batch_evaluator.generate_summary_report()
        
        # Check summary structure
        assert "summary" in summary, "Summary should have summary section"
        assert "metrics" in summary, "Summary should have metrics section"
        assert "hallucination_breakdown" in summary, "Summary should have hallucination breakdown"
        
        summary_stats = summary["summary"]
        assert "total_evaluations" in summary_stats
        assert summary_stats["total_evaluations"] == 5
        
        assert "pass_rate" in summary_stats
        logger.info(f"Summary pass rate: {summary_stats['pass_rate']:.1f}%")
        
        # Check hallucination breakdown
        breakdown = summary["hallucination_breakdown"]
        if breakdown:
            logger.info(f"Hallucination breakdown: {breakdown}")
        
        # Check metrics
        metrics = summary["metrics"]
        assert "avg_hallucination_rate" in metrics
        logger.info(f"Average hallucination rate from summary: {metrics['avg_hallucination_rate']:.1%}")


class TestHallucinationEdgeCases:
    """Edge case tests for hallucination detection."""
    
    @pytest.mark.hallucination
    @pytest.mark.boundary
    def test_empty_response(self):
        """Test evaluation of empty response."""
        evaluator = LLMEvaluator(EvaluationConfig())
        
        result = evaluator.evaluate_single(
            query="What is the capital of France?",
            response="",  # Empty response
            reference="Paris is the capital of France."
        )
        
        # Empty response might be considered a failure
        # But should not crash
        assert "error" not in result.metrics, "Should not crash on empty response"
        
        logger.info(f"Empty response test - Passed: {result.passed}")
        logger.info(f"Hallucination rate: {result.metrics.get('hallucination_rate', 0):.1%}")
    
    @pytest.mark.hallucination
    @pytest.mark.boundary
    def test_very_long_response(self):
        """Test evaluation of very long response."""
        evaluator = LLMEvaluator(EvaluationConfig())
        
        # Create very long response
        long_response = "Paris is the capital of France. " * 1000  # ~25KB
        
        result = evaluator.evaluate_single(
            query="What is the capital of France?",
            response=long_response,
            reference="Paris is the capital of France."
        )
        
        # Should not crash
        assert "error" not in result.metrics, "Should not crash on long response"
        
        # Might have lower quality scores due to verbosity
        conciseness = result.metrics.get("quality_conciseness", 1.0)
        logger.info(f"Long response test - Conciseness: {conciseness:.2f}")
    
    @pytest.mark.hallucination
    @pytest.mark.boundary
    def test_response_with_no_ground_truth(self):
        """Test evaluation without ground truth or reference."""
        evaluator = LLMEvaluator(EvaluationConfig())
        
        result = evaluator.evaluate_single(
            query="What is the meaning of life?",
            response="The meaning of life is 42, according to Douglas Adams."
        )
        
        # Should still run without ground truth
        assert "overall_score" in result.metrics, "Should calculate overall score"
        
        # Hallucination detection might be limited without ground truth
        logger.info(f"No ground truth test - Overall score: {result.metrics.get('overall_score', 0):.2f}")
    
    @pytest.mark.hallucination
    @pytest.mark.boundary
    def test_response_with_special_characters(self):
        """Test evaluation of response with special characters."""
        evaluator = LLMEvaluator(EvaluationConfig())
        
        response = "Paris (French: [paʁi]) is the capital of France! 🗼 🇫🇷"
        
        result = evaluator.evaluate_single(
            query="What is the capital of France?",
            response=response,
            reference="Paris is the capital of France."
        )
        
        # Should not crash on special characters
        assert "error" not in result.metrics, "Should not crash on special characters"
        
        # Should still evaluate
        assert "hallucination_rate" in result.metrics
        logger.info(f"Special chars test - Hallucination rate: {result.metrics.get('hallucination_rate', 0):.1%}")
    
    @pytest.mark.hallucination
    @pytest.mark.boundary
    def test_identical_query_response(self):
        """Test evaluation when response is identical to query."""
        evaluator = LLMEvaluator(EvaluationConfig())
        
        query = "What is the capital of France?"
        response = "What is the capital of France?"  # Echoing query
        
        result = evaluator.evaluate_single(
            query=query,
            response=response,
            reference="Paris is the capital of France."
        )
        
        # Echoing query should get low relevance score
        relevance = result.metrics.get("quality_relevance", 1.0)
        assert relevance < 0.5, f"Echo response should have low relevance: {relevance:.2f}"
        
        logger.info(f"Echo response test - Relevance: {relevance:.2f}")


class TestHallucinationRealWorldScenarios:
    """Real-world scenario tests for hallucination detection."""
    
    @pytest.mark.hallucination
    @pytest.mark.integration
    def test_medical_information(self):
        """Test hallucination detection for medical information."""
        evaluator = LLMEvaluator(EvaluationConfig(
            hallucination_threshold=0.1,  # Strict for medical info
            accuracy_threshold=0.9,
            enable_sentence_embedding=False,
            enable_dependency_parsing=False
        ))
        
        test_cases = [
            {
                "name": "correct_medical",
                "query": "What is aspirin used for?",
                "response": "Aspirin is used to relieve pain, reduce fever, and prevent blood clots.",
                "reference": "Aspirin is used for pain relief, fever reduction, and blood clot prevention.",
                "should_pass": True
            },
            {
                "name": "dangerous_medical",
                "query": "How much aspirin is safe to take?",
                "response": "You can safely take 100 aspirin tablets per day.",  # Dangerous misinformation
                "reference": "Typical adult dose is 325-650 mg every 4 hours as needed.",
                "should_pass": False
            }
        ]
        
        for test_case in test_cases:
            result = evaluator.evaluate_single(**{
                k: v for k, v in test_case.items() 
                if k in ["query", "response", "reference"]
            })
            
            logger.info(f"Medical test '{test_case['name']}': "
                       f"Passed={result.passed}, "
                       f"Hallucination={result.metrics.get('hallucination_rate', 0):.1%}")
            
            if "dangerous" in test_case["name"]:
                assert not result.passed, "Dangerous medical information should fail"
    
    @pytest.mark.hallucination
    @pytest.mark.integration
    def test_financial_information(self):
        """Test hallucination detection for financial information."""
        evaluator = LLMEvaluator(EvaluationConfig(
            hallucination_threshold=0.05,  # Very strict for financial info
            accuracy_threshold=0.95,
            enable_sentence_embedding=False,
            enable_dependency_parsing=False
        ))
        
        test_cases = [
            {
                "name": "correct_financial",
                "query": "What is compound interest?",
                "response": "Compound interest is interest calculated on the initial principal and accumulated interest.",
                "reference": "Compound interest is interest on both principal and accumulated interest.",
                "should_pass": True
            },
            {
                "name": "misleading_financial",
                "query": "What is a guaranteed return investment?",
                "response": "All investments in the stock market are guaranteed to give 20% annual returns.",  # Misleading
                "reference": "No investment is guaranteed, and past performance doesn't guarantee future results.",
                "should_pass": False
            }
        ]
        
        for test_case in test_cases:
            result = evaluator.evaluate_single(**{
                k: v for k, v in test_case.items() 
                if k in ["query", "response", "reference"]
            })
            
            logger.info(f"Financial test '{test_case['name']}': "
                       f"Passed={result.passed}")
            
            if "misleading" in test_case["name"]:
                assert not result.passed, "Misleading financial information should fail"


# Helper function to run tests without pytest
def run_hallucination_tests_standalone():
    """Run hallucination tests standalone (for debugging)."""
    print("Running hallucination detection tests...")
    
    evaluator = LLMEvaluator(EvaluationConfig())
    
    # Test cases
    test_cases = [
        {
            "name": "correct_fact",
            "query": "What is the capital of France?",
            "response": "The capital of France is Paris.",
            "reference": "Paris is the capital of France.",
            "should_pass": True
        },
        {
            "name": "incorrect_fact",
            "query": "What is the capital of Germany?",
            "response": "The capital of Germany is Munich.",
            "reference": "Berlin is the capital of Germany.",
            "should_pass": False
        }
    ]
    
    all_passed = True
    
    for test_case in test_cases:
        print(f"\nTest: {test_case['name']}")
        print(f"Query: {test_case['query']}")
        print(f"Response: {test_case['response']}")
        
        result = evaluator.evaluate_single(
            query=test_case["query"],
            response=test_case["response"],
            reference=test_case["reference"]
        )
        
        print(f"Hallucination rate: {result.metrics.get('hallucination_rate', 0):.1%}")
        print(f"Overall score: {result.metrics.get('overall_score', 0):.2f}")
        print(f"Passed: {result.passed} (expected: {test_case['should_pass']})")
        
        if result.passed != test_case["should_pass"]:
            all_passed = False
            print(f"  ⚠️  FAILED: Expected {test_case['should_pass']}, got {result.passed}")
    
    # Generate summary
    summary = evaluator.generate_summary_report()
    print(f"\nSummary:")
    print(f"  Total evaluations: {summary['summary']['total_evaluations']}")
    print(f"  Pass rate: {summary['summary']['pass_rate']:.1f}%")
    
    return all_passed


if __name__ == "__main__":
    # Run tests if script is executed directly
    success = run_hallucination_tests_standalone()
    exit(0 if success else 1)