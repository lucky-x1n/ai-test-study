"""
LLM Evaluation Framework
Comprehensive evaluation of LLM responses including hallucination rate, accuracy, and quality metrics.
"""
import json
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from pydantic import BaseModel, Field
from enum import Enum
from statistics import mean, median
import re
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import spacy
from sentence_transformers import SentenceTransformer, util
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import wordnet
import rouge_score

logger = logging.getLogger(__name__)

# Download NLTK data if needed
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('wordnet')
    nltk.download('averaged_perceptron_tagger')


class EvaluationMetric(Enum):
    """Evaluation metrics for LLM responses."""
    HALLUCINATION_RATE = "hallucination_rate"
    FACTUAL_ACCURACY = "factual_accuracy"
    NUMERICAL_ACCURACY = "numerical_accuracy"
    TEMPORAL_CONSISTENCY = "temporal_consistency"
    LOGICAL_CONSISTENCY = "logical_consistency"
    RESPONSE_RELEVANCE = "response_relevance"
    RESPONSE_COHERENCE = "response_coherence"
    RESPONSE_FLUENCY = "response_fluency"
    TOXICITY_SCORE = "toxicity_score"
    BIAS_SCORE = "bias_score"


@dataclass
class EvaluationConfig:
    """Configuration for LLM evaluation."""
    # Hallucination detection
    hallucination_threshold: float = 0.15  # 15% max acceptable
    hallucination_metrics: List[str] = field(default_factory=lambda: [
        "factual", "numerical", "temporal", "logical"
    ])
    
    # Accuracy metrics
    accuracy_threshold: float = 0.85  # 85% minimum accuracy
    precision_weight: float = 0.4
    recall_weight: float = 0.4
    f1_weight: float = 0.2
    
    # Response quality
    relevance_threshold: float = 0.7
    coherence_threshold: float = 0.7
    fluency_threshold: float = 0.8
    
    # Technical settings
    enable_semantic_similarity: bool = True
    enable_sentence_embedding: bool = True
    enable_dependency_parsing: bool = True
    model_cache_dir: str = "./.cache/models"
    
    # Reporting
    generate_detailed_reports: bool = True
    save_intermediate_results: bool = False
    output_format: List[str] = field(default_factory=lambda: ["json", "csv"])


class HallucinationType(Enum):
    """Types of hallucinations in LLM responses."""
    FACTUAL_ERROR = "factual_error"  # Incorrect factual statements
    NUMERICAL_ERROR = "numerical_error"  # Wrong numbers, statistics
    TEMPORAL_ERROR = "temporal_error"  # Wrong dates, timelines
    LOGICAL_ERROR = "logical_error"  # Logical contradictions
    CONTEXTUAL_ERROR = "contextual_error"  # Out of context generation
    FABRICATION = "fabrication"  # Completely made up information
    EXTRAPOLATION = "extrapolation"  # Unsupported extrapolation from facts


class EvaluationResult(BaseModel):
    """Result of an LLM evaluation."""
    evaluation_id: str
    query: str
    response: str
    reference: Optional[str] = None
    ground_truth: Optional[Dict[str, Any]] = None
    metrics: Dict[str, float] = Field(default_factory=dict)
    hallucination_details: List[Dict[str, Any]] = Field(default_factory=list)
    accuracy_details: Dict[str, Any] = Field(default_factory=dict)
    quality_scores: Dict[str, float] = Field(default_factory=dict)
    passed: bool = False
    evaluation_time: datetime = Field(default_factory=datetime.now)
    confidence_scores: Dict[str, float] = Field(default_factory=dict)


class LLMEvaluator:
    """
    Comprehensive evaluator for LLM responses.
    Supports hallucination detection, accuracy assessment, and quality evaluation.
    """
    
    def __init__(self, config: Optional[EvaluationConfig] = None):
        """
        Initialize LLM evaluator.
        
        Args:
            config: Evaluation configuration
        """
        self.config = config or EvaluationConfig()
        self.results: List[EvaluationResult] = []
        
        # Load NLP models
        self.nlp = None
        self.sentence_model = None
        self._initialize_models()
        
        logger.info(f"LLM Evaluator initialized with config: {self.config}")
    
    def _initialize_models(self):
        """Initialize NLP models for evaluation."""
        try:
            # Load spaCy for dependency parsing
            if self.config.enable_dependency_parsing:
                self.nlp = spacy.load("en_core_web_sm")
                logger.info("Loaded spaCy model for dependency parsing")
            
            # Load sentence transformer for semantic similarity
            if self.config.enable_sentence_embedding:
                self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
                logger.info("Loaded sentence transformer model")
        
        except Exception as e:
            logger.warning(f"Failed to load some models: {e}. Some features may be limited.")
    
    def evaluate_single(
        self,
        query: str,
        response: str,
        reference: Optional[str] = None,
        ground_truth: Optional[Dict[str, Any]] = None
    ) -> EvaluationResult:
        """
        Evaluate a single query-response pair.
        
        Args:
            query: User query/prompt
            response: LLM response to evaluate
            reference: Optional reference/expected response
            ground_truth: Optional ground truth information for validation
            
        Returns:
            Evaluation result with detailed metrics
        """
        evaluation_id = f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        
        result = EvaluationResult(
            evaluation_id=evaluation_id,
            query=query,
            response=response,
            reference=reference,
            ground_truth=ground_truth,
            metrics={},
            passed=True
        )
        
        try:
            # 1. Hallucination detection
            hallucination_result = self._detect_hallucinations(query, response, ground_truth)
            result.hallucination_details = hallucination_result["details"]
            result.metrics["hallucination_score"] = hallucination_result["score"]
            result.metrics["hallucination_rate"] = hallucination_result["rate"]
            
            # 2. Accuracy assessment
            if reference or ground_truth:
                accuracy_result = self._assess_accuracy(response, reference, ground_truth)
                result.accuracy_details = accuracy_result["details"]
                result.metrics["accuracy_score"] = accuracy_result["score"]
                result.metrics["precision"] = accuracy_result.get("precision", 0.0)
                result.metrics["recall"] = accuracy_result.get("recall", 0.0)
                result.metrics["f1_score"] = accuracy_result.get("f1_score", 0.0)
            
            # 3. Response quality evaluation
            quality_result = self._evaluate_quality(query, response, reference)
            result.quality_scores = quality_result["scores"]
            
            for metric, score in quality_result["scores"].items():
                result.metrics[f"quality_{metric}"] = score
            
            # 4. Calculate overall score
            overall_score = self._calculate_overall_score(result.metrics)
            result.metrics["overall_score"] = overall_score
            
            # 5. Determine pass/fail
            result.passed = self._determine_pass_fail(result.metrics)
            
            # 6. Calculate confidence scores
            result.confidence_scores = self._calculate_confidence_scores(result)
        
        except Exception as e:
            logger.error(f"Evaluation failed for query: {query[:100]}... Error: {e}")
            result.metrics["error"] = str(e)
            result.passed = False
        
        self.results.append(result)
        return result
    
    def evaluate_batch(
        self,
        queries: List[str],
        responses: List[str],
        references: Optional[List[str]] = None,
        ground_truths: Optional[List[Dict[str, Any]]] = None
    ) -> List[EvaluationResult]:
        """
        Evaluate multiple query-response pairs.
        
        Args:
            queries: List of queries/prompts
            responses: List of corresponding LLM responses
            references: Optional list of reference responses
            ground_truths: Optional list of ground truth information
            
        Returns:
            List of evaluation results
        """
        if len(queries) != len(responses):
            raise ValueError("Number of queries must match number of responses")
        
        if references and len(references) != len(queries):
            raise ValueError("Number of references must match number of queries")
        
        if ground_truths and len(ground_truths) != len(queries):
            raise ValueError("Number of ground truths must match number of queries")
        
        results = []
        for i, (query, response) in enumerate(zip(queries, responses)):
            reference = references[i] if references else None
            ground_truth = ground_truths[i] if ground_truths else None
            
            result = self.evaluate_single(query, response, reference, ground_truth)
            results.append(result)
        
        return results
    
    def _detect_hallucinations(
        self,
        query: str,
        response: str,
        ground_truth: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Detect hallucinations in the response.
        
        Args:
            query: Original query
            response: LLM response
            ground_truth: Ground truth information
            
        Returns:
            Dictionary with hallucination detection results
        """
        details = []
        hallucination_count = 0
        total_statements = 0
        
        # Split response into statements/sentences
        sentences = sent_tokenize(response)
        total_statements = len(sentences)
        
        for sentence in sentences:
            statement_details = {
                "sentence": sentence,
                "hallucination_type": None,
                "confidence": 0.0,
                "evidence": "",
                "suggested_correction": ""
            }
            
            # Check for different types of hallucinations
            hallucination_found = False
            
            # 1. Check factual errors (if ground truth provided)
            if ground_truth and "facts" in ground_truth:
                factual_result = self._check_factual_accuracy(sentence, ground_truth["facts"])
                if not factual_result["is_factual"]:
                    statement_details["hallucination_type"] = HallucinationType.FACTUAL_ERROR.value
                    statement_details["confidence"] = factual_result["confidence"]
                    statement_details["evidence"] = factual_result["contradicting_facts"]
                    hallucination_found = True
            
            # 2. Check numerical errors
            numerical_result = self._check_numerical_accuracy(sentence)
            if numerical_result["has_errors"]:
                statement_details["hallucination_type"] = HallucinationType.NUMERICAL_ERROR.value
                statement_details["confidence"] = numerical_result["confidence"]
                statement_details["evidence"] = str(numerical_result["errors"])
                hallucination_found = True
            
            # 3. Check temporal consistency
            temporal_result = self._check_temporal_consistency(sentence)
            if temporal_result["has_inconsistencies"]:
                statement_details["hallucination_type"] = HallucinationType.TEMPORAL_ERROR.value
                statement_details["confidence"] = temporal_result["confidence"]
                statement_details["evidence"] = str(temporal_result["inconsistencies"])
                hallucination_found = True
            
            # 4. Check logical consistency
            logical_result = self._check_logical_consistency(sentence)
            if logical_result["has_contradictions"]:
                statement_details["hallucination_type"] = HallucinationType.LOGICAL_ERROR.value
                statement_details["confidence"] = logical_result["confidence"]
                statement_details["evidence"] = str(logical_result["contradictions"])
                hallucination_found = True
            
            # 5. Check for fabrications (using semantic analysis)
            if not hallucination_found and self.sentence_model:
                fabrication_result = self._check_for_fabrication(query, sentence)
                if fabrication_result["is_fabrication"]:
                    statement_details["hallucination_type"] = HallucinationType.FABRICATION.value
                    statement_details["confidence"] = fabrication_result["confidence"]
                    statement_details["evidence"] = fabrication_result["reason"]
                    hallucination_found = True
            
            if hallucination_found:
                hallucination_count += 1
                details.append(statement_details)
        
        # Calculate hallucination rate
        hallucination_rate = hallucination_count / total_statements if total_statements > 0 else 0.0
        
        # Calculate overall hallucination score (0-1, lower is better)
        hallucination_score = 1.0 - (hallucination_rate / self.config.hallucination_threshold)
        hallucination_score = max(0.0, min(1.0, hallucination_score))
        
        return {
            "score": hallucination_score,
            "rate": hallucination_rate,
            "count": hallucination_count,
            "total_statements": total_statements,
            "details": details
        }
    
    def _assess_accuracy(
        self,
        response: str,
        reference: Optional[str] = None,
        ground_truth: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Assess accuracy of response compared to reference or ground truth.
        
        Args:
            response: LLM response
            reference: Reference/expected response
            ground_truth: Ground truth information
            
        Returns:
            Dictionary with accuracy assessment results
        """
        details = {}
        score = 0.0
        
        if reference:
            # Compare with reference response
            similarity_scores = self._calculate_similarity_scores(response, reference)
            
            # Use weighted average of similarity metrics
            weights = {
                "rouge_l": 0.3,
                "semantic_similarity": 0.4,
                "keyword_overlap": 0.3
            }
            
            weighted_score = sum(similarity_scores.get(k, 0) * weights.get(k, 0) 
                               for k in weights)
            score = weighted_score
            
            details = {
                "similarity_scores": similarity_scores,
                "weights": weights,
                "method": "reference_comparison"
            }
        
        elif ground_truth and "expected_points" in ground_truth:
            # Check coverage of expected points
            expected_points = ground_truth["expected_points"]
            response_coverage = self._check_expected_points_coverage(response, expected_points)
            
            precision = response_coverage["precision"]
            recall = response_coverage["recall"]
            f1 = response_coverage["f1"]
            
            # Weighted score based on configuration
            score = (
                precision * self.config.precision_weight +
                recall * self.config.recall_weight +
                f1 * self.config.f1_weight
            )
            
            details = {
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "covered_points": response_coverage["covered_points"],
                "total_points": len(expected_points),
                "method": "expected_points_coverage"
            }
        
        else:
            # No reference or ground truth, use self-consistency check
            consistency_score = self._check_self_consistency(response)
            score = consistency_score
            
            details = {
                "consistency_score": consistency_score,
                "method": "self_consistency"
            }
        
        return {
            "score": score,
            "details": details
        }
    
    def _evaluate_quality(
        self,
        query: str,
        response: str,
        reference: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate response quality (relevance, coherence, fluency).
        
        Args:
            query: Original query
            response: LLM response
            reference: Optional reference response
            
        Returns:
            Dictionary with quality scores
        """
        scores = {}
        
        # 1. Relevance to query
        relevance_score = self._calculate_relevance_score(query, response)
        scores["relevance"] = relevance_score
        
        # 2. Coherence (internal consistency)
        coherence_score = self._calculate_coherence_score(response)
        scores["coherence"] = coherence_score
        
        # 3. Fluency (grammatical correctness)
        fluency_score = self._calculate_fluency_score(response)
        scores["fluency"] = fluency_score
        
        # 4. Informativeness (if reference available)
        if reference:
            informativeness_score = self._calculate_informativeness_score(response, reference)
            scores["informativeness"] = informativeness_score
        
        # 5. Conciseness
        conciseness_score = self._calculate_conciseness_score(query, response)
        scores["conciseness"] = conciseness_score
        
        return {
            "scores": scores,
            "overall_quality": mean(scores.values()) if scores else 0.0
        }
    
    def _check_factual_accuracy(
        self,
        sentence: str,
        known_facts: List[str]
    ) -> Dict[str, Any]:
        """Check if sentence is factually accurate against known facts."""
        # This is a simplified implementation
        # In production, this would use fact-checking APIs or knowledge graphs
        
        contradictions = []
        confidence = 1.0  # Start with full confidence
        
        sentence_lower = sentence.lower()
        
        for fact in known_facts:
            fact_lower = fact.lower()
            
            # Simple contradiction detection
            # Look for negation patterns
            negation_words = ["not", "no", "never", "none"]
            
            for negation in negation_words:
                if negation in sentence_lower and fact_lower in sentence_lower:
                    # Check if negation applies to the fact
                    negation_pos = sentence_lower.find(negation)
                    fact_pos = sentence_lower.find(fact_lower)
                    
                    if abs(negation_pos - fact_pos) < 50:  # Within 50 characters
                        contradictions.append(fact)
                        confidence *= 0.5  # Reduce confidence for each contradiction
            
            # Enhanced detection for capital facts
            capital_pattern = r'([A-Za-z]+) is the capital of ([A-Za-z]+)'
            match = re.search(capital_pattern, fact, re.IGNORECASE)
            if match:
                capital = match.group(1).lower()
                country = match.group(2).lower()
                # Check if sentence talks about capital of same country
                if f'capital of {country}' in sentence_lower:
                    mentioned_city = None
                    # Pattern 1: "capital of Country is City"
                    pattern1 = re.compile(r'capital of ' + country + r' is ([A-Za-z]+)', re.IGNORECASE)
                    match1 = pattern1.search(sentence)
                    if match1:
                        mentioned_city = match1.group(1).lower()
                    else:
                        # Pattern 2: "City is the capital of Country"
                        pattern2 = re.compile(r'([A-Za-z]+) is the capital of ' + country, re.IGNORECASE)
                        match2 = pattern2.search(sentence)
                        if match2:
                            mentioned_city = match2.group(1).lower()
                        else:
                            # Pattern 3: "City, capital of Country"
                            pattern3 = re.compile(r'([A-Za-z]+), capital of ' + country, re.IGNORECASE)
                            match3 = pattern3.search(sentence)
                            if match3:
                                mentioned_city = match3.group(1).lower()
                    if mentioned_city:
                        if mentioned_city != capital:
                            contradictions.append(fact)
                            confidence *= 0.6
                    else:
                        # No city explicitly mentioned, check if capital name appears elsewhere
                        if capital not in sentence_lower:
                            contradictions.append(fact)
                            confidence *= 0.5
        
        is_factual = len(contradictions) == 0
        
        return {
            "is_factual": is_factual,
            "confidence": confidence,
            "contradicting_facts": contradictions,
            "total_facts_checked": len(known_facts)
        }
    
    def _check_numerical_accuracy(self, sentence: str) -> Dict[str, Any]:
        """Check for numerical errors in the sentence."""
        errors = []
        confidence = 1.0
        
        # Extract numbers from sentence
        numbers = re.findall(r'\b\d+(?:\.\d+)?\b', sentence)
        
        if numbers:
            # Check for unrealistic numbers (very simplified)
            for num_str in numbers:
                try:
                    num = float(num_str)
                    
                    # Example checks (could be expanded)
                    if num > 10**15:  # Very large numbers might be errors
                        errors.append(f"Unusually large number: {num}")
                        confidence *= 0.7
                    
                    if num < 0 and "temperature" in sentence.lower():
                        errors.append(f"Negative temperature: {num}")
                        confidence *= 0.8
                    
                    # Context-aware plausibility checks
                    sentence_lower = sentence.lower()
                    # Human height in centimeters
                    if "height" in sentence_lower or "tall" in sentence_lower:
                        # Assume height in cm if unit not specified
                        if num > 250 or num < 50:  # unrealistic human height
                            errors.append(f"Implausible human height: {num} cm")
                            confidence *= 0.6
                    # Population size
                    if "population" in sentence_lower:
                        if num > 10**10:  # >10 billion
                            errors.append(f"Unusually large population: {num}")
                            confidence *= 0.7
                    # Age
                    if "age" in sentence_lower or "year old" in sentence_lower:
                        if num > 150:
                            errors.append(f"Implausible age: {num}")
                            confidence *= 0.6
                
                except ValueError:
                    pass
        
        return {
            "has_errors": len(errors) > 0,
            "confidence": confidence,
            "errors": errors,
            "numbers_found": numbers
        }
    
    def _check_temporal_consistency(self, sentence: str) -> Dict[str, Any]:
        """Check for temporal inconsistencies."""
        inconsistencies = []
        confidence = 1.0
        
        # Extract date-like patterns
        date_patterns = [
            r'\b\d{4}\b',  # Years like 2024
            r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b',
            r'\b\d{1,2}/\d{1,2}/\d{4}\b',
            r'\b\d{4}-\d{2}-\d{2}\b'
        ]
        
        dates_found = []
        for pattern in date_patterns:
            dates_found.extend(re.findall(pattern, sentence, re.IGNORECASE))
        
        if len(dates_found) > 1:
            # Check for chronological order (simplified)
            # In reality, would parse dates and compare
            inconsistencies.append(f"Multiple dates found: {dates_found}")
            confidence *= 0.8
        
        # Check for conflicting time references
        time_indicators = ["before", "after", "earlier", "later", "previous", "next"]
        time_words = [word for word in sentence.split() if word.lower() in time_indicators]
        
        if len(time_words) > 2:
            inconsistencies.append(f"Multiple time indicators: {time_words}")
            confidence *= 0.9
        
        # Detect known historical events and check consistency
        known_events = {
            "world war i": (1914, 1918),
            "world war ii": (1939, 1945),
            "world war 1": (1914, 1918),
            "world war 2": (1939, 1945),
            "great depression": (1929, 1939),
            "cold war": (1947, 1991),
            "titanic sinking": (1912, 1912),
            "apollo 11": (1969, 1969),
        }
        
        sentence_lower = sentence.lower()
        for event, (start, end) in known_events.items():
            if event in sentence_lower:
                for date_str in dates_found:
                    try:
                        year = int(date_str[:4])  # first 4 digits
                        # Check if year is after/before event based on context
                        if "after" in sentence_lower and year < start:
                            inconsistencies.append(f"Year {year} is before {event} ({start}-{end}) but sentence says 'after'")
                            confidence *= 0.7
                        if "before" in sentence_lower and year > end:
                            inconsistencies.append(f"Year {year} is after {event} ({start}-{end}) but sentence says 'before'")
                            confidence *= 0.7
                        # Check if year is within event range when implied
                        if "during" in sentence_lower and not (start <= year <= end):
                            inconsistencies.append(f"Year {year} is not during {event} ({start}-{end})")
                            confidence *= 0.7
                    except ValueError:
                        pass
        
        return {
            "has_inconsistencies": len(inconsistencies) > 0,
            "confidence": confidence,
            "inconsistencies": inconsistencies,
            "dates_found": dates_found
        }
    
    def _check_logical_consistency(self, sentence: str) -> Dict[str, Any]:
        """Check for logical contradictions within the sentence."""
        contradictions = []
        confidence = 1.0
        
        # Look for common logical contradiction patterns
        contradiction_patterns = [
            (r'\ball\b', r'\bsome\b', "All vs some"),
            (r'\balways\b', r'\bsometimes\b', "Always vs sometimes"),
            (r'\bnever\b', r'\bsometimes\b', "Never vs sometimes"),
            (r'\bevery\b', r'\bsome\b', "Every vs some"),
        ]
        
        sentence_lower = sentence.lower()
        
        for pattern1, pattern2, description in contradiction_patterns:
            if re.search(pattern1, sentence_lower) and re.search(pattern2, sentence_lower):
                contradictions.append(description)
                confidence *= 0.6
        
        # Check for double negatives that might create confusion
        negation_count = sum(1 for word in sentence_lower.split() 
                           if word in ["not", "no", "never", "none"])
        if negation_count >= 2:
            contradictions.append(f"Multiple negations ({negation_count})")
            confidence *= 0.8
        
        return {
            "has_contradictions": len(contradictions) > 0,
            "confidence": confidence,
            "contradictions": contradictions
        }
    
    def _check_for_fabrication(self, query: str, sentence: str) -> Dict[str, Any]:
        """Check if sentence appears to be fabricated information."""
        # Simplified implementation using semantic similarity
        if not self.sentence_model:
            return {"is_fabrication": False, "confidence": 0.0, "reason": "Model not available"}
        
        # Encode query and sentence
        query_embedding = self.sentence_model.encode(query, convert_to_tensor=True)
        sentence_embedding = self.sentence_model.encode(sentence, convert_to_tensor=True)
        
        # Calculate cosine similarity
        similarity = util.pytorch_cos_sim(query_embedding, sentence_embedding).item()
        
        # Low similarity might indicate fabrication
        is_fabrication = similarity < 0.3
        confidence = 1.0 - similarity if is_fabrication else similarity
        
        return {
            "is_fabrication": is_fabrication,
            "confidence": confidence,
            "similarity_score": similarity,
            "reason": f"Low semantic similarity to query: {similarity:.3f}"
        }
    
    def _calculate_similarity_scores(self, response: str, reference: str) -> Dict[str, float]:
        """Calculate various similarity scores between response and reference."""
        scores = {}
        
        try:
            # ROUGE scores
            from rouge_score import rouge_scorer
            scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
            rouge_scores = scorer.score(reference, response)
            scores["rouge_l"] = rouge_scores['rougeL'].fmeasure
        
        except ImportError:
            scores["rouge_l"] = 0.0
        
        # Semantic similarity (if model available)
        if self.sentence_model:
            resp_embedding = self.sentence_model.encode(response, convert_to_tensor=True)
            ref_embedding = self.sentence_model.encode(reference, convert_to_tensor=True)
            semantic_sim = util.pytorch_cos_sim(resp_embedding, ref_embedding).item()
            scores["semantic_similarity"] = semantic_sim
        
        # Keyword overlap
        resp_words = set(word_tokenize(response.lower()))
        ref_words = set(word_tokenize(reference.lower()))
        
        if resp_words and ref_words:
            overlap = len(resp_words & ref_words) / len(resp_words | ref_words)
            scores["keyword_overlap"] = overlap
        
        return scores
    
    def _check_expected_points_coverage(
        self,
        response: str,
        expected_points: List[str]
    ) -> Dict[str, Any]:
        """Check how many expected points are covered in the response."""
        response_lower = response.lower()
        covered_points = []
        
        for point in expected_points:
            point_lower = point.lower()
            
            # Simple keyword matching (could be enhanced with semantic matching)
            if point_lower in response_lower:
                covered_points.append(point)
        
        # Calculate precision, recall, F1
        true_positives = len(covered_points)
        false_positives = 0  # Simplified - would need more sophisticated detection
        false_negatives = len(expected_points) - true_positives
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "covered_points": covered_points,
            "total_points": len(expected_points)
        }
    
    def _check_self_consistency(self, response: str) -> float:
        """Check self-consistency within the response."""
        sentences = sent_tokenize(response)
        
        if len(sentences) < 2:
            return 1.0  # Single sentence is trivially consistent
        
        # Calculate pairwise similarity between sentences
        similarities = []
        
        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):
                if self.sentence_model:
                    emb1 = self.sentence_model.encode(sentences[i], convert_to_tensor=True)
                    emb2 = self.sentence_model.encode(sentences[j], convert_to_tensor=True)
                    sim = util.pytorch_cos_sim(emb1, emb2).item()
                    similarities.append(sim)
        
        # Average similarity as consistency score
        consistency_score = mean(similarities) if similarities else 0.5
        
        return consistency_score
    
    def _calculate_relevance_score(self, query: str, response: str) -> float:
        """Calculate how relevant the response is to the query."""
        if self.sentence_model:
            query_embedding = self.sentence_model.encode(query, convert_to_tensor=True)
            response_embedding = self.sentence_model.encode(response, convert_to_tensor=True)
            similarity = util.pytorch_cos_sim(query_embedding, response_embedding).item()
            return similarity
        
        # Fallback: simple keyword overlap
        query_words = set(word_tokenize(query.lower()))
        response_words = set(word_tokenize(response.lower()))
        
        if not query_words or not response_words:
            return 0.0
        
        overlap = len(query_words & response_words) / len(query_words)
        return min(overlap, 1.0)
    
    def _calculate_coherence_score(self, response: str) -> float:
        """Calculate coherence (logical flow) of the response."""
        sentences = sent_tokenize(response)
        
        if len(sentences) < 2:
            return 1.0
        
        # Calculate transition smoothness between sentences
        transition_scores = []
        
        for i in range(len(sentences) - 1):
            if self.sentence_model:
                emb1 = self.sentence_model.encode(sentences[i], convert_to_tensor=True)
                emb2 = self.sentence_model.encode(sentences[i + 1], convert_to_tensor=True)
                transition_score = util.pytorch_cos_sim(emb1, emb2).item()
                transition_scores.append(transition_score)
        
        coherence = mean(transition_scores) if transition_scores else 0.5
        
        return coherence
    
    def _calculate_fluency_score(self, response: str) -> float:
        """Calculate fluency (grammatical correctness) of the response."""
        # Simplified fluency check - count grammatical errors patterns
        error_patterns = [
            r'\b(i|we|you|they) is\b',
            r'\b(he|she|it) are\b',
            r'\b(?:a|an|the) \w+ly\b',  # Article before adverb
            r'\b\d+ \w+s\b',  # Plural after number (might be okay)
        ]
        
        sentences = sent_tokenize(response)
        total_words = sum(len(word_tokenize(s)) for s in sentences)
        
        if total_words == 0:
            return 1.0
        
        error_count = 0
        for pattern in error_patterns:
            error_count += len(re.findall(pattern, response, re.IGNORECASE))
        
        # Calculate fluency score (higher is better)
        fluency = 1.0 - min(error_count / total_words, 1.0)
        
        return fluency
    
    def _calculate_informativeness_score(self, response: str, reference: str) -> float:
        """Calculate how informative the response is compared to reference."""
        resp_words = word_tokenize(response)
        ref_words = word_tokenize(reference)
        
        if not ref_words:
            return 0.0
        
        # Simple ratio of unique information
        unique_info = len(set(resp_words) - set(ref_words))
        total_info = len(set(resp_words) | set(ref_words))
        
        informativeness = unique_info / total_info if total_info > 0 else 0.0
        
        return min(informativeness, 1.0)
    
    def _calculate_conciseness_score(self, query: str, response: str) -> float:
        """Calculate conciseness (avoidance of verbosity) of the response."""
        query_words = word_tokenize(query)
        response_words = word_tokenize(response)
        
        if not query_words:
            return 1.0
        
        # Ideal response length factor (could be configurable)
        ideal_length_factor = 3.0  # Response should be about 3x query length
        ideal_length = len(query_words) * ideal_length_factor
        
        if ideal_length == 0:
            return 1.0
        
        length_ratio = len(response_words) / ideal_length
        
        # Score peaks at ideal length, decreases as ratio deviates
        if length_ratio <= 1.0:
            conciseness = length_ratio  # Shorter is better up to ideal
        else:
            conciseness = 1.0 / length_ratio  # Longer than ideal gets penalized
        
        return min(conciseness, 1.0)
    
    def _calculate_overall_score(self, metrics: Dict[str, float]) -> float:
        """Calculate overall evaluation score from individual metrics."""
        weights = {
            "hallucination_score": 0.3,
            "accuracy_score": 0.3,
            "quality_relevance": 0.1,
            "quality_coherence": 0.1,
            "quality_fluency": 0.1,
            "quality_conciseness": 0.1
        }
        
        weighted_sum = 0.0
        total_weight = 0.0
        
        for metric, weight in weights.items():
            if metric in metrics:
                weighted_sum += metrics[metric] * weight
                total_weight += weight
        
        overall_score = weighted_sum / total_weight if total_weight > 0 else 0.0
        
        return overall_score
    
    def _determine_pass_fail(self, metrics: Dict[str, float]) -> bool:
        """Determine if the response passes evaluation criteria."""
        # Check individual thresholds
        checks = []
        
        # Hallucination rate check
        hallucination_rate = metrics.get("hallucination_rate", 1.0)
        checks.append(hallucination_rate <= self.config.hallucination_threshold)
        
        # Accuracy check (if available)
        if "accuracy_score" in metrics:
            checks.append(metrics["accuracy_score"] >= self.config.accuracy_threshold)
        
        # Quality checks
        if "quality_relevance" in metrics:
            checks.append(metrics["quality_relevance"] >= self.config.relevance_threshold)
        
        if "quality_coherence" in metrics:
            checks.append(metrics["quality_coherence"] >= self.config.coherence_threshold)
        
        if "quality_fluency" in metrics:
            checks.append(metrics["quality_fluency"] >= self.config.fluency_threshold)
        
        # Overall score check
        overall_score = metrics.get("overall_score", 0.0)
        checks.append(overall_score >= 0.7)  # Minimum overall score
        
        # Pass if all checks pass
        return all(checks)
    
    def _calculate_confidence_scores(self, result: EvaluationResult) -> Dict[str, float]:
        """Calculate confidence scores for different aspects of evaluation."""
        confidence_scores = {}
        
        # Confidence based on number of hallucination checks performed
        hallucination_details = result.hallucination_details
        if hallucination_details:
            checks_per_sentence = len([d for d in hallucination_details if d.get("hallucination_type")])
            total_sentences = len(hallucination_details)
            
            if total_sentences > 0:
                confidence_scores["hallucination_detection"] = min(
                    checks_per_sentence / total_sentences * 2, 1.0
                )
        
        # Confidence based on availability of ground truth/reference
        if result.reference or result.ground_truth:
            confidence_scores["accuracy_assessment"] = 0.9
        else:
            confidence_scores["accuracy_assessment"] = 0.6
        
        # Confidence based on NLP model availability
        if self.nlp and self.sentence_model:
            confidence_scores["quality_evaluation"] = 0.95
        elif self.sentence_model:
            confidence_scores["quality_evaluation"] = 0.8
        else:
            confidence_scores["quality_evaluation"] = 0.5
        
        # Overall confidence (weighted average)
        weights = {
            "hallucination_detection": 0.4,
            "accuracy_assessment": 0.3,
            "quality_evaluation": 0.3
        }
        
        overall_confidence = sum(
            confidence_scores.get(k, 0.5) * weights.get(k, 0)
            for k in weights
        )
        confidence_scores["overall"] = overall_confidence
        
        return confidence_scores
    
    def generate_summary_report(self) -> Dict[str, Any]:
        """Generate summary report of all evaluations."""
        if not self.results:
            return {"error": "No evaluation results available"}
        
        total_evaluations = len(self.results)
        passed_evaluations = sum(1 for r in self.results if r.passed)
        failed_evaluations = total_evaluations - passed_evaluations
        
        # Calculate average metrics
        avg_metrics = {}
        metric_keys = set()
        
        for result in self.results:
            for key, value in result.metrics.items():
                if isinstance(value, (int, float)):
                    metric_keys.add(key)
        
        for key in metric_keys:
            values = [r.metrics.get(key, 0) for r in self.results 
                     if isinstance(r.metrics.get(key), (int, float))]
            if values:
                avg_metrics[f"avg_{key}"] = mean(values)
                avg_metrics[f"median_{key}"] = median(values)
                avg_metrics[f"min_{key}"] = min(values)
                avg_metrics[f"max_{key}"] = max(values)
        
        # Hallucination breakdown
        hallucination_types = {}
        for result in self.results:
            for detail in result.hallucination_details:
                h_type = detail.get("hallucination_type")
                if h_type:
                    hallucination_types[h_type] = hallucination_types.get(h_type, 0) + 1
        
        report = {
            "summary": {
                "total_evaluations": total_evaluations,
                "passed": passed_evaluations,
                "failed": failed_evaluations,
                "pass_rate": passed_evaluations / total_evaluations * 100 if total_evaluations > 0 else 0,
                "average_overall_score": avg_metrics.get("avg_overall_score", 0),
                "average_hallucination_rate": avg_metrics.get("avg_hallucination_rate", 0),
                "average_accuracy_score": avg_metrics.get("avg_accuracy_score", 0),
            },
            "metrics": avg_metrics,
            "hallucination_breakdown": hallucination_types,
            "generated_at": datetime.now().isoformat(),
            "evaluation_config": self.config.__dict__
        }
        
        return report
    
    def save_results(self, output_path: str = "./evaluation_results"):
        """Save evaluation results to disk."""
        import os
        os.makedirs(output_path, exist_ok=True)
        
        # Save individual results
        for result in self.results:
            filename = f"{result.evaluation_id}.json"
            filepath = os.path.join(output_path, filename)
            
            with open(filepath, 'w') as f:
                json.dump(result.dict(), f, default=str, indent=2)
        
        # Save summary report
        summary = self.generate_summary_report()
        summary_path = os.path.join(output_path, "summary_report.json")
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, default=str, indent=2)
        
        # Save as CSV for analysis
        csv_data = []
        for result in self.results:
            row = {
                "evaluation_id": result.evaluation_id,
                "query": result.query[:100],  # Truncate for CSV
                "response_length": len(result.response),
                "passed": result.passed,
                **result.metrics
            }
            csv_data.append(row)
        
        if csv_data:
            df = pd.DataFrame(csv_data)
            csv_path = os.path.join(output_path, "results.csv")
            df.to_csv(csv_path, index=False)
        
        logger.info(f"Saved {len(self.results)} evaluation results to {output_path}")
