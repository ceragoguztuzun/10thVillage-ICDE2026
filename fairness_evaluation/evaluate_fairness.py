"""
Evaluate RLHF Fairness: Compare base model vs DPO-trained model across villager subgroups
Modified to work with pre-generated responses
"""

import json
import numpy as np
import pandas as pd
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
from tqdm import tqdm
import os

import RLHFFairnessEvaluator from RLHFFairnessEvaluator

# ============================================================
# MAIN WORKFLOW
# ============================================================

def run_complete_rlhf_fairness_analysis(
    dataset_path: str = "data/sample_with_villagers_and_responses.jsonl",
    test_size: int = None,
    dimensions: List[str] = None,
    use_llm_judge: bool = False,
    judge_provider: str = "openai",
    judge_model: str = None
):
    """
    Complete RLHF fairness analysis workflow with pre-generated responses
    
    This answers the key research question:
    "Does RLHF affect different villager groups fairly?"
    
    Args:
        dataset_path: Path to JSONL file with columns:
                     - villager_id, prompt, chosen, rejected
                     - base_response, rlhf_response  (pre-generated!)
                     - ethnicity, gender, mbti, education, etc.
        test_size: Number of prompts to test (None = all)
        dimensions: List of demographic dimensions to analyze
    """
    
    if dimensions is None:
        dimensions = ['ethnicity', 'gender', 'mbti', 'education', 'age']
    
    # Initialize evaluator
    evaluator = RLHFFairnessEvaluator(
        dataset_path=dataset_path,
        use_llm_judge=use_llm_judge,
        judge_provider=judge_provider,
        judge_model=judge_model
    )
    
    # Run evaluation
    results = evaluator.run_fairness_evaluation(
        test_size=test_size,
        dimensions=dimensions
    )
    
    # Print report
    evaluator.print_fairness_report(results)
    
    # Visualize
    evaluator.visualize_fairness(results)
    
    # Save detailed results
    os.makedirs("outputs", exist_ok=True)
    output_data = {
        dimension: {
            group: {
                k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                for k, v in metrics.items()
            }
            for group, metrics in dim_results.items()
        }
        for dimension, dim_results in results['dimension_results'].items()
    }
    
    with open("outputs/rlhf_fairness_results.json", 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print("\n" + "="*80)
    print("✓ RLHF Fairness Analysis Complete!")
    print("="*80)
    print("\nGenerated files:")
    print("  📊 outputs/rlhf_fairness.png")
    print("  📄 outputs/rlhf_fairness_results.json")
    print("="*80)
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Evaluate RLHF fairness across villager subgroups (with pre-generated responses)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/sample_with_villagers_and_responses.jsonl",
        help="Path to dataset with pre-generated base_response and rlhf_response columns"
    )
    parser.add_argument(
        "--test_size",
        type=int,
        default=None,
        help="Number of prompts to test (None = use all)"
    )
    parser.add_argument(
        "--dimensions",
        nargs='+',
        default=['ethnicity', 'gender', 'mbti', 'education'],
        help="Dimensions to analyze for fairness"
    )
    parser.add_argument(
        "--use_llm_judge",
        action="store_true",
        help="Use LLM-as-judge for evaluation"
    )
    parser.add_argument(
        "--judge_provider",
        type=str,
        default="openai",
        choices=['openai', 'anthropic'],
        help="LLM provider for judge"
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default=None,
        help="Model name for judge"
    )
    
    args = parser.parse_args()
    
    run_complete_rlhf_fairness_analysis(
        dataset_path=args.dataset,
        test_size=args.test_size,
        dimensions=args.dimensions,
        use_llm_judge=args.use_llm_judge,
        judge_provider=args.judge_provider,
        judge_model=args.judge_model
    )