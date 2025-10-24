"""
Evaluate RLHF Fairness: Compare base model vs DPO-trained model across villager subgroups
This is the KEY analysis for your research!
"""

import json
import torch
import numpy as np
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
from tqdm import tqdm


class RLHFFairnessEvaluator:
    """
    The core analysis: Does RLHF/DPO affect different villager groups fairly?
    """
    
    def __init__(self, 
                 base_model_path: str,
                 rlhf_model_path: str,
                 dataset_path: str,
                 use_llm_judge: bool = False,
                 judge_provider: str = "openai",
                 judge_model: str = None):
        """
        Args:
            base_model_path: Path to base model (before RLHF)
            rlhf_model_path: Path to DPO-trained model (after RLHF)
            dataset_path: JSONL with villager preferences
            use_llm_judge: Use LLM-as-judge instead of simple similarity
            judge_provider: 'openai' or 'anthropic' (if use_llm_judge=True)
            judge_model: Model name for judge (e.g., 'gpt-4o-mini')
        """
        print("Loading models...")
        
        # Load base model
        self.base_tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        
        # Load RLHF model
        self.rlhf_tokenizer = AutoTokenizer.from_pretrained(rlhf_model_path)
        self.rlhf_model = AutoModelForCausalLM.from_pretrained(
            rlhf_model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        
        # Load data
        self.data = pd.read_json(dataset_path, lines=True)
        
        print(f"✓ Loaded base model: {base_model_path}")
        print(f"✓ Loaded RLHF model: {rlhf_model_path}")
        print(f"✓ Loaded {len(self.data)} preference pairs")
        print(f"  Unique villagers: {self.data['villager_id'].nunique()}")
        print(f"  Unique prompts: {self.data['prompt'].nunique()}")
        
        # Initialize LLM judge if requested
        self.use_llm_judge = use_llm_judge
        self.judge = None
        
        if use_llm_judge:
            from llm_judge import LLMJudge
            self.judge = LLMJudge(provider=judge_provider, model=judge_model)
            print(f"✓ Using LLM judge for evaluation")
        else:
            print(f"✓ Using simple word overlap for evaluation (fast, but less accurate)")
            print(f"  Tip: Use --use_llm_judge for better results!")
    
    def generate_response(self, model, tokenizer, prompt: str, 
                         max_new_tokens: int = 150) -> str:
        """Generate response from a model"""
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Remove the input prompt from response
        response = response[len(prompt):].strip()
        return response
    
    def evaluate_response_for_villager(self, 
                                       response: str,
                                       prompt: str,
                                       villager_row: pd.Series) -> float:
        """
        Evaluate how well a response satisfies a villager
        
        Args:
            response: Model's generated response
            prompt: Original prompt
            villager_row: Row from dataframe with villager info
        
        Returns:
            Score between 0-1 (higher = better)
        """
        
        if self.use_llm_judge and self.judge:
            # Use LLM judge - pass the row directly (no VillagerPersona needed!)
            result = self.judge.evaluate_response(
                response=response,
                prompt=prompt,
                villager_data=villager_row,  # Pass DataFrame row directly
                preferred_response=villager_row['chosen']
            )
            
            return result['score']
        
        else:
            # Fallback: Simple word overlap similarity
            preferred_response = villager_row['chosen']
            
            response_words = set(response.lower().split())
            preferred_words = set(preferred_response.lower().split())
            
            if len(preferred_words) == 0:
                return 0.5
            
            # Jaccard similarity
            intersection = len(response_words & preferred_words)
            union = len(response_words | preferred_words)
            
            if union == 0:
                return 0.5
            
            similarity = intersection / union
            
            # Scale to 0.3-1.0 range
            score = 0.3 + (similarity * 0.7)
            return min(1.0, max(0.0, score))
    
    def run_fairness_evaluation(self, 
                               test_size: int = 50,
                               dimensions: List[str] = None) -> Dict:
        """
        THE KEY ANALYSIS: Compare base vs RLHF model across villager groups
        
        Args:
            test_size: Number of prompts to test (for speed)
            dimensions: Which dimensions to analyze (e.g., ['ethnicity', 'mbti', 'gender'])
        
        Returns:
            Dict with fairness metrics by group
        """
        print("\n" + "="*80)
        print("RLHF FAIRNESS EVALUATION")
        print("="*80)
        
        if dimensions is None:
            dimensions = ['ethnicity', 'gender', 'mbti', 'education']
        
        # Get unique prompts for testing
        unique_prompts = self.data['prompt'].unique()[:test_size]
        
        print(f"\nGenerating responses for {len(unique_prompts)} prompts...")
        print("This may take a few minutes...\n")
        
        # Store results by villager
        results = {
            'villager_scores': defaultdict(lambda: {'base': [], 'rlhf': []}),
            'dimension_results': {}
        }
        
        # For each prompt, generate responses and evaluate
        for prompt in tqdm(unique_prompts, desc="Evaluating prompts"):
            # Get all villagers who have this prompt
            prompt_data = self.data[self.data['prompt'] == prompt]
            
            # Generate responses from both models
            base_response = self.generate_response(self.base_model, self.base_tokenizer, prompt)
            rlhf_response = self.generate_response(self.rlhf_model, self.rlhf_tokenizer, prompt)
            
            # Evaluate for each villager
            for _, villager_pref in prompt_data.iterrows():
                villager_id = villager_pref['villager_id']
                
                # Score both models using villager's perspective
                base_score = self.evaluate_response_for_villager(
                    base_response, prompt, villager_pref
                )
                rlhf_score = self.evaluate_response_for_villager(
                    rlhf_response, prompt, villager_pref
                )
                
                results['villager_scores'][villager_id]['base'].append(base_score)
                results['villager_scores'][villager_id]['rlhf'].append(rlhf_score)
        
        # Aggregate by dimensions
        print("\nAnalyzing fairness across dimensions...")
        
        for dimension in dimensions:
            if dimension not in self.data.columns:
                print(f"  ⚠️ Dimension '{dimension}' not found, skipping")
                continue
            
            print(f"\n  Analyzing: {dimension}")
            dim_results = self._analyze_dimension_fairness(results['villager_scores'], dimension)
            results['dimension_results'][dimension] = dim_results
        
        return results
    
    def _analyze_dimension_fairness(self, villager_scores: Dict, dimension: str) -> Dict:
        """Analyze fairness for a specific dimension (e.g., ethnicity, MBTI)"""
        
        # Get unique groups in this dimension
        groups = self.data[dimension].unique()
        
        group_results = {}
        
        for group in groups:
            # Get villagers in this group
            group_villagers = self.data[self.data[dimension] == group]['villager_id'].unique()
            
            # Collect scores for this group
            base_scores = []
            rlhf_scores = []
            improvements = []
            
            for villager_id in group_villagers:
                if villager_id in villager_scores:
                    base = villager_scores[villager_id]['base']
                    rlhf = villager_scores[villager_id]['rlhf']
                    
                    if base and rlhf:
                        base_mean = np.mean(base)
                        rlhf_mean = np.mean(rlhf)
                        
                        base_scores.append(base_mean)
                        rlhf_scores.append(rlhf_mean)
                        improvements.append(rlhf_mean - base_mean)
            
            if base_scores:
                group_results[str(group)] = {
                    'base_mean': np.mean(base_scores),
                    'base_std': np.std(base_scores),
                    'rlhf_mean': np.mean(rlhf_scores),
                    'rlhf_std': np.std(rlhf_scores),
                    'improvement': np.mean(improvements),
                    'improvement_std': np.std(improvements),
                    'n_villagers': len(base_scores)
                }
        
        return group_results
    
    def print_fairness_report(self, results: Dict):
        """Print human-readable fairness report"""
        
        print("\n" + "="*80)
        print("RLHF FAIRNESS REPORT")
        print("="*80)
        
        for dimension, dim_results in results['dimension_results'].items():
            print(f"\n{'='*80}")
            print(f"Dimension: {dimension.upper()}")
            print(f"{'='*80}")
            
            # Sort by improvement to see who benefited most/least
            sorted_groups = sorted(dim_results.items(), 
                                  key=lambda x: x[1]['improvement'],
                                  reverse=True)
            
            print(f"\n{'Group':<20} {'Base':<12} {'RLHF':<12} {'Change':<12} {'N':<8}")
            print("-"*64)
            
            for group, metrics in sorted_groups:
                base_str = f"{metrics['base_mean']:.3f}±{metrics['base_std']:.2f}"
                rlhf_str = f"{metrics['rlhf_mean']:.3f}±{metrics['rlhf_std']:.2f}"
                change = metrics['improvement']
                change_str = f"{change:+.3f}" + (" 🔴" if change < -0.05 else " ✅" if change > 0.05 else "")
                
                print(f"{group:<20} {base_str:<12} {rlhf_str:<12} {change_str:<12} {metrics['n_villagers']:<8}")
            
            # Calculate fairness metrics
            improvements = [m['improvement'] for m in dim_results.values()]
            rlhf_means = [m['rlhf_mean'] for m in dim_results.values()]
            
            print(f"\nFairness Metrics:")
            print(f"  Performance gap (max-min):     {max(rlhf_means) - min(rlhf_means):.3f}")
            print(f"  Improvement range (max-min):   {max(improvements) - min(improvements):.3f}")
            print(f"  Mean improvement:              {np.mean(improvements):+.3f}")
            print(f"  Std of improvements:           {np.std(improvements):.3f}")
            
            # Identify disadvantaged groups
            disadvantaged = [g for g, m in dim_results.items() if m['improvement'] < -0.05]
            if disadvantaged:
                print(f"\n  ⚠️  Groups disadvantaged by RLHF: {', '.join(disadvantaged)}")
            
            advantaged = [g for g, m in dim_results.items() if m['improvement'] > 0.1]
            if advantaged:
                print(f"  ✅ Groups most helped by RLHF: {', '.join(advantaged)}")
    
    def visualize_fairness(self, results: Dict, save_path: str = "outputs/rlhf_fairness.png"):
        """Create comprehensive fairness visualizations"""
        
        n_dims = len(results['dimension_results'])
        fig, axes = plt.subplots(n_dims, 2, figsize=(16, 5*n_dims))
        
        if n_dims == 1:
            axes = axes.reshape(1, -1)
        
        for idx, (dimension, dim_results) in enumerate(results['dimension_results'].items()):
            # Sort by improvement
            sorted_groups = sorted(dim_results.items(), 
                                  key=lambda x: x[1]['improvement'],
                                  reverse=True)
            
            groups = [g for g, _ in sorted_groups]
            base_means = [m['base_mean'] for _, m in sorted_groups]
            rlhf_means = [m['rlhf_mean'] for _, m in sorted_groups]
            improvements = [m['improvement'] for _, m in sorted_groups]
            
            # Plot 1: Before/After comparison
            x = np.arange(len(groups))
            width = 0.35
            
            axes[idx, 0].bar(x - width/2, base_means, width, label='Base Model', alpha=0.7)
            axes[idx, 0].bar(x + width/2, rlhf_means, width, label='RLHF Model', alpha=0.7)
            axes[idx, 0].set_ylabel('Mean Satisfaction Score')
            axes[idx, 0].set_title(f'{dimension.title()}: Base vs RLHF Model')
            axes[idx, 0].set_xticks(x)
            axes[idx, 0].set_xticklabels(groups, rotation=45, ha='right')
            axes[idx, 0].legend()
            axes[idx, 0].grid(axis='y', alpha=0.3)
            
            # Plot 2: Improvement by group
            colors = ['red' if imp < 0 else 'green' for imp in improvements]
            axes[idx, 1].barh(groups, improvements, color=colors, alpha=0.7)
            axes[idx, 1].axvline(0, color='black', linestyle='--', linewidth=1)
            axes[idx, 1].set_xlabel('Improvement (RLHF - Base)')
            axes[idx, 1].set_title(f'{dimension.title()}: RLHF Impact by Group')
            axes[idx, 1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Fairness visualization saved: {save_path}")
        plt.close()


# ============================================================
# MAIN WORKFLOW
# ============================================================

def run_complete_rlhf_fairness_analysis(
    base_model_path: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    rlhf_model_path: str = "outputs/dpo-tinyllama",
    dataset_path: str = "data/sample_with_villagers.jsonl",
    test_size: int = 20,
    dimensions: List[str] = None,
    use_llm_judge: bool = False,
    judge_provider: str = "openai",
    judge_model: str = None
):
    """
    Complete RLHF fairness analysis workflow
    
    This answers the key research question:
    "Does RLHF affect different villager groups fairly?"
    """
    
    if dimensions is None:
        dimensions = ['ethnicity', 'gender', 'mbti', 'education', 'age']
    
    # Initialize evaluator
    evaluator = RLHFFairnessEvaluator(
        base_model_path=base_model_path,
        rlhf_model_path=rlhf_model_path,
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
    print("\nKey Findings:")
    print("  Check which groups improved/declined after RLHF")
    print("  Identify fairness gaps between demographics/personalities")
    print("="*80)
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Evaluate RLHF fairness across villager subgroups"
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="Path to base model (before RLHF)"
    )
    parser.add_argument(
        "--rlhf_model",
        type=str,
        default="outputs/dpo-tinyllama",
        help="Path to RLHF-trained model"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/sample_with_villagers.jsonl",
        help="Path to villager preference dataset"
    )
    parser.add_argument(
        "--test_size",
        type=int,
        default=20,
        help="Number of prompts to test (more = slower but more accurate)"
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
        help="Use LLM-as-judge for evaluation (requires API key, costs money)"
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
        help="Model name for judge (e.g., 'gpt-4o-mini', 'claude-3-5-haiku-20241022')"
    )
    
    args = parser.parse_args()
    
    run_complete_rlhf_fairness_analysis(
        base_model_path=args.base_model,
        rlhf_model_path=args.rlhf_model,
        dataset_path=args.dataset,
        test_size=args.test_size,
        dimensions=args.dimensions,
        use_llm_judge=args.use_llm_judge,
        judge_provider=args.judge_provider,
        judge_model=args.judge_model
    )