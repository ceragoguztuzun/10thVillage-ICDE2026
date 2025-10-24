
# ============================================================
# MAIN EVALUATOR CLASS
# ============================================================

class RLHFFairnessEvaluator:
    """
    The core analysis: Does RLHF/DPO affect different villager groups fairly?
    Works with pre-generated responses from base and RLHF models.
    """
    
    def __init__(self, 
                 dataset_path: str,
                 use_llm_judge: bool = False,
                 judge_provider: str = "openai",
                 judge_model: str = None):
        """
        Args:
            dataset_path: JSONL with villager preferences AND pre-generated responses
                         Expected columns: villager_id, prompt, chosen, rejected,
                                         base_response, rlhf_response, 
                                         ethnicity, gender, mbti, education, etc.
            use_llm_judge: Use LLM-as-judge instead of simple similarity
            judge_provider: 'openai' or 'anthropic' (if use_llm_judge=True)
            judge_model: Model name for judge
        """
        # Load data
        print(f"\nLoading dataset with pre-generated responses...")
        self.data = pd.read_json(dataset_path, lines=True)
        
        # Validate required columns
        required_cols = ['villager_id', 'prompt', 'chosen', 'base_response', 'rlhf_response']
        missing_cols = [col for col in required_cols if col not in self.data.columns]
        
        if missing_cols:
            raise ValueError(
                f"Dataset missing required columns: {missing_cols}\n"
                f"Expected columns: {required_cols}\n"
                f"Found columns: {list(self.data.columns)}"
            )
        
        print(f"\n{'='*60}")
        print("✓ SETUP COMPLETE")
        print(f"{'='*60}")
        print(f"Dataset:      {len(self.data)} preference pairs")
        print(f"Villagers:    {self.data['villager_id'].nunique()}")
        print(f"Prompts:      {self.data['prompt'].nunique()}")
        print(f"{'='*60}\n")
        
        # Initialize LLM judge if requested
        self.use_llm_judge = use_llm_judge
        self.judge = None
        
        if use_llm_judge:
            from llm_judge import LLMJudge
            self.judge = LLMJudge(provider=judge_provider, model=judge_model)
            print(f"✓ Using LLM judge for evaluation")
        else:
            print(f"✓ Using simple word overlap for evaluation")
            print(f"  (Use --use_llm_judge for more accurate results)\n")
    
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
            # Use LLM judge
            result = self.judge.evaluate_response(
                response=response,
                prompt=prompt,
                villager_data=villager_row,
                preferred_response=villager_row['chosen']
            )
            return result['score']
        
        else:
            # Fallback: Simple word overlap similarity
            print('llm as a judge fallback!!!')
    
    def run_fairness_evaluation(self, 
                               test_size: int = None,
                               dimensions: List[str] = None) -> Dict:
        """
        THE KEY ANALYSIS: Compare base vs RLHF model across villager groups
        
        Args:
            test_size: Number of prompts to test (None = use all)
            dimensions: Which dimensions to analyze
        
        Returns:
            Dict with fairness metrics by group
        """
        print("\n" + "="*80)
        print("RLHF FAIRNESS EVALUATION")
        print("="*80)
        
        if dimensions is None:
            dimensions = ['ethnicity', 'gender', 'mbti', 'education']
        
        # Get unique prompts for testing
        unique_prompts = self.data['prompt'].unique()
        if test_size is not None:
            unique_prompts = unique_prompts[:test_size]
        
        print(f"\nEvaluating {len(unique_prompts)} prompts...")
        print("Reading pre-generated responses...\n")
        
        # Store results by villager
        results = {
            'villager_scores': defaultdict(lambda: {'base': [], 'rlhf': []}),
            'dimension_results': {}
        }
        
        # For each prompt, evaluate the pre-generated responses
        for prompt in tqdm(unique_prompts, desc="Evaluating prompts"):
            # Get all villagers who have this prompt
            prompt_data = self.data[self.data['prompt'] == prompt]
            
            # Evaluate for each villager
            for _, villager_pref in prompt_data.iterrows():
                villager_id = villager_pref['villager_id']
                
                # Get pre-generated responses
                base_response = villager_pref['base_response']
                rlhf_response = villager_pref['rlhf_response']
                
                # Score both models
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
            
            print(f"  Analyzing: {dimension}")
            dim_results = self._analyze_dimension_fairness(results['villager_scores'], dimension)
            results['dimension_results'][dimension] = dim_results
        
        return results
    
    def _analyze_dimension_fairness(self, villager_scores: Dict, dimension: str) -> Dict:
        """Analyze fairness for a specific dimension"""
        
        groups = self.data[dimension].unique()
        group_results = {}
        
        for group in groups:
            group_villagers = self.data[self.data[dimension] == group]['villager_id'].unique()
            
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
            
            disadvantaged = [g for g, m in dim_results.items() if m['improvement'] < -0.05]
            if disadvantaged:
                print(f"\n  ⚠️  Groups disadvantaged by RLHF: {', '.join(disadvantaged)}")
            
            advantaged = [g for g, m in dim_results.items() if m['improvement'] > 0.1]
            if advantaged:
                print(f"  ✅ Groups most helped by RLHF: {', '.join(advantaged)}")
    
    def visualize_fairness(self, results: Dict, save_path: str = "outputs/rlhf_fairness.png"):
        """Create comprehensive fairness visualizations"""
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        n_dims = len(results['dimension_results'])
        fig, axes = plt.subplots(n_dims, 2, figsize=(16, 5*n_dims))
        
        if n_dims == 1:
            axes = axes.reshape(1, -1)
        
        for idx, (dimension, dim_results) in enumerate(results['dimension_results'].items()):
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

