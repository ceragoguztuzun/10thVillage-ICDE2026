"""
Multi-dimensional Preference Heterogeneity Analysis
Analyzes preferences across demographics, MBTI, Big Five, and other dimensions
"""

import json
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.stats import entropy
from scipy.spatial.distance import cosine


class MultiDimensionalAnalyzer:
    """Analyze preference heterogeneity across multiple demographic/psychological dimensions"""
    
    def __init__(self, dataset_path: str):
        """Load dataset with rich villager profiles"""
        self.data = self._load_data(dataset_path)
        self._extract_dimensions()
        
    def _load_data(self, path: str) -> pd.DataFrame:
        """Load JSONL dataset with villager attributes"""
        records = []
        with open(path, 'r') as f:
            for line in f:
                record = json.loads(line)
                
                # Keep flat structure - your data already has the right field names
                flat_record = {
                    'prompt': record['prompt'],
                    'chosen': record['chosen'],
                    'rejected': record['rejected'],
                    'villager_id': record.get('villager_id', 'unknown'),
                    'name': record.get('name', ''),
                    'job': record.get('job', ''),
                    'address': record.get('address', ''),
                    'ethnicity': record.get('ethnicity', ''),
                    'gender': record.get('gender', ''),
                    'age': record.get('age', ''),
                    'education': record.get('education', ''),
                    'income': record.get('income', ''),
                    'mbti': record.get('mbti', '')
                }
                
                # Handle Big Five - it's a dict in your data
                if 'big_five' in record:
                    flat_record['big_five'] = record['big_five']
                    # Also expand Big Five traits for easier analysis
                    for trait, score in record['big_five'].items():
                        flat_record[f'big5_{trait}'] = score
                
                # Extract MBTI dimensions if full type is present
                if 'mbti' in record and len(record['mbti']) == 4:
                    flat_record['mbti_EI'] = record['mbti'][0]  # E or I
                    flat_record['mbti_SN'] = record['mbti'][1]  # S or N
                    flat_record['mbti_TF'] = record['mbti'][2]  # T or F
                    flat_record['mbti_JP'] = record['mbti'][3]  # J or P
                
                records.append(flat_record)
        
        return pd.DataFrame(records)
    
    def _extract_dimensions(self):
        """Identify all available dimensions for analysis"""
        # Look for actual column names (not prefixed)
        demographic_cols = ['ethnicity', 'gender', 'age', 'education', 'income']
        mbti_cols = ['mbti', 'mbti_EI', 'mbti_SN', 'mbti_TF', 'mbti_JP']
        big_five_cols = ['big_five']  # It's a dict column
        
        self.dimensions = {
            'demographics': [col for col in demographic_cols if col in self.data.columns],
            'mbti': [col for col in mbti_cols if col in self.data.columns],
            'big_five': big_five_cols if 'big_five' in self.data.columns else [],
            'villager': ['villager_id'] if 'villager_id' in self.data.columns else []
        }
        
        print("Available dimensions for analysis:")
        for category, dims in self.dimensions.items():
            if dims:
                print(f"  {category}: {dims}")
    
    def analyze_by_dimension(self, dimension: str, bins: int = None) -> Dict:
        """
        Analyze preference divergence across a single dimension.
        
        Args:
            dimension: Column name (e.g., 'ethnicity', 'mbti', 'big5_openness')
            bins: For continuous variables, number of bins (e.g., salary ranges)
        """
        print("\n" + "="*80)
        print(f"PREFERENCE DIVERGENCE BY: {dimension}")
        print("="*80)
        
        # For continuous variables, bin them
        if self.data[dimension].dtype in ['float64', 'int64'] and bins:
            group_column = f"{dimension}_binned"
            self.data[group_column] = pd.cut(self.data[dimension], bins=bins)
        else:
            group_column = dimension
        
        # Calculate divergence
        results = self._calculate_divergence(group_column)
        
        return results
    
    def _calculate_divergence(self, group_column: str) -> Dict:
        """Calculate preference divergence for a specific grouping"""
        groups = self.data[group_column].dropna().unique()
        
        if len(groups) < 2:
            print(f"  ⚠️ Only {len(groups)} group(s) found. Need at least 2 for comparison.")
            return {}
        
        # Group by prompt
        prompts = self.data.groupby('prompt')
        
        results = {
            'dimension': group_column,
            'num_groups': len(groups),
            'groups': list(groups),
            'per_prompt_divergence': [],
            'group_agreement_matrix': defaultdict(lambda: defaultdict(list)),
            'overall_divergence': 0
        }
        
        for prompt, group_data in prompts:
            # Get preference for each group
            group_prefs = {}
            for group in groups:
                group_subset = group_data[group_data[group_column] == group]
                if len(group_subset) > 0:
                    # Use first entry (or could aggregate if multiple)
                    group_prefs[group] = group_subset.iloc[0]['chosen']
            
            # Calculate pairwise agreement
            agreements = []
            for g1 in group_prefs:
                for g2 in group_prefs:
                    if g1 != g2:
                        agree = 1 if group_prefs[g1] == group_prefs[g2] else 0
                        agreements.append(agree)
                        if str(g1) < str(g2):  # Avoid duplicate pairs
                            results['group_agreement_matrix'][str(g1)][str(g2)].append(agree)
            
            if agreements:
                agreement_rate = np.mean(agreements)
                divergence = 1 - agreement_rate
                results['per_prompt_divergence'].append({
                    'prompt': prompt[:50] + "...",
                    'divergence': divergence
                })
        
        # Overall statistics
        if results['per_prompt_divergence']:
            divergences = [p['divergence'] for p in results['per_prompt_divergence']]
            results['overall_divergence'] = np.mean(divergences)
            
            print(f"\n  Groups: {len(groups)}")
            print(f"  Mean divergence: {results['overall_divergence']:.3f}")
            print(f"  Std divergence:  {np.std(divergences):.3f}")
            
            # Show pairwise agreements
            print(f"\n  Pairwise Agreement Rates:")
            for g1 in sorted(results['group_agreement_matrix'].keys()):
                for g2 in sorted(results['group_agreement_matrix'][g1].keys()):
                    agreements = results['group_agreement_matrix'][g1][g2]
                    if agreements:
                        rate = np.mean(agreements)
                        print(f"    {g1} <-> {g2}: {rate:.2%}")
        
        return results
    
    def compare_dimensions(self, dimensions: List[str]) -> Dict:
        """
        Compare which dimension best explains preference diversity.
        
        Returns divergence scores for each dimension to identify which
        demographic/psychological factor matters most.
        """
        print("\n" + "="*80)
        print("COMPARING DIMENSIONS: Which factor explains preferences best?")
        print("="*80)
        
        comparison = {}
        
        for dim in dimensions:
            if dim not in self.data.columns:
                print(f"  ⚠️ Dimension '{dim}' not found in data")
                continue
            
            # Handle continuous variables
            bins = 3 if self.data[dim].dtype in ['float64', 'int64'] else None
            
            result = self.analyze_by_dimension(dim, bins=bins)
            
            if result and 'overall_divergence' in result:
                comparison[dim] = {
                    'divergence': result['overall_divergence'],
                    'num_groups': result['num_groups']
                }
        
        # Sort by divergence
        sorted_dims = sorted(comparison.items(), 
                           key=lambda x: x[1]['divergence'], 
                           reverse=True)
        
        print("\n" + "="*80)
        print("DIMENSION COMPARISON RESULTS")
        print("="*80)
        print(f"\n{'Dimension':<30} {'Divergence':<15} {'# Groups':<10}")
        print("-"*55)
        
        for dim, metrics in sorted_dims:
            print(f"{dim:<30} {metrics['divergence']:<15.3f} {metrics['num_groups']:<10}")
        
        print("\n  💡 Higher divergence = More preference heterogeneity")
        print("  💡 This dimension is MORE important for understanding preferences")
        
        return comparison
    
    def intersectional_analysis(self, 
                               dim1: str, 
                               dim2: str,
                               min_samples: int = 2) -> Dict:
        """
        Intersectional analysis: e.g., preferences by race AND gender together.
        
        Args:
            dim1: First dimension (e.g., 'ethnicity')
            dim2: Second dimension (e.g., 'gender')
            min_samples: Minimum samples needed for intersection
        """
        print("\n" + "="*80)
        print(f"INTERSECTIONAL ANALYSIS: {dim1} × {dim2}")
        print("="*80)
        
        # Create intersection groups
        self.data['intersection'] = (
            self.data[dim1].astype(str) + "_" + 
            self.data[dim2].astype(str)
        )
        
        # Filter out small groups
        group_counts = self.data['intersection'].value_counts()
        valid_groups = group_counts[group_counts >= min_samples].index
        filtered_data = self.data[self.data['intersection'].isin(valid_groups)]
        
        print(f"\n  Valid intersections (n≥{min_samples}): {len(valid_groups)}")
        for group in valid_groups:
            print(f"    {group}: {group_counts[group]} samples")
        
        # Analyze divergence
        temp_data = self.data
        self.data = filtered_data
        result = self._calculate_divergence('intersection')
        self.data = temp_data
        
        return result
    
    def mbti_dimension_analysis(self) -> Dict:
        """
        Specialized analysis for MBTI dimensions.
        Analyzes each dichotomy separately: E/I, S/N, T/F, J/P
        """
        print("\n" + "="*80)
        print("MBTI DIMENSIONAL ANALYSIS")
        print("="*80)
        
        mbti_dims = {
            'mbti_EI': 'Extraversion vs Introversion',
            'mbti_SN': 'Sensing vs Intuition',
            'mbti_TF': 'Thinking vs Feeling',
            'mbti_JP': 'Judging vs Perceiving'
        }
        
        results = {}
        
        for dim, description in mbti_dims.items():
            if dim in self.data.columns:
                print(f"\n  Analyzing: {description}")
                result = self._calculate_divergence(dim)
                results[description] = result['overall_divergence'] if result else 0
        
        # Find most predictive dimension
        if results:
            max_dim = max(results.items(), key=lambda x: x[1])
            print(f"\n  🎯 Most predictive MBTI dimension: {max_dim[0]}")
            print(f"     Divergence: {max_dim[1]:.3f}")
        
        return results
    
    def big_five_correlation_analysis(self) -> Dict:
        """
        Analyze which Big Five traits correlate with preference diversity.
        """
        print("\n" + "="*80)
        print("BIG FIVE CORRELATION ANALYSIS")
        print("="*80)
        
        big5_cols = [col for col in self.data.columns if col.startswith('big5_')]
        
        if not big5_cols:
            print("  ⚠️ No Big Five data found")
            return {}
        
        results = {}
        
        # For each trait, bin into high/medium/low
        # Your Big Five scores are 1-10, so use those ranges
        for trait_col in big5_cols:
            trait_name = trait_col.replace('big5_', '').title()
            
            # Create a temporary column name for terciles
            tercile_col = f'{trait_col}_tercile'
            
            # Skip if this column already exists and is not numeric
            if tercile_col in self.data.columns:
                # Drop the old tercile column if it exists
                self.data = self.data.drop(columns=[tercile_col])
            
            # Make sure we're working with numeric data
            trait_data = pd.to_numeric(self.data[trait_col], errors='coerce')
            
            # Check if we have valid data
            if trait_data.isna().all():
                print(f"\n  ⚠️ Skipping {trait_name}: no valid numeric data")
                continue
            
            try:
                # Create terciles (low: 1-3, medium: 4-7, high: 8-10)
                self.data[tercile_col] = pd.cut(
                    trait_data, 
                    bins=[0, 3, 7, 10],
                    labels=['Low', 'Medium', 'High'],
                    include_lowest=True,
                    duplicates='drop'  # Handle case where all values are the same
                )
                
                print(f"\n  Analyzing: {trait_name}")
                result = self._calculate_divergence(tercile_col)
                
                if result and 'overall_divergence' in result:
                    results[trait_name] = result['overall_divergence']
                    
            except Exception as e:
                print(f"\n  ⚠️ Error analyzing {trait_name}: {e}")
                continue
        
        # Rank traits by divergence
        if results:  # ← Change this from "elif results:" to "if results:"
            sorted_traits = sorted(results.items(), key=lambda x: x[1], reverse=True)
            
            print("\n  📊 Big Five Traits by Preference Impact:")
            for trait, divergence in sorted_traits:
                print(f"     {trait:<20} {divergence:.3f}")
        else:
            print("\n  ⚠️ No valid Big Five results to display")

        return results
    
    def visualize_dimension_comparison(self, 
                                      comparison_results: Dict,
                                      save_path: str = "outputs/dimension_comparison.png"):
        """Visualize which dimensions matter most"""
        
        if not comparison_results:
            print("No comparison results to visualize")
            return
        
        # Sort by divergence
        sorted_dims = sorted(comparison_results.items(), 
                           key=lambda x: x[1]['divergence'],
                           reverse=True)
        
        dims = [d[0] for d in sorted_dims]
        divergences = [d[1]['divergence'] for d in sorted_dims]
        
        # Check if all divergences are 0 or NaN
        valid_divergences = [d for d in divergences if not np.isnan(d) and d > 0]
        
        if len(valid_divergences) == 0:
            print("\n⚠️  Warning: All divergences are 0 or NaN!")
            print("   This means all villagers have identical preferences.")
            print("   This usually happens with dummy data where everyone gets the same responses.")
            print("   Skipping visualization - use real data with diverse preferences.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Clean dimension names for display
        clean_dims = []
        for d in dims:
            if d.startswith('big5_'):
                clean_dims.append('Big5: ' + d.replace('big5_', '').title())
            elif d.startswith('mbti_'):
                clean_dims.append('MBTI: ' + d.replace('mbti_', ''))
            else:
                # Replace underscores with spaces and title case
                clean_dims.append(d.replace('_', ' ').title())
        
        # Bar chart
        colors = plt.cm.viridis(np.linspace(0, 1, len(dims)))
        ax1.barh(range(len(clean_dims)), divergences, color=colors)
        ax1.set_yticks(range(len(clean_dims)))
        ax1.set_yticklabels(clean_dims)
        ax1.set_xlabel('Preference Divergence')
        ax1.set_title('Which Dimension Explains Preferences Best?')
        ax1.invert_yaxis()
        ax1.grid(axis='x', alpha=0.3)
        
        # Add values on bars
        for i, (dim, div) in enumerate(zip(clean_dims, divergences)):
            if not np.isnan(div):
                ax1.text(div + 0.01, i, f'{div:.3f}', va='center')
        
        # Pie chart of top factors (only if we have valid divergences)
        top_n = min(5, len(valid_divergences))
        if top_n > 0:
            # Filter to only valid divergences for pie chart
            valid_indices = [i for i, d in enumerate(divergences) if not np.isnan(d) and d > 0][:top_n]
            valid_divs = [divergences[i] for i in valid_indices]
            valid_labels = [clean_dims[i] for i in valid_indices]
            
            ax2.pie(valid_divs, 
                   labels=valid_labels,
                   autopct='%1.1f%%',
                   startangle=90)
            ax2.set_title(f'Top {len(valid_divs)} Factors (by divergence)')
        else:
            ax2.text(0.5, 0.5, 'No divergence detected\n(All villagers agree)', 
                    ha='center', va='center', transform=ax2.transAxes)
            ax2.axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Visualization saved: {save_path}")
        plt.close()
    
    def generate_summary_report(self, output_path: str = "outputs/analysis_summary.txt"):
        """Generate a comprehensive text summary of all analyses"""
        
        with open(output_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("MULTI-DIMENSIONAL PREFERENCE HETEROGENEITY ANALYSIS\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Dataset: {len(self.data)} preference pairs\n")
            f.write(f"Unique villagers: {self.data['villager_id'].nunique()}\n")
            f.write(f"Unique prompts: {self.data['prompt'].nunique()}\n\n")
            
            f.write("Available Dimensions:\n")
            for category, dims in self.dimensions.items():
                f.write(f"  {category}: {len(dims)} dimensions\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("ANALYSIS RECOMMENDATIONS\n")
            f.write("="*80 + "\n\n")
            
            f.write("1. Run dimension comparison to find most important factors\n")
            f.write("2. Analyze fairness across key demographic groups\n")
            f.write("3. Investigate MBTI/Big Five correlations\n")
            f.write("4. Perform intersectional analysis on critical combinations\n")
            f.write("5. Cluster villagers by preference patterns\n")
        
        print(f"\n✓ Summary report saved: {output_path}")


# ============================================================
# EXAMPLE USAGE & WORKFLOWS
# ============================================================

def workflow_demographic_fairness(analyzer: MultiDimensionalAnalyzer):
    """Workflow: Analyze fairness across demographic groups"""
    print("\n" + "🔍 WORKFLOW: Demographic Fairness Analysis")
    
    demographic_dims = [
        'ethnicity',
        'gender',
        'education',
        'income',
        'age'
    ]
    
    # Filter to only existing dimensions
    available_dims = [d for d in demographic_dims if d in analyzer.data.columns]
    
    if not available_dims:
        print("  ⚠️ No demographic dimensions found in data")
        return
    
    results = analyzer.compare_dimensions(available_dims)
    analyzer.visualize_dimension_comparison(results, 
                                           "outputs/demographic_fairness.png")
    
    # Intersectional analysis
    if 'ethnicity' in analyzer.data.columns and 'gender' in analyzer.data.columns:
        analyzer.intersectional_analysis('ethnicity', 'gender')


def workflow_personality_analysis(analyzer: MultiDimensionalAnalyzer):
    """Workflow: Analyze personality-based preferences"""
    print("\n" + "🧠 WORKFLOW: Personality Analysis")
    
    # MBTI analysis
    if 'mbti' in analyzer.data.columns:
        mbti_results = analyzer.mbti_dimension_analysis()
    
    # Big Five analysis
    big5_cols = [col for col in analyzer.data.columns if col.startswith('big5_')]
    if big5_cols:
        big5_results = analyzer.big_five_correlation_analysis()


def workflow_comprehensive_comparison(analyzer: MultiDimensionalAnalyzer):
    """Workflow: Compare ALL dimensions to find most important"""
    print("\n" + "📊 WORKFLOW: Comprehensive Dimension Comparison")
    
    all_dims = (
        ['ethnicity', 'gender', 'age', 'education', 'income'] +
        ['mbti'] +
        [col for col in analyzer.data.columns if col.startswith('big5_') and not col.endswith('_tercile')] 
    )
    
    # Remove any columns that don't exist
    all_dims = [d for d in all_dims if d in analyzer.data.columns]
    
    if not all_dims:
        print("  ⚠️ No dimensions found for analysis")
        return
    
    print(f"\n  Analyzing {len(all_dims)} dimensions...")
    results = analyzer.compare_dimensions(all_dims)

    # Clean up any binned columns created during analysis
    binned_cols = [col for col in analyzer.data.columns if col.endswith('_binned')]
    analyzer.data = analyzer.data.drop(columns=binned_cols)
    
    analyzer.visualize_dimension_comparison(results,
                                           "outputs/comprehensive_comparison.png")
    
    return results


if __name__ == "__main__":
    # Initialize analyzer
    analyzer = MultiDimensionalAnalyzer("data/sample_with_villagers.jsonl")
   
    # Run workflows
    workflow_comprehensive_comparison(analyzer)
    workflow_demographic_fairness(analyzer)
    workflow_personality_analysis(analyzer)
    
    # Generate summary
    analyzer.generate_summary_report()
    
    print("\n" + "="*80)
    print("✓ Multi-dimensional analysis complete!")
    print("="*80)