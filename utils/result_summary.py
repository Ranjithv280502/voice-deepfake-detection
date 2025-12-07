"""
Results Summary Utility

Reads and visualizes results from model comparison and privacy metrics.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_model_comparison(file_path='results/model_comparison.json'):
    """
    Load model comparison results.
    
    Args:
        file_path (str): Path to model comparison JSON file
    
    Returns:
        list: List of model metrics
    """
    if not os.path.exists(file_path):
        print(f"Warning: Model comparison file not found: {file_path}")
        return []
    
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            # Handle both formats: list of models or dict with 'models' key
            if isinstance(data, dict) and 'models' in data:
                return data['models']
            elif isinstance(data, list):
                return data
            else:
                return []
    except Exception as e:
        print(f"Error loading model comparison: {e}")
        return []


def load_privacy_metrics(file_path='results/privacy_metrics.json'):
    """
    Load privacy metrics.
    
    Args:
        file_path (str): Path to privacy metrics JSON file
    
    Returns:
        list: List of privacy metrics
    """
    if not os.path.exists(file_path):
        print(f"Warning: Privacy metrics file not found: {file_path}")
        return []
    
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            else:
                return [data]
    except Exception as e:
        print(f"Error loading privacy metrics: {e}")
        return []


def plot_accuracy_comparison(model_results, save_path='results/accuracy_comparison.png'):
    """
    Plot accuracy bar chart for CNN/LSTM/Transformer models.
    
    Args:
        model_results (list): List of model metrics dictionaries
        save_path (str): Path to save the plot
    """
    if not model_results:
        print("No model results to plot")
        return
    
    # Extract model names and accuracies
    model_names = []
    accuracies = []
    
    for result in model_results:
        model_type = result.get('model_type', 'Unknown').upper()
        accuracy = result.get('accuracy', 0.0)
        model_names.append(model_type)
        accuracies.append(accuracy)
    
    # Find best model
    best_idx = np.argmax(accuracies)
    best_model = model_names[best_idx]
    best_accuracy = accuracies[best_idx]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create bars
    bars = ax.bar(model_names, accuracies, color=['#3498db', '#2ecc71', '#e74c3c'], alpha=0.7)
    
    # Highlight best model
    bars[best_idx].set_color('#f39c12')
    bars[best_idx].set_edgecolor('black')
    bars[best_idx].set_linewidth(2)
    
    # Add value labels on bars
    for i, (name, acc) in enumerate(zip(model_names, accuracies)):
        ax.text(i, acc + 0.01, f'{acc:.2%}', ha='center', va='bottom', fontweight='bold')
    
    # Add annotation for best model
    ax.annotate(
        f'Best Model\n{best_model}\n{best_accuracy:.2%}',
        xy=(best_idx, best_accuracy),
        xytext=(best_idx, best_accuracy + 0.15),
        arrowprops=dict(arrowstyle='->', color='black', lw=2),
        fontsize=12,
        fontweight='bold',
        ha='center',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7)
    )
    
    # Customize plot
    ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax.set_xlabel('Model Type', fontsize=12, fontweight='bold')
    ax.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim([0, max(accuracies) * 1.3])
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(model_names)
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Accuracy comparison plot saved to {save_path}")
    plt.close()


def generate_summary(model_results, privacy_results, output_path='results/summary.txt'):
    """
    Generate text summary of results.
    
    Args:
        model_results (list): List of model metrics
        privacy_results (list): List of privacy metrics
        output_path (str): Path to save summary
    """
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("VOICE DEEPFAKE DETECTION - RESULTS SUMMARY\n")
        f.write("="*70 + "\n\n")
        
        # Model comparison section
        f.write("MODEL COMPARISON\n")
        f.write("-"*70 + "\n")
        
        if model_results:
            # Calculate average accuracy
            accuracies = [r.get('accuracy', 0.0) for r in model_results]
            avg_accuracy = np.mean(accuracies) if accuracies else 0.0
            
            f.write(f"Average Accuracy: {avg_accuracy:.2%}\n\n")
            
            # Find best model
            best_model = max(model_results, key=lambda x: x.get('accuracy', 0.0))
            
            f.write("Model Performance:\n")
            for result in model_results:
                model_type = result.get('model_type', 'Unknown').upper()
                accuracy = result.get('accuracy', 0.0)
                precision = result.get('precision', 0.0)
                recall = result.get('recall', 0.0)
                f1 = result.get('f1_score', 0.0)
                
                is_best = (result == best_model)
                marker = " ⭐ BEST" if is_best else ""
                
                f.write(f"  {model_type:12s}: Acc={accuracy:.2%}, Prec={precision:.2%}, "
                       f"Rec={recall:.2%}, F1={f1:.2%}{marker}\n")
            
            f.write(f"\nBest Model: {best_model.get('model_type', 'Unknown').upper()} "
                   f"(Accuracy: {best_model.get('accuracy', 0.0):.2%})\n")
        else:
            f.write("No model comparison results available.\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("PRIVACY METRICS\n")
        f.write("-"*70 + "\n")
        
        if privacy_results:
            # Calculate averages
            epsilons = [r.get('final_epsilon', 0.0) for r in privacy_results if r.get('final_epsilon') is not None]
            fhe_sims = [r.get('fhe_similarity', 0.0) for r in privacy_results if r.get('fhe_similarity') is not None]
            zkp_verified = [r.get('zkp_verified', False) for r in privacy_results if r.get('zkp_verified') is not None]
            
            if epsilons:
                avg_epsilon = np.mean(epsilons)
                f.write(f"Average Differential Privacy ε: {avg_epsilon:.4f}\n")
            
            if fhe_sims:
                avg_fhe = np.mean(fhe_sims)
                f.write(f"Average FHE Similarity: {avg_fhe:.2%}\n")
            
            if zkp_verified:
                verified_count = sum(zkp_verified)
                total_count = len(zkp_verified)
                f.write(f"ZKP Verification Success Rate: {verified_count}/{total_count} "
                       f"({verified_count/total_count:.2%})\n")
            
            f.write("\nPrivacy Metrics Details:\n")
            for i, result in enumerate(privacy_results, 1):
                f.write(f"  Run {i}:\n")
                if result.get('final_epsilon') is not None:
                    f.write(f"    DP ε: {result.get('final_epsilon', 0.0):.4f}\n")
                if result.get('fhe_similarity') is not None:
                    f.write(f"    FHE Similarity: {result.get('fhe_similarity', 0.0):.2%}\n")
                if result.get('zkp_verified') is not None:
                    status = "Verified" if result.get('zkp_verified') else "Failed"
                    f.write(f"    ZKP: {status}\n")
        else:
            f.write("No privacy metrics available.\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("END OF SUMMARY\n")
        f.write("="*70 + "\n")
    
    print(f"Summary saved to {output_path}")


def main():
    """Main function to generate summary."""
    print("="*70)
    print("Generating Results Summary")
    print("="*70)
    print()
    
    # Load results
    print("Loading model comparison results...")
    model_results = load_model_comparison('results/model_comparison.json')
    print(f"  Found {len(model_results)} model results")
    
    print("\nLoading privacy metrics...")
    privacy_results = load_privacy_metrics('results/privacy_metrics.json')
    print(f"  Found {len(privacy_results)} privacy metric entries")
    
    # Generate plots
    if model_results:
        print("\nGenerating accuracy comparison plot...")
        plot_accuracy_comparison(model_results)
    
    # Generate summary
    print("\nGenerating text summary...")
    generate_summary(model_results, privacy_results)
    
    # Print summary to console
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    if model_results:
        accuracies = [r.get('accuracy', 0.0) for r in model_results]
        avg_accuracy = np.mean(accuracies) if accuracies else 0.0
        print(f"\nAverage Accuracy: {avg_accuracy:.2%}")
        
        best_model = max(model_results, key=lambda x: x.get('accuracy', 0.0))
        print(f"Best Model: {best_model.get('model_type', 'Unknown').upper()} "
              f"({best_model.get('accuracy', 0.0):.2%})")
    
    if privacy_results:
        epsilons = [r.get('final_epsilon', 0.0) for r in privacy_results if r.get('final_epsilon') is not None]
        if epsilons:
            avg_epsilon = np.mean(epsilons)
            print(f"\nAverage DP ε: {avg_epsilon:.4f}")
        
        fhe_sims = [r.get('fhe_similarity', 0.0) for r in privacy_results if r.get('fhe_similarity') is not None]
        if fhe_sims:
            avg_fhe = np.mean(fhe_sims)
            print(f"Average FHE Similarity: {avg_fhe:.2%}")
    
    print("\n" + "="*70)
    print("Summary generation complete!")
    print("="*70)


if __name__ == "__main__":
    main()

