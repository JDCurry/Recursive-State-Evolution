"""
Integrated Testing Framework for Consciousness PDE Extensions
==============================================================

Runs complete validation of:
1. KPZ universality (scaling exponents)
2. CGLE binding (phase synchronization)
3. Metabolic gating (limit cycles, bifurcations)

Against the stateful transformer architecture from the computational validation.
"""

import numpy as np
import torch
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional
from dataclasses import dataclass, asdict

import sys
sys.path.insert(0, '/home/claude/consciousness_pde_tests')

from core.stateful_transformer import (
    ConsciousnessConfig, StatefulTransformer, run_training, create_training_data
)
from kpz.kpz_analysis import (
    analyze_kpz_scaling, analyze_phase_specific_scaling, test_kpz_nonlinearity
)
from cgle.cgle_binding import (
    CGLEConfig, ComplexBindingField, run_cgle_experiment, test_phase_transition_prediction
)
from metabolic.metabolic_field import (
    MetabolicConfig, MetabolicField, analyze_metabolic_dynamics, run_bifurcation_diagram
)


@dataclass
class IntegratedTestResults:
    """Complete results from all extension tests."""
    # Metadata
    timestamp: str
    config: Dict
    training_time: float
    
    # Base model results
    final_psi: float
    final_phase: str
    psi_range: tuple
    two_stage_fit: bool
    
    # KPZ results
    kpz_alpha: float
    kpz_beta: float
    kpz_z: float
    kpz_class: str
    kpz_confidence: float
    kpz_nonlinearity_detected: bool
    
    # CGLE results
    cgle_coherence: float
    cgle_r_psi_correlation: float
    cgle_sync_gain: float
    cgle_binding_mode: str
    cgle_phase_prediction_confirmed: bool
    
    # Metabolic results
    metabolic_mode: str
    metabolic_has_cycle: bool
    metabolic_cycle_period: Optional[float]
    metabolic_hopf_delta: Optional[float]
    metabolic_fatigue_events: int
    
    # Overall assessment
    extensions_validated: Dict[str, bool]
    summary: str


def run_base_training(config: Optional[ConsciousnessConfig] = None,
                      verbose: bool = True) -> tuple:
    """Run base stateful transformer training."""
    if config is None:
        config = ConsciousnessConfig(n_epochs=500)
    
    if verbose:
        print("\n" + "="*70)
        print("PHASE 1: BASE MODEL TRAINING")
        print("="*70)
    
    start_time = time.time()
    model, epoch_metrics = run_training(config, verbose=verbose)
    training_time = time.time() - start_time
    
    trajectory = model.get_trajectory()
    
    if verbose:
        print(f"\nTraining completed in {training_time:.2f}s")
        print(f"Final Ψ: {trajectory['psi'][-1]:.4f}")
        print(f"Ψ range: [{trajectory['psi'].min():.4f}, {trajectory['psi'].max():.4f}]")
    
    return model, trajectory, training_time


def run_kpz_analysis(trajectory: Dict, config: ConsciousnessConfig,
                     verbose: bool = True) -> Dict:
    """Run KPZ universality analysis on trajectory."""
    if verbose:
        print("\n" + "="*70)
        print("PHASE 2: KPZ UNIVERSALITY ANALYSIS")
        print("="*70)
    
    psi = trajectory['psi']
    states = trajectory['states']
    
    # Main KPZ analysis
    kpz_result = analyze_kpz_scaling(psi, states, verbose=verbose)
    
    # Phase-specific analysis
    if verbose:
        print("\n--- Phase-Specific Scaling ---")
    
    thresholds = {
        'unconscious': config.psi_unconscious,
        'marginal': config.psi_marginal,
        'conscious': config.psi_conscious
    }
    phase_results = analyze_phase_specific_scaling(psi, thresholds, verbose=verbose)
    
    # Nonlinearity test
    nonlin_results = test_kpz_nonlinearity(psi, verbose=verbose)
    
    return {
        'main': kpz_result,
        'phase_specific': phase_results,
        'nonlinearity': nonlin_results
    }


def run_cgle_analysis(trajectory: Dict, verbose: bool = True) -> Dict:
    """Run CGLE binding analysis."""
    if verbose:
        print("\n" + "="*70)
        print("PHASE 3: CGLE BINDING ANALYSIS")
        print("="*70)
    
    psi = trajectory['psi']
    
    # Configure CGLE
    cgle_config = CGLEConfig(
        dim=64,
        mu=1.0,  # Strong consciousness coupling
        c1=0.5,
        c2=-0.5
    )
    
    # Run CGLE experiment
    cgle_result = run_cgle_experiment(psi, cgle_config, verbose=verbose)
    
    # Phase transition test
    if verbose:
        print("\n--- Phase Transition Prediction Test ---")
    phase_test = test_phase_transition_prediction(n_trials=5, verbose=verbose)
    
    return {
        'main': cgle_result,
        'phase_test': phase_test
    }


def run_metabolic_analysis(trajectory: Dict, verbose: bool = True) -> Dict:
    """Run metabolic gating analysis."""
    if verbose:
        print("\n" + "="*70)
        print("PHASE 4: METABOLIC GATING ANALYSIS")
        print("="*70)
    
    psi = trajectory['psi']
    
    # Standard metabolic config
    met_config = MetabolicConfig(
        delta_spike=0.1,
        E_crit=0.3
    )
    
    # Main metabolic analysis
    met_result = analyze_metabolic_dynamics(psi, met_config, verbose=verbose)
    
    # Bifurcation analysis
    if verbose:
        print("\n--- Bifurcation Diagram ---")
    
    # Use mean Ψ from trajectory for bifurcation analysis
    mean_psi = np.mean(psi[len(psi)//2:])  # Second half mean
    bifurcation = run_bifurcation_diagram(
        psi_constant=mean_psi,
        delta_range=np.linspace(0.02, 0.25, 25),
        verbose=verbose
    )
    
    return {
        'main': met_result,
        'bifurcation': bifurcation
    }


def assess_two_stage_fit(psi: np.ndarray, verbose: bool = True) -> tuple:
    """
    Test two-stage attractor model vs single exponential.
    
    From paper: R² = 0.916 for two-stage vs 0.08 for single.
    """
    from scipy.optimize import curve_fit
    
    t = np.arange(len(psi))
    
    # Single exponential: Ψ(t) = Ψ∞(1 - e^(-t/τ))
    def single_exp(t, psi_inf, tau):
        return psi_inf * (1 - np.exp(-t / max(tau, 1)))
    
    # Two-stage model
    def two_stage(t, psi1, tau1, psi2, tau2, tc):
        tc = int(tc)
        result = np.zeros_like(t, dtype=float)
        mask1 = t < tc
        mask2 = t >= tc
        result[mask1] = psi1 * (1 - np.exp(-t[mask1] / max(tau1, 1)))
        psi_at_tc = psi1 * (1 - np.exp(-tc / max(tau1, 1)))
        result[mask2] = psi_at_tc + (psi2 - psi_at_tc) * (1 - np.exp(-(t[mask2] - tc) / max(tau2, 1)))
        return result
    
    try:
        # Fit single exponential
        popt_single, _ = curve_fit(single_exp, t, psi, 
                                    p0=[0.7, 100], 
                                    bounds=([0, 1], [1, 1000]),
                                    maxfev=5000)
        pred_single = single_exp(t, *popt_single)
        ss_res_single = np.sum((psi - pred_single) ** 2)
        ss_tot = np.sum((psi - np.mean(psi)) ** 2)
        r2_single = 1 - ss_res_single / ss_tot if ss_tot > 0 else 0
    except:
        r2_single = 0
    
    try:
        # Fit two-stage
        tc_init = len(psi) // 2
        popt_two, _ = curve_fit(two_stage, t, psi,
                                 p0=[0.5, 50, 0.75, 50, tc_init],
                                 bounds=([0, 1, 0, 1, 10], [1, 500, 1, 500, len(psi)-10]),
                                 maxfev=10000)
        pred_two = two_stage(t, *popt_two)
        ss_res_two = np.sum((psi - pred_two) ** 2)
        r2_two = 1 - ss_res_two / ss_tot if ss_tot > 0 else 0
    except:
        r2_two = 0
    
    two_stage_better = r2_two > r2_single + 0.1
    
    if verbose:
        print(f"\nTwo-Stage Fit Assessment:")
        print(f"  Single exponential R²: {r2_single:.4f}")
        print(f"  Two-stage model R²:    {r2_two:.4f}")
        print(f"  Two-stage superior:    {two_stage_better}")
    
    return two_stage_better, r2_single, r2_two


def run_integrated_tests(config: Optional[ConsciousnessConfig] = None,
                         verbose: bool = True,
                         save_results: bool = True) -> IntegratedTestResults:
    """
    Run complete integrated test suite.
    
    This is the main entry point for validating all three extensions.
    """
    if config is None:
        config = ConsciousnessConfig(n_epochs=500, state_dim=128)
    
    print("\n" + "="*70)
    print("CONSCIOUSNESS PDE EXTENSION VALIDATION")
    print("="*70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"State dimension: {config.state_dim}")
    print(f"Training epochs: {config.n_epochs}")
    
    # Phase 1: Base training
    model, trajectory, training_time = run_base_training(config, verbose)
    psi = trajectory['psi']
    
    # Assess two-stage fit
    two_stage_better, r2_single, r2_two = assess_two_stage_fit(psi, verbose)
    
    # Determine final phase
    final_psi = psi[-1]
    if final_psi < config.psi_unconscious:
        final_phase = 'unconscious'
    elif final_psi < config.psi_marginal:
        final_phase = 'marginal'
    elif final_psi < config.psi_conscious:
        final_phase = 'conscious'
    else:
        final_phase = 'enhanced'
    
    # Phase 2: KPZ analysis
    kpz_results = run_kpz_analysis(trajectory, config, verbose)
    kpz_main = kpz_results['main']
    
    # Phase 3: CGLE analysis
    cgle_results = run_cgle_analysis(trajectory, verbose)
    cgle_main = cgle_results['main']
    
    # Phase 4: Metabolic analysis
    met_results = run_metabolic_analysis(trajectory, verbose)
    met_main = met_results['main']
    
    # Compile validation assessment
    extensions_validated = {
        'kpz_scaling': (
            kpz_main.universality_class in ['KPZ', 'EW'] and 
            kpz_main.confidence > 0.5
        ),
        'kpz_nonlinearity': kpz_results['nonlinearity']['kpz_signature'],
        'cgle_synchronization': cgle_main.synchronization_gain > 1.2,
        'cgle_r_psi_coupling': (
            not np.isnan(cgle_main.r_psi_correlation) and 
            cgle_main.r_psi_correlation > 0.3
        ),
        'metabolic_gating': met_main.n_fatigue_events > 0 or met_main.has_limit_cycle,
        'two_stage_dynamics': two_stage_better
    }
    
    # Generate summary
    n_validated = sum(extensions_validated.values())
    total_tests = len(extensions_validated)
    
    summary_lines = [
        f"\n{'='*70}",
        "VALIDATION SUMMARY",
        f"{'='*70}",
        f"\nTests passed: {n_validated}/{total_tests}",
        ""
    ]
    
    for test_name, passed in extensions_validated.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        summary_lines.append(f"  {test_name}: {status}")
    
    # Overall interpretation
    summary_lines.append("\nInterpretation:")
    
    if extensions_validated['kpz_scaling']:
        summary_lines.append(f"  • KPZ: System shows {kpz_main.universality_class} scaling (α={kpz_main.alpha_exponent:.3f})")
    else:
        summary_lines.append("  • KPZ: Scaling exponents inconclusive")
    
    if extensions_validated['cgle_synchronization']:
        summary_lines.append(f"  • CGLE: Phase synchronization gain of {cgle_main.synchronization_gain:.2f}x at threshold")
    else:
        summary_lines.append("  • CGLE: Weak consciousness-binding coupling")
    
    if extensions_validated['metabolic_gating']:
        if met_main.has_limit_cycle:
            summary_lines.append(f"  • Metabolic: Limit cycles detected (period={met_main.cycle_period:.1f})")
        else:
            summary_lines.append(f"  • Metabolic: {met_main.n_fatigue_events} fatigue events observed")
    else:
        summary_lines.append("  • Metabolic: No fatigue/cycling detected (may need higher δ)")
    
    summary = "\n".join(summary_lines)
    
    if verbose:
        print(summary)
    
    # Compile results
    results = IntegratedTestResults(
        timestamp=datetime.now().isoformat(),
        config=asdict(config),
        training_time=training_time,
        final_psi=final_psi,
        final_phase=final_phase,
        psi_range=(float(psi.min()), float(psi.max())),
        two_stage_fit=two_stage_better,
        kpz_alpha=kpz_main.alpha_exponent,
        kpz_beta=kpz_main.beta_exponent,
        kpz_z=kpz_main.z_exponent,
        kpz_class=kpz_main.universality_class,
        kpz_confidence=kpz_main.confidence,
        kpz_nonlinearity_detected=kpz_results['nonlinearity']['kpz_signature'],
        cgle_coherence=cgle_main.phase_coherence,
        cgle_r_psi_correlation=cgle_main.r_psi_correlation,
        cgle_sync_gain=cgle_main.synchronization_gain,
        cgle_binding_mode=cgle_main.binding_mode,
        cgle_phase_prediction_confirmed=cgle_results['phase_test']['confirmation_rate'] > 0.8,
        metabolic_mode=met_main.dynamics_mode,
        metabolic_has_cycle=met_main.has_limit_cycle,
        metabolic_cycle_period=met_main.cycle_period,
        metabolic_hopf_delta=met_main.hopf_delta_critical,
        metabolic_fatigue_events=met_main.n_fatigue_events,
        extensions_validated=extensions_validated,
        summary=summary
    )
    
    # Save results
    if save_results:
        output_dir = Path('/home/claude/consciousness_pde_tests/results')
        output_dir.mkdir(exist_ok=True)
        
        timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_file = output_dir / f'test_results_{timestamp_str}.json'
        
        # Convert to serializable dict
        results_dict = asdict(results)
        results_dict['psi_range'] = list(results_dict['psi_range'])
        
        with open(results_file, 'w') as f:
            json.dump(results_dict, f, indent=2, default=str)
        
        if verbose:
            print(f"\nResults saved to: {results_file}")
    
    return results


def quick_test(verbose: bool = True) -> IntegratedTestResults:
    """Run a quick test with reduced epochs."""
    config = ConsciousnessConfig(
        n_epochs=100,
        state_dim=64,
    )
    return run_integrated_tests(config, verbose=verbose, save_results=False)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run consciousness PDE extension tests')
    parser.add_argument('--quick', action='store_true', help='Run quick test (100 epochs)')
    parser.add_argument('--epochs', type=int, default=500, help='Number of training epochs')
    parser.add_argument('--dim', type=int, default=128, help='State dimension')
    parser.add_argument('--quiet', action='store_true', help='Reduce output verbosity')
    
    args = parser.parse_args()
    
    if args.quick:
        results = quick_test(verbose=not args.quiet)
    else:
        config = ConsciousnessConfig(
            n_epochs=args.epochs,
            state_dim=args.dim
        )
        results = run_integrated_tests(config, verbose=not args.quiet)
    
    # Print final summary
    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    n_passed = sum(results.extensions_validated.values())
    n_total = len(results.extensions_validated)
    print(f"\nValidation Score: {n_passed}/{n_total} tests passed")
    print(f"Final Ψ: {results.final_psi:.4f} ({results.final_phase})")
    print(f"KPZ Class: {results.kpz_class} (confidence: {results.kpz_confidence:.2f})")
    print(f"CGLE Binding: {results.cgle_binding_mode}")
    print(f"Metabolic: {results.metabolic_mode}")
