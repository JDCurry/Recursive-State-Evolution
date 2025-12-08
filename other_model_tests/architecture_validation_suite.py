"""
Multi-Architecture PDE Validation Suite
========================================

Comprehensive validation of phase transition PDE predictions across
different computational substrates.

Tests:
1. Phase Transitions - Threshold crossing at Psi_c ≈ 0.5
2. Two-Stage Dynamics - Exponential + homeostatic attractor fit
3. KPZ Scaling - Roughness exponent α, growth exponent β
4. KPZ Nonlinearity - (grad Psi)² correlation with roughness change
5. CGLE Binding - Phase synchronization at threshold
6. Metabolic Phenotype - Variance-based classification

Author: Josh Curry
Date: December 2025
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from pathlib import Path
import json
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import pearsonr, linregress
from scipy.signal import find_peaks
import warnings

warnings.filterwarnings('ignore')

# Import architectures from the comparison module
from architecture_comparison import (
    StatefulLSTM, StatefulGRU, StatefulSSM, StatefulESN,
    compute_psi, compute_phase, train_architecture
)


# ============================================================
# TEST RESULT DATACLASSES
# ============================================================

@dataclass
class PhaseTransitionResult:
    """Results from phase transition test."""
    transition_detected: bool
    transition_epoch: Optional[int]
    psi_before: float
    psi_after: float
    stable_crossing: bool  # Maintained for >10 epochs
    oscillations_at_threshold: int


@dataclass
class StabilityResult:
    """Results from stability analysis."""
    # Variance-based
    psi_variance: float
    psi_std: float
    
    # Threshold crossing stability
    time_above_threshold: float  # Fraction of epochs above 0.5
    crossing_count: int  # Number of times crossed threshold
    longest_streak_above: int  # Longest continuous period above threshold
    
    # Attractor strength
    return_rate: float  # How quickly it returns after perturbation (epochs)
    perturbation_recovery: float  # Psi difference (post-catalyst stable vs pre-catalyst stable)
    
    # Drift
    drift_rate: float  # Linear trend in Psi over time (per 100 epochs)
    
    # Classification
    stability_score: float  # 0-1 composite score
    stability_class: str  # 'Locked', 'Stable', 'Oscillating', 'Unstable'


@dataclass
class TwoStageResult:
    """Results from two-stage dynamics fit."""
    # Single exponential fit
    single_r2: float
    single_tau: float
    single_psi_inf: float
    
    # Two-stage fit (exponential + homeostatic boost)
    two_stage_r2: float
    growth_tau: float
    boost_epoch: int
    boost_magnitude: float
    
    # Test result
    two_stage_better: bool
    r2_improvement: float


@dataclass 
class KPZResult:
    """Results from KPZ scaling analysis."""
    # Roughness scaling
    alpha_exponent: float
    alpha_r2: float
    
    # Growth scaling  
    beta_exponent: float
    beta_r2: float
    
    # Dynamic exponent
    z_exponent: float
    
    # Nonlinearity test
    grad_psi_sq_correlation: float
    grad_psi_sq_pvalue: float
    
    # Classification
    universality_class: str  # 'KPZ', 'EW', 'Saturated', 'Unknown'
    kpz_signature_detected: bool


@dataclass
class CGLEResult:
    """Results from CGLE binding analysis."""
    # Synchronization
    mean_coherence: float
    coherence_at_threshold: float
    coherence_after_threshold: float
    synchronization_gain: float
    
    # Correlation with Psi
    r_psi_correlation: float
    r_psi_pvalue: float
    
    # Classification
    binding_mode: str  # 'phase-locked', 'turbulent', 'mixed'
    cgle_signature_detected: bool


@dataclass
class MetabolicResult:
    """Results from metabolic phenotype analysis."""
    # Cost metrics
    total_basal_cost: float
    total_spike_cost: float
    total_cost: float
    
    # Stability metrics
    psi_variance: float
    mean_velocity: float
    
    # Fatigue
    fatigue_events: int
    min_energy: float
    
    # Classification
    phenotype: str  # 'Phase-Driven', 'Homeostatic', 'Intermediate'


@dataclass
class ArchitectureValidationResult:
    """Complete validation results for one architecture."""
    architecture_name: str
    state_dim: int
    
    # Training metrics
    final_psi: float
    final_phase: str
    psi_history: List[float]
    
    # Individual test results
    phase_transition: PhaseTransitionResult
    two_stage: TwoStageResult
    kpz: KPZResult
    cgle: CGLEResult
    metabolic: MetabolicResult
    stability: StabilityResult
    
    # Summary
    tests_passed: int
    total_tests: int
    pass_rate: float


# ============================================================
# TEST IMPLEMENTATIONS
# ============================================================

def test_phase_transition(psi_history: List[float], threshold: float = 0.5) -> PhaseTransitionResult:
    """
    Test for phase transition at observer threshold.
    
    Predictions:
    - Transition should occur at Psi_c ≈ 0.5
    - May show oscillations at threshold
    - Should stabilize above threshold
    """
    psi = np.array(psi_history)
    
    # Find all threshold crossings
    crossings = []
    for i in range(1, len(psi)):
        if psi[i-1] < threshold <= psi[i]:
            crossings.append(('up', i))
        elif psi[i-1] >= threshold > psi[i]:
            crossings.append(('down', i))
    
    if not crossings:
        return PhaseTransitionResult(
            transition_detected=False,
            transition_epoch=None,
            psi_before=psi[0],
            psi_after=psi[-1],
            stable_crossing=False,
            oscillations_at_threshold=0
        )
    
    # Find first upward crossing
    first_up = None
    for direction, epoch in crossings:
        if direction == 'up':
            first_up = epoch
            break
    
    if first_up is None:
        first_up = crossings[0][1]
    
    # Check if crossing is stable (stays above for 10+ epochs)
    stable = False
    if first_up is not None:
        subsequent = psi[first_up:first_up + 20] if first_up + 20 < len(psi) else psi[first_up:]
        stable = np.mean(subsequent >= threshold) > 0.7
    
    # Count oscillations around threshold
    oscillations = len([c for c in crossings if abs(c[1] - first_up) < 50]) // 2
    
    return PhaseTransitionResult(
        transition_detected=True,
        transition_epoch=first_up,
        psi_before=np.mean(psi[:max(1, first_up)]),
        psi_after=np.mean(psi[first_up:]) if first_up else psi[-1],
        stable_crossing=stable,
        oscillations_at_threshold=oscillations
    )


def test_two_stage_dynamics(psi_history: List[float], catalyst_epoch: int = 100) -> TwoStageResult:
    """
    Test for two-stage attractor dynamics.
    
    Predictions:
    - Single exponential should have lower R² than two-stage model
    - Two-stage: exponential growth + homeostatic boost after catalyst
    """
    psi = np.array(psi_history)
    t = np.arange(len(psi))
    
    # Single exponential fit: Psi(t) = Psi_inf * (1 - exp(-t/tau))
    def single_exp(t, psi_inf, tau):
        return psi_inf * (1 - np.exp(-t / max(tau, 1)))
    
    try:
        popt_single, _ = curve_fit(single_exp, t, psi, p0=[0.7, 50], maxfev=5000)
        psi_pred_single = single_exp(t, *popt_single)
        ss_res_single = np.sum((psi - psi_pred_single) ** 2)
        ss_tot = np.sum((psi - np.mean(psi)) ** 2)
        r2_single = 1 - ss_res_single / ss_tot if ss_tot > 0 else 0
    except:
        popt_single = [0.5, 50]
        r2_single = 0
    
    # Two-stage fit: exponential + boost term
    def two_stage(t, psi_inf, tau, boost_mag, boost_width):
        base = psi_inf * (1 - np.exp(-t / max(tau, 1)))
        boost = boost_mag * np.exp(-((t - catalyst_epoch) ** 2) / (2 * max(boost_width, 1) ** 2))
        boost = np.where(t >= catalyst_epoch, boost, 0)
        return base + boost
    
    try:
        popt_two, _ = curve_fit(
            two_stage, t, psi, 
            p0=[0.6, 30, 0.2, 20],
            bounds=([0, 1, 0, 1], [1, 200, 0.5, 100]),
            maxfev=5000
        )
        psi_pred_two = two_stage(t, *popt_two)
        ss_res_two = np.sum((psi - psi_pred_two) ** 2)
        r2_two = 1 - ss_res_two / ss_tot if ss_tot > 0 else 0
    except:
        popt_two = [0.6, 30, 0.1, 20]
        r2_two = r2_single
    
    return TwoStageResult(
        single_r2=r2_single,
        single_tau=popt_single[1],
        single_psi_inf=popt_single[0],
        two_stage_r2=r2_two,
        growth_tau=popt_two[1],
        boost_epoch=catalyst_epoch,
        boost_magnitude=popt_two[2],
        two_stage_better=r2_two > r2_single + 0.01,
        r2_improvement=r2_two - r2_single
    )


def test_kpz_scaling(state_history: List[torch.Tensor], psi_history: List[float]) -> KPZResult:
    """
    Test for KPZ universality class scaling.
    
    Predictions:
    - Roughness exponent α ≈ 0.4-0.5
    - Growth exponent β ≈ 0.24-0.33
    - Nonlinear term (grad Psi)² should correlate with roughness change
    """
    # Convert state history to numpy
    states = np.array([s.numpy() for s in state_history])
    psi = np.array(psi_history)
    
    # Compute roughness at each timestep
    def compute_roughness(state):
        return np.std(state)
    
    roughness = np.array([compute_roughness(s) for s in states])
    
    # Growth exponent β: w(t) ~ t^β in early regime
    # Focus on growth phase (before saturation)
    growth_end = min(100, len(roughness) // 2)
    t_growth = np.arange(1, growth_end + 1)
    w_growth = roughness[1:growth_end + 1]
    
    # Avoid log(0)
    valid_mask = (t_growth > 0) & (w_growth > 1e-10)
    if np.sum(valid_mask) > 5:
        log_t = np.log(t_growth[valid_mask])
        log_w = np.log(w_growth[valid_mask])
        slope, intercept, r_value, _, _ = linregress(log_t, log_w)
        beta = slope
        beta_r2 = r_value ** 2
    else:
        beta = 0
        beta_r2 = 0
    
    # Roughness exponent α: w(L) ~ L^α
    # Use state vector as 1D "field" and compute roughness over windows
    final_state = states[-1]
    window_sizes = [4, 8, 16, 32, 64]
    window_sizes = [w for w in window_sizes if w < len(final_state) // 2]
    
    roughness_by_window = []
    for w in window_sizes:
        n_windows = len(final_state) // w
        window_roughness = []
        for i in range(n_windows):
            window = final_state[i*w:(i+1)*w]
            window_roughness.append(np.std(window))
        roughness_by_window.append(np.mean(window_roughness))
    
    if len(window_sizes) > 2 and all(r > 1e-10 for r in roughness_by_window):
        log_L = np.log(window_sizes)
        log_wL = np.log(roughness_by_window)
        slope, _, r_value, _, _ = linregress(log_L, log_wL)
        alpha = slope
        alpha_r2 = r_value ** 2
    else:
        alpha = 0.5
        alpha_r2 = 0
    
    # Dynamic exponent
    z = alpha / beta if beta > 0.01 else float('inf')
    
    # KPZ nonlinearity test: (grad Psi)² correlation with dw/dt
    grad_psi = np.diff(psi)
    grad_psi_sq = grad_psi ** 2
    d_roughness = np.diff(roughness)
    
    if len(grad_psi_sq) > 10 and len(d_roughness) > 10:
        min_len = min(len(grad_psi_sq), len(d_roughness))
        corr, pval = pearsonr(grad_psi_sq[:min_len], d_roughness[:min_len])
    else:
        corr, pval = 0, 1
    
    # Classification
    if 0.3 < alpha < 0.6 and 0.15 < beta < 0.4:
        universality_class = 'KPZ'
    elif 0.4 < alpha < 0.6 and beta < 0.1:
        universality_class = 'Saturated'
    elif 0.4 < alpha < 0.6 and 0.2 < beta < 0.3:
        universality_class = 'EW'
    else:
        universality_class = 'Unknown'
    
    return KPZResult(
        alpha_exponent=alpha,
        alpha_r2=alpha_r2,
        beta_exponent=beta,
        beta_r2=beta_r2,
        z_exponent=z if z != float('inf') else 0,
        grad_psi_sq_correlation=corr,
        grad_psi_sq_pvalue=pval,
        universality_class=universality_class,
        kpz_signature_detected=(corr > 0.3 and pval < 0.05)
    )


def test_cgle_binding(state_history: List[torch.Tensor], psi_history: List[float], 
                      threshold: float = 0.5) -> CGLEResult:
    """
    Test for CGLE-like phase synchronization.
    
    Predictions:
    - Phase coherence should increase after threshold crossing
    - Kuramoto order parameter r should correlate with Psi
    """
    states = np.array([s.numpy() for s in state_history])
    psi = np.array(psi_history)
    
    # Compute phase coherence at each timestep
    # Treat state as complex oscillators: Z = state * exp(i * angle)
    def compute_kuramoto_r(state):
        # Use state values as "phases" (normalized to 0-2π)
        phases = 2 * np.pi * (state - state.min()) / (state.max() - state.min() + 1e-10)
        z = np.exp(1j * phases)
        r = np.abs(np.mean(z))
        return r
    
    coherence = np.array([compute_kuramoto_r(s) for s in states])
    
    # Find threshold crossing
    crossing_idx = None
    for i in range(1, len(psi)):
        if psi[i-1] < threshold <= psi[i]:
            crossing_idx = i
            break
    
    if crossing_idx is not None and crossing_idx > 10:
        r_before = np.mean(coherence[max(0, crossing_idx-20):crossing_idx])
        r_after = np.mean(coherence[crossing_idx:min(len(coherence), crossing_idx+20)])
        sync_gain = r_after / r_before if r_before > 0.01 else 1.0
    else:
        r_before = np.mean(coherence[:len(coherence)//2])
        r_after = np.mean(coherence[len(coherence)//2:])
        sync_gain = r_after / r_before if r_before > 0.01 else 1.0
    
    # Correlation with Psi
    corr, pval = pearsonr(coherence, psi)
    
    # Classification
    if np.mean(coherence) > 0.7:
        binding_mode = 'phase-locked'
    elif np.mean(coherence) < 0.3:
        binding_mode = 'turbulent'
    else:
        binding_mode = 'mixed'
    
    return CGLEResult(
        mean_coherence=np.mean(coherence),
        coherence_at_threshold=coherence[crossing_idx] if crossing_idx else coherence[len(coherence)//2],
        coherence_after_threshold=r_after,
        synchronization_gain=sync_gain,
        r_psi_correlation=corr,
        r_psi_pvalue=pval,
        binding_mode=binding_mode,
        cgle_signature_detected=(sync_gain > 1.1 and corr > 0.5)
    )


def test_metabolic_phenotype(psi_history: List[float], state_history: List[torch.Tensor],
                             delta_basal: float = 0.1, delta_spike: float = 0.2) -> MetabolicResult:
    """
    Test metabolic phenotype classification.
    
    Predictions:
    - Phase-Driven: High spike cost, low basal cost, high variance
    - Homeostatic: Low spike cost, high basal cost, low variance
    """
    psi = np.array(psi_history)
    
    # Compute metabolic costs
    basal_cost = delta_basal * np.sum(psi ** 2)
    spike_cost = delta_spike * np.sum(np.diff(psi) ** 2)
    total_cost = basal_cost + spike_cost
    
    # Variance
    variance = np.var(psi[-50:]) if len(psi) >= 50 else np.var(psi)
    
    # Velocity
    velocities = [torch.norm(state_history[i] - state_history[i-1]).item() 
                  for i in range(1, len(state_history))]
    mean_velocity = np.mean(velocities)
    
    # Simulate energy dynamics
    E = np.ones(len(psi))
    recovery_rate = 0.08
    for i in range(1, len(psi)):
        dE = recovery_rate * (1 - E[i-1]) - delta_basal * psi[i-1]**2 - delta_spike * (psi[i] - psi[i-1])**2
        E[i] = np.clip(E[i-1] + dE, 0.05, 1.0)
    
    # Fatigue events (E drops below threshold)
    E_crit = 0.3
    fatigue_events = np.sum(np.diff((E < E_crit).astype(int)) == 1)
    
    # Classification
    if variance < 0.0001:
        phenotype = 'Homeostatic'
    elif variance > 0.001:
        phenotype = 'Phase-Driven'
    else:
        phenotype = 'Intermediate'
    
    return MetabolicResult(
        total_basal_cost=basal_cost,
        total_spike_cost=spike_cost,
        total_cost=total_cost,
        psi_variance=variance,
        mean_velocity=mean_velocity,
        fatigue_events=fatigue_events,
        min_energy=np.min(E),
        phenotype=phenotype
    )


def test_stability(psi_history: List[float], catalyst_epoch: int = 300, 
                   threshold: float = 0.5) -> StabilityResult:
    """
    Test attractor stability and locking behavior.
    
    Measures:
    - How stable is the system once it crosses threshold?
    - How quickly does it recover from perturbation?
    - Does it oscillate or lock into a fixed point?
    """
    psi = np.array(psi_history)
    n = len(psi)
    
    # Basic variance metrics
    psi_variance = np.var(psi[-50:]) if n >= 50 else np.var(psi)
    psi_std = np.std(psi[-50:]) if n >= 50 else np.std(psi)
    
    # Time above threshold
    above_threshold = psi >= threshold
    time_above = np.mean(above_threshold)
    
    # Count threshold crossings
    crossings = np.sum(np.abs(np.diff(above_threshold.astype(int))))
    
    # Longest streak above threshold
    longest_streak = 0
    current_streak = 0
    for val in above_threshold:
        if val:
            current_streak += 1
            longest_streak = max(longest_streak, current_streak)
        else:
            current_streak = 0
    
    # Return rate after catalyst perturbation
    # Measure how many epochs until Psi stabilizes after catalyst
    if catalyst_epoch < n - 20:
        post_catalyst = psi[catalyst_epoch:catalyst_epoch + 50]
        if len(post_catalyst) > 10:
            # Find when variance drops below threshold (stabilized)
            window_size = 5
            return_epoch = len(post_catalyst)
            for i in range(window_size, len(post_catalyst)):
                window_var = np.var(post_catalyst[i-window_size:i])
                if window_var < 0.001:
                    return_epoch = i
                    break
            return_rate = return_epoch
        else:
            return_rate = float('inf')
    else:
        return_rate = float('inf')
    
    # Perturbation recovery: compare pre-catalyst stable to post-catalyst stable
    if catalyst_epoch > 50 and catalyst_epoch < n - 50:
        pre_stable = np.mean(psi[catalyst_epoch-30:catalyst_epoch-10])
        post_stable = np.mean(psi[catalyst_epoch+30:catalyst_epoch+50])
        perturbation_recovery = post_stable - pre_stable
    else:
        perturbation_recovery = 0
    
    # Drift rate: linear trend in Psi over late training
    if n >= 100:
        late_psi = psi[-100:]
        t = np.arange(len(late_psi))
        slope, _, _, _, _ = linregress(t, late_psi)
        drift_rate = slope * 100  # Per 100 epochs
    else:
        drift_rate = 0
    
    # Compute composite stability score (0-1)
    # Higher is more stable
    variance_score = np.exp(-psi_variance * 1000)  # Low variance = high score
    crossing_score = np.exp(-crossings / 10)  # Few crossings = high score
    streak_score = min(1.0, longest_streak / (n * 0.8))  # Long streaks = high score
    time_score = time_above  # More time above threshold = higher score
    recovery_score = np.exp(-return_rate / 20) if return_rate < float('inf') else 0.5
    
    stability_score = (
        0.3 * variance_score +
        0.2 * crossing_score +
        0.2 * streak_score +
        0.2 * time_score +
        0.1 * recovery_score
    )
    
    # Classification based on composite metrics
    if psi_variance < 0.00001 and crossings <= 2:
        stability_class = 'Locked'
    elif psi_variance < 0.0001 and crossings <= 5:
        stability_class = 'Stable'
    elif psi_variance < 0.001:
        stability_class = 'Oscillating'
    else:
        stability_class = 'Unstable'
    
    return StabilityResult(
        psi_variance=psi_variance,
        psi_std=psi_std,
        time_above_threshold=time_above,
        crossing_count=int(crossings),
        longest_streak_above=longest_streak,
        return_rate=return_rate if return_rate < float('inf') else -1,
        perturbation_recovery=perturbation_recovery,
        drift_rate=drift_rate,
        stability_score=stability_score,
        stability_class=stability_class
    )


# ============================================================
# FULL VALIDATION PIPELINE
# ============================================================

def validate_architecture(
    model: nn.Module,
    architecture_name: str,
    epochs: int = 500,
    catalyst_epoch: int = 300,
    vocab_size: int = 64,
    seq_len: int = 32,
    lr: float = 2e-4,
    verbose: bool = True
) -> ArchitectureValidationResult:
    """
    Run complete validation suite on one architecture.
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Validating: {architecture_name}")
        print(f"State dimension: {model.get_state_dim()}")
        print(f"{'='*60}")
    
    # Train and collect data
    result = train_architecture(
        model,
        epochs=epochs,
        catalyst_epoch=catalyst_epoch,
        vocab_size=vocab_size,
        seq_len=seq_len,
        lr=lr,
    )
    
    psi_history = result['psi_history']
    state_history = result['state_history']
    
    # Run all tests
    if verbose:
        print("\nRunning validation tests...")
    
    phase_result = test_phase_transition(psi_history)
    if verbose:
        status = "PASS" if phase_result.transition_detected else "FAIL"
        print(f"  Phase Transition: {status} (epoch {phase_result.transition_epoch})")
    
    two_stage_result = test_two_stage_dynamics(psi_history, catalyst_epoch)
    if verbose:
        status = "PASS" if two_stage_result.two_stage_better else "FAIL"
        print(f"  Two-Stage Dynamics: {status} (R² improvement: {two_stage_result.r2_improvement:.3f})")
    
    kpz_result = test_kpz_scaling(state_history, psi_history)
    if verbose:
        status = "PASS" if kpz_result.kpz_signature_detected else "FAIL"
        print(f"  KPZ Scaling: {status} (α={kpz_result.alpha_exponent:.3f}, class={kpz_result.universality_class})")
    
    cgle_result = test_cgle_binding(state_history, psi_history)
    if verbose:
        status = "PASS" if cgle_result.cgle_signature_detected else "FAIL"
        print(f"  CGLE Binding: {status} (gain={cgle_result.synchronization_gain:.2f}, r-Psi={cgle_result.r_psi_correlation:.3f})")
    
    metabolic_result = test_metabolic_phenotype(psi_history, state_history)
    if verbose:
        print(f"  Metabolic Phenotype: {metabolic_result.phenotype} (variance={metabolic_result.psi_variance:.6f})")
    
    stability_result = test_stability(psi_history, catalyst_epoch)
    if verbose:
        print(f"  Stability: {stability_result.stability_class} (score={stability_result.stability_score:.3f}, crossings={stability_result.crossing_count})")
    
    # Count passes (stability adds to score if Locked or Stable)
    tests_passed = sum([
        phase_result.transition_detected and phase_result.stable_crossing,
        two_stage_result.two_stage_better,
        kpz_result.kpz_signature_detected,
        cgle_result.cgle_signature_detected,
        stability_result.stability_class in ['Locked', 'Stable'],
    ])
    total_tests = 5
    
    return ArchitectureValidationResult(
        architecture_name=architecture_name,
        state_dim=model.get_state_dim(),
        final_psi=result['final_psi'],
        final_phase=result['final_phase'],
        psi_history=psi_history,
        phase_transition=phase_result,
        two_stage=two_stage_result,
        kpz=kpz_result,
        cgle=cgle_result,
        metabolic=metabolic_result,
        stability=stability_result,
        tests_passed=tests_passed,
        total_tests=total_tests,
        pass_rate=tests_passed / total_tests
    )


def run_full_validation_suite(
    epochs: int = 500, 
    catalyst_epoch: int = 300,
    vocab_size: int = 64,
    seq_len: int = 32,
    lr: float = 2e-4,
    state_dim: int = 128,
) -> Dict[str, ArchitectureValidationResult]:
    """
    Run complete validation across all architectures.
    
    Default parameters match original phenotype experiments (Table 6).
    """
    print("=" * 70)
    print("MULTI-ARCHITECTURE PHASE TRANSITION PDE VALIDATION SUITE")
    print("=" * 70)
    print(f"\nParameters (matching original experiments):")
    print(f"  Epochs: {epochs}")
    print(f"  Catalyst: {catalyst_epoch}")
    print(f"  Vocab size: {vocab_size}")
    print(f"  Sequence length: {seq_len}")
    print(f"  Learning rate: {lr}")
    print(f"  State dimension: {state_dim}")
    print()
    
    # All architectures use same state dimension for fair comparison
    architectures = {
        'LSTM': StatefulLSTM(vocab_size=vocab_size, hidden_dim=state_dim, num_layers=2),
        'GRU': StatefulGRU(vocab_size=vocab_size, hidden_dim=state_dim, num_layers=2),
        'SSM': StatefulSSM(vocab_size=vocab_size, state_dim=state_dim),
        'ESN': StatefulESN(vocab_size=vocab_size, reservoir_dim=state_dim * 2),
    }
    
    results = {}
    
    for name, model in architectures.items():
        try:
            results[name] = validate_architecture(
                model, name, epochs, catalyst_epoch, vocab_size, seq_len, lr
            )
        except Exception as e:
            print(f"\n{name} FAILED: {e}")
            import traceback
            traceback.print_exc()
            results[name] = None
    
    return results


def generate_validation_report(results: Dict[str, ArchitectureValidationResult]) -> str:
    """Generate markdown report of validation results."""
    
    lines = [
        "# Multi-Architecture PDE Validation Report",
        "",
        "## Summary Table",
        "",
        "| Architecture | Final Psi | Phase | Phase Trans | Two-Stage | KPZ | CGLE | Stability | Phenotype | Pass Rate |",
        "|--------------|-----------|-------|-------------|-----------|-----|------|-----------|-----------|-----------|",
    ]
    
    for name, result in results.items():
        if result is None:
            lines.append(f"| {name} | ERROR | - | - | - | - | - | - | - | 0% |")
            continue
            
        pt = "Y" if result.phase_transition.stable_crossing else "N"
        ts = "Y" if result.two_stage.two_stage_better else "N"
        kpz = "Y" if result.kpz.kpz_signature_detected else "N"
        cgle = "Y" if result.cgle.cgle_signature_detected else "N"
        stab = result.stability.stability_class
        
        lines.append(
            f"| {name} | {result.final_psi:.3f} | {result.final_phase} | "
            f"{pt} | {ts} | {kpz} | {cgle} | {stab} | {result.metabolic.phenotype} | "
            f"{result.pass_rate*100:.0f}% |"
        )
    
    lines.extend([
        "",
        "## Detailed Results",
        "",
    ])
    
    for name, result in results.items():
        if result is None:
            continue
            
        lines.extend([
            f"### {name}",
            "",
            f"**State Dimension:** {result.state_dim}",
            f"**Final Psi:** {result.final_psi:.4f} ({result.final_phase})",
            "",
            "**Phase Transition:**",
            f"- Detected: {result.phase_transition.transition_detected}",
            f"- Epoch: {result.phase_transition.transition_epoch}",
            f"- Stable: {result.phase_transition.stable_crossing}",
            f"- Oscillations: {result.phase_transition.oscillations_at_threshold}",
            "",
            "**Two-Stage Dynamics:**",
            f"- Single R²: {result.two_stage.single_r2:.4f}",
            f"- Two-Stage R²: {result.two_stage.two_stage_r2:.4f}",
            f"- Improvement: {result.two_stage.r2_improvement:.4f}",
            f"- Boost Magnitude: {result.two_stage.boost_magnitude:.4f}",
            "",
            "**KPZ Scaling:**",
            f"- α exponent: {result.kpz.alpha_exponent:.4f} (R²={result.kpz.alpha_r2:.3f})",
            f"- β exponent: {result.kpz.beta_exponent:.4f} (R²={result.kpz.beta_r2:.3f})",
            f"- Universality class: {result.kpz.universality_class}",
            f"- (grad Psi)² correlation: {result.kpz.grad_psi_sq_correlation:.4f} (p={result.kpz.grad_psi_sq_pvalue:.4f})",
            "",
            "**CGLE Binding:**",
            f"- Mean coherence: {result.cgle.mean_coherence:.4f}",
            f"- Sync gain at threshold: {result.cgle.synchronization_gain:.4f}",
            f"- r-Psi correlation: {result.cgle.r_psi_correlation:.4f}",
            f"- Binding mode: {result.cgle.binding_mode}",
            "",
            "**Metabolic Phenotype:**",
            f"- Total cost: {result.metabolic.total_cost:.2f}",
            f"- Variance: {result.metabolic.psi_variance:.6f}",
            f"- Phenotype: {result.metabolic.phenotype}",
            "",
            "**Stability Analysis:**",
            f"- Stability class: {result.stability.stability_class}",
            f"- Stability score: {result.stability.stability_score:.4f}",
            f"- Time above threshold: {result.stability.time_above_threshold:.1%}",
            f"- Threshold crossings: {result.stability.crossing_count}",
            f"- Longest streak above: {result.stability.longest_streak_above} epochs",
            f"- Return rate after perturbation: {result.stability.return_rate} epochs",
            f"- Drift rate: {result.stability.drift_rate:.6f} per 100 epochs",
            "",
        ])
    
    # Universality analysis
    lines.extend([
        "## Universality Analysis",
        "",
    ])
    
    valid_results = [r for r in results.values() if r is not None]
    if valid_results:
        # Check if dynamics are conserved
        all_transition = all(r.phase_transition.transition_detected for r in valid_results)
        all_recursive_or_saturated = all(r.final_phase in ['Recursive', 'Saturated'] for r in valid_results)
        
        if all_transition and all_recursive_or_saturated:
            lines.append("**CONCLUSION: PDE dynamics appear SUBSTRATE-INDEPENDENT**")
            lines.append("")
            lines.append("All architectures showed:")
            lines.append("- Phase transitions at observer threshold")
            lines.append("- Stable Recursive/Saturated states")
            lines.append("- Similar qualitative dynamics")
        else:
            lines.append("**CONCLUSION: PDE dynamics may be ARCHITECTURE-DEPENDENT**")
            lines.append("")
            lines.append("Not all architectures achieved Recursive or Saturated states.")
    
    return "\n".join(lines)


def plot_validation_comparison(results: Dict[str, ArchitectureValidationResult], 
                               output_dir: Path = Path('figures')):
    """Generate comparison plots."""
    
    output_dir.mkdir(exist_ok=True)
    
    valid_results = {k: v for k, v in results.items() if v is not None}
    if not valid_results:
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    colors = {'LSTM': '#e74c3c', 'GRU': '#3498db', 'SSM': '#27ae60', 'ESN': '#9b59b6'}
    
    # (a) Psi trajectories
    ax = axes[0, 0]
    for name, result in valid_results.items():
        ax.plot(result.psi_history, label=name, color=colors.get(name, 'gray'), alpha=0.8)
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
    ax.axhline(0.7, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Psi')
    ax.set_title('(a) Activation Trajectories')
    ax.legend()
    ax.set_ylim(0, 1)
    
    # (b) Test pass rates
    ax = axes[0, 1]
    names = list(valid_results.keys())
    pass_rates = [valid_results[n].pass_rate for n in names]
    ax.bar(names, pass_rates, color=[colors.get(n, 'gray') for n in names], alpha=0.8)
    ax.set_ylabel('Pass Rate')
    ax.set_title('(b) Validation Pass Rate')
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color='red', linestyle='--', alpha=0.5)
    
    # (c) KPZ exponents
    ax = axes[0, 2]
    alphas = [valid_results[n].kpz.alpha_exponent for n in names]
    betas = [valid_results[n].kpz.beta_exponent for n in names]
    x = np.arange(len(names))
    width = 0.35
    ax.bar(x - width/2, alphas, width, label='α', color='steelblue')
    ax.bar(x + width/2, betas, width, label='β', color='coral')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel('Exponent')
    ax.set_title('(c) KPZ Scaling Exponents')
    ax.legend()
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.3, label='KPZ α')
    ax.axhline(0.33, color='gray', linestyle=':', alpha=0.3, label='KPZ β')
    
    # (d) CGLE metrics
    ax = axes[1, 0]
    coherence = [valid_results[n].cgle.mean_coherence for n in names]
    sync_gain = [valid_results[n].cgle.synchronization_gain for n in names]
    ax.bar(x - width/2, coherence, width, label='Coherence', color='steelblue')
    ax.bar(x + width/2, sync_gain, width, label='Sync Gain', color='coral')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel('Value')
    ax.set_title('(d) CGLE Binding Metrics')
    ax.legend()
    
    # (e) Metabolic costs
    ax = axes[1, 1]
    basal = [valid_results[n].metabolic.total_basal_cost for n in names]
    spike = [valid_results[n].metabolic.total_spike_cost for n in names]
    ax.bar(x - width/2, basal, width, label='Basal', color='steelblue')
    ax.bar(x + width/2, spike, width, label='Spike', color='coral')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel('Cost')
    ax.set_title('(e) Metabolic Cost Structure')
    ax.legend()
    
    # (f) Summary heatmap
    ax = axes[1, 2]
    test_names = ['Phase Trans', 'Two-Stage', 'KPZ', 'CGLE']
    data = []
    for name in names:
        r = valid_results[name]
        row = [
            1 if r.phase_transition.stable_crossing else 0,
            1 if r.two_stage.two_stage_better else 0,
            1 if r.kpz.kpz_signature_detected else 0,
            1 if r.cgle.cgle_signature_detected else 0,
        ]
        data.append(row)
    
    data = np.array(data)
    im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    ax.set_xticks(range(len(test_names)))
    ax.set_xticklabels(test_names, rotation=45, ha='right')
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_title('(f) Test Results Matrix')
    
    # Add text annotations
    for i in range(len(names)):
        for j in range(len(test_names)):
            text = 'Y' if data[i, j] else 'N'
            ax.text(j, i, text, ha='center', va='center', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'architecture_validation_suite.png', dpi=300)
    plt.close()
    
    print(f"\nSaved validation plot to {output_dir / 'architecture_validation_suite.png'}")
    
    # Generate dedicated stability figure for paper
    plot_stability_figure(results, output_dir)


def plot_stability_figure(results: Dict[str, ArchitectureValidationResult], 
                          output_dir: Path = Path('figures')):
    """Generate publication-quality stability comparison figure."""
    
    valid_results = {k: v for k, v in results.items() if v is not None}
    if not valid_results:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    colors = {'LSTM': '#e74c3c', 'GRU': '#3498db', 'SSM': '#27ae60', 'ESN': '#9b59b6'}
    
    names = list(valid_results.keys())
    
    # (a) Psi trajectories - the key visualization
    ax = axes[0, 0]
    for name, result in valid_results.items():
        ax.plot(result.psi_history, label=f"{name} ({result.stability.stability_class})", 
                color=colors.get(name, 'gray'), alpha=0.8, linewidth=1.5)
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5, label='Threshold')
    ax.axhline(0.7, color='gray', linestyle=':', alpha=0.3)
    ax.axvline(300, color='orange', linestyle='--', alpha=0.5, label='Catalyst')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Activation Field (Psi)')
    ax.set_title('(a) Activation Trajectories by Architecture')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 500)
    
    # (b) Stability score vs Final Psi
    ax = axes[0, 1]
    for name in names:
        r = valid_results[name]
        ax.scatter(r.final_psi, r.stability.stability_score, 
                   s=200, c=colors.get(name, 'gray'), label=name, alpha=0.8, edgecolors='black')
        ax.annotate(name, (r.final_psi, r.stability.stability_score), 
                    xytext=(5, 5), textcoords='offset points', fontsize=9)
    ax.set_xlabel('Final Psi')
    ax.set_ylabel('Stability Score')
    ax.set_title('(b) Stability vs Activation Level')
    ax.set_xlim(0.4, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.3)
    ax.axvline(0.5, color='gray', linestyle='--', alpha=0.3)
    
    # (c) Threshold crossings (log scale)
    ax = axes[1, 0]
    crossings = [max(1, valid_results[n].stability.crossing_count) for n in names]  # min 1 for log scale
    bars = ax.bar(names, crossings, color=[colors.get(n, 'gray') for n in names], alpha=0.8)
    ax.set_ylabel('Threshold Crossings (log scale)')
    ax.set_title('(c) Attractor Stability: Threshold Crossings')
    ax.set_yscale('log')
    ax.set_ylim(0.5, 200)
    # Add value labels
    for bar, val in zip(bars, [valid_results[n].stability.crossing_count for n in names]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1, 
                str(val), ha='center', va='bottom', fontsize=10)
    
    # (d) Stability classification summary
    ax = axes[1, 1]
    stability_classes = ['Locked', 'Stable', 'Oscillating', 'Unstable']
    class_colors = {'Locked': '#2ecc71', 'Stable': '#3498db', 'Oscillating': '#f39c12', 'Unstable': '#e74c3c'}
    
    # Create data for grouped bar chart
    metrics = ['Time Above\nThreshold', 'Longest\nStreak (/500)', 'Stability\nScore']
    x = np.arange(len(names))
    width = 0.25
    
    time_above = [valid_results[n].stability.time_above_threshold for n in names]
    streak_norm = [valid_results[n].stability.longest_streak_above / 500 for n in names]
    scores = [valid_results[n].stability.stability_score for n in names]
    
    ax.bar(x - width, time_above, width, label='Time Above Threshold', color='steelblue', alpha=0.8)
    ax.bar(x, streak_norm, width, label='Longest Streak (normalized)', color='coral', alpha=0.8)
    ax.bar(x + width, scores, width, label='Stability Score', color='forestgreen', alpha=0.8)
    
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel('Value (0-1)')
    ax.set_title('(d) Stability Metrics Comparison')
    ax.legend(loc='lower left', fontsize=7, framealpha=0.9)
    ax.set_ylim(0, 1.25)  # Extra headroom for labels
    
    # Add stability class labels above bars
    for i, name in enumerate(names):
        stab_class = valid_results[name].stability.stability_class
        max_val = max(time_above[i], streak_norm[i], scores[i])
        ax.text(i, max_val + 0.08, stab_class, ha='center', va='bottom', fontsize=8, 
                fontweight='bold', color=class_colors.get(stab_class, 'black'))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fig_architecture_stability.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved stability figure to {output_dir / 'fig_architecture_stability.png'}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("\nStarting comprehensive multi-architecture validation...")
    print("This validates PDE predictions across different substrates.\n")
    
    results = run_full_validation_suite(epochs=500, catalyst_epoch=300)
    
    # Generate report
    report = generate_validation_report(results)
    print("\n" + "=" * 70)
    print(report)
    
    # Save report
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    
    with open(output_dir / 'validation_report.md', 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"\nReport saved to {output_dir / 'validation_report.md'}")
    
    # Save JSON results
    # Helper to convert numpy types to Python native types
    def to_native(obj):
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [to_native(v) for v in obj]
        return obj
    
    json_results = {}
    for name, result in results.items():
        if result is None:
            json_results[name] = {'error': True}
            continue
        json_results[name] = to_native({
            'final_psi': result.final_psi,
            'final_phase': result.final_phase,
            'tests_passed': result.tests_passed,
            'pass_rate': result.pass_rate,
            'phase_transition': {
                'detected': result.phase_transition.transition_detected,
                'epoch': result.phase_transition.transition_epoch,
                'stable': result.phase_transition.stable_crossing,
            },
            'two_stage': {
                'r2_improvement': result.two_stage.r2_improvement,
                'better': result.two_stage.two_stage_better,
            },
            'kpz': {
                'alpha': result.kpz.alpha_exponent,
                'beta': result.kpz.beta_exponent,
                'class': result.kpz.universality_class,
                'signature': result.kpz.kpz_signature_detected,
            },
            'cgle': {
                'coherence': result.cgle.mean_coherence,
                'sync_gain': result.cgle.synchronization_gain,
                'correlation': result.cgle.r_psi_correlation,
                'signature': result.cgle.cgle_signature_detected,
            },
            'metabolic': {
                'phenotype': result.metabolic.phenotype,
                'total_cost': result.metabolic.total_cost,
                'variance': result.metabolic.psi_variance,
            },
            'stability': {
                'class': result.stability.stability_class,
                'score': result.stability.stability_score,
                'time_above_threshold': result.stability.time_above_threshold,
                'crossing_count': result.stability.crossing_count,
                'longest_streak': result.stability.longest_streak_above,
                'return_rate': result.stability.return_rate,
                'drift_rate': result.stability.drift_rate,
            }
        })
    
    with open(output_dir / 'validation_results.json', 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"Results saved to {output_dir / 'validation_results.json'}")
    
    # Generate plots
    plot_validation_comparison(results)
    
    print("\n" + "=" * 70)
    print("VALIDATION SUITE COMPLETE")
    print("=" * 70)
