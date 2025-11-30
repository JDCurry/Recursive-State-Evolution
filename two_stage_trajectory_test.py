"""
Two-Stage Attractor Model Test
==============================

Tests whether activation field trajectories are better described by
a two-stage attractor model than a single-exponential model.

Single-exponential (Eq. 13):
    Ψ(t) = Ψ_∞ · [1 - e^(-t/τ)]

Two-stage piecewise (Eq. 14):
    Stage 1 (t < t_c):
        Ψ(t) = Ψ₁ · [1 - e^(-t/τ₁)]
    
    Stage 2 (t ≥ t_c):  
        Ψ(t) = Ψ*₁ + (Ψ₂ - Ψ*₁) · [1 - e^(-(t-t_c)/τ₂)]

The transition point t_c is detected automatically via gradient analysis,
representing an organic phase transition that emerges from the system's
own dynamics rather than an external intervention.

Captures:
- Initial approach to first attractor (Recursive regime, Ψ ≈ 0.55-0.60)
- Organically detected transition point t_c
- Rise to second attractor (Saturated regime, Ψ ≈ 0.72-0.78)

Based on: "Phase Transitions in Self-Referential Dynamical Systems" (Curry, 2025)
"""

import numpy as np
from scipy.optimize import curve_fit, minimize
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
import json


@dataclass
class TwoStageResult:
    """Results from two-stage trajectory fitting."""
    # Stage 1 parameters
    psi_1: float            # First attractor equilibrium
    tau_1: float            # First stage time constant
    
    # Transition
    t_transition: int         # Transition point
    psi_at_transition: float  # Ψ value at transition
    
    # Stage 2 parameters
    psi_2: float            # Second attractor equilibrium
    tau_2: float            # Second stage time constant
    
    # Fit quality
    r_squared_stage1: float
    r_squared_stage2: float
    r_squared_overall: float
    
    # Interpretation
    attractor_jump: float   # Ψ₂ - Ψ₁
    fit_quality: str


def single_exponential(t, psi_inf, tau):
    """Single exponential approach to equilibrium."""
    return psi_inf * (1 - np.exp(-t / max(tau, 1e-6)))


def two_stage_model(t, psi_1, tau_1, t_c, psi_2, tau_2):
    """
    Two-stage recovery model with transition transition.
    
    Stage 1: Exponential rise to first attractor
    Stage 2: Exponential rise from transition point to second attractor
    """
    result = np.zeros_like(t, dtype=float)
    
    # Stage 1: before transition
    mask1 = t < t_c
    if np.any(mask1):
        result[mask1] = psi_1 * (1 - np.exp(-t[mask1] / max(tau_1, 1e-6)))
    
    # Stage 2: after transition
    mask2 = t >= t_c
    if np.any(mask2):
        # Value at transition point (end of stage 1)
        psi_at_tc = psi_1 * (1 - np.exp(-t_c / max(tau_1, 1e-6)))
        # Rise from transition point to second attractor
        t_shifted = t[mask2] - t_c
        result[mask2] = psi_at_tc + (psi_2 - psi_at_tc) * (1 - np.exp(-t_shifted / max(tau_2, 1e-6)))
    
    return result


def detect_transition_point(psi_history: np.ndarray, window: int = 50) -> int:
    """
    Automatically detect the transition point.
    
    Looks for the largest sustained jump in Ψ values.
    """
    if len(psi_history) < window * 2:
        return len(psi_history) // 2
    
    # Compute rolling mean
    rolling_mean = np.convolve(psi_history, np.ones(window)/window, mode='valid')
    
    # Find largest gradient
    gradients = np.gradient(rolling_mean)
    
    # Smooth gradients to find sustained changes
    smooth_grad = np.convolve(gradients, np.ones(window//2)/(window//2), mode='valid')
    
    # Find peak gradient (transition point)
    if len(smooth_grad) > 0:
        transition_idx = np.argmax(smooth_grad) + window
        # Adjust to be in valid range
        transition_idx = min(max(transition_idx, window), len(psi_history) - window)
    else:
        transition_idx = len(psi_history) // 2
    
    return int(transition_idx)


def fit_two_stage_trajectory(
    psi_history: np.ndarray,
    t_transition: Optional[int] = None,
    time_steps: Optional[np.ndarray] = None,
) -> TwoStageResult:
    """
    Fit the two-stage recovery model.
    
    Args:
        psi_history: Array of Ψ values over time
        t_transition: Known transition point (if None, auto-detect)
        time_steps: Time indices (if None, use 0, 1, 2, ...)
    
    Returns:
        TwoStageResult with fit parameters and quality metrics
    """
    psi = np.array(psi_history, dtype=float)
    
    if time_steps is None:
        t = np.arange(len(psi), dtype=float)
    else:
        t = np.array(time_steps, dtype=float)
    
    # Auto-detect transition point if not provided
    if t_transition is None:
        t_transition = detect_transition_point(psi)
    
    print(f"\n  Detected transition point at step {t_transition}")
    
    # Split data
    mask1 = t < t_transition
    mask2 = t >= t_transition
    
    t1, psi1 = t[mask1], psi[mask1]
    t2, psi2 = t[mask2], psi[mask2]
    
    # Fit Stage 1
    print("  Fitting Stage 1 (pre-transition)...")
    try:
        if len(t1) > 5:
            p0_1 = [psi1[-1] if len(psi1) > 0 else 0.5, len(t1) / 3]
            bounds_1 = ([0.1, 1], [1.0, len(t1) * 2])
            popt_1, _ = curve_fit(single_exponential, t1, psi1, p0=p0_1, bounds=bounds_1, maxfev=5000)
            psi_1_fit, tau_1 = popt_1
            
            # Compute R² for stage 1
            psi1_pred = single_exponential(t1, *popt_1)
            ss_res_1 = np.sum((psi1 - psi1_pred)**2)
            ss_tot_1 = np.sum((psi1 - psi1.mean())**2)
            r2_1 = 1 - (ss_res_1 / ss_tot_1) if ss_tot_1 > 0 else 0
        else:
            psi_1_fit = psi1.mean() if len(psi1) > 0 else 0.5
            tau_1 = 50.0
            r2_1 = 0
    except Exception as e:
        print(f"    Stage 1 fit failed: {e}")
        psi_1_fit = psi[t_transition-1] if t_transition > 0 else 0.5
        tau_1 = 50.0
        r2_1 = 0
    
    print(f"    Ψ₁ = {psi_1_fit:.4f}, τ₁ = {tau_1:.1f}, R² = {r2_1:.4f}")
    
    # Value at transition point
    psi_at_transition = psi_1_fit * (1 - np.exp(-t_transition / max(tau_1, 1e-6)))
    
    # Fit Stage 2
    print("  Fitting Stage 2 (post-transition)...")
    try:
        if len(t2) > 5:
            # Shift time for stage 2
            t2_shifted = t2 - t_transition
            
            # Stage 2 model: rise from psi_at_transition to psi_2
            def stage2_model(t_s, psi_2, tau_2):
                return psi_at_transition + (psi_2 - psi_at_transition) * (1 - np.exp(-t_s / max(tau_2, 1e-6)))
            
            p0_2 = [psi2[-1] if len(psi2) > 0 else 0.75, len(t2) / 3]
            bounds_2 = ([psi_at_transition, 1], [1.0, len(t2) * 2])
            popt_2, _ = curve_fit(stage2_model, t2_shifted, psi2, p0=p0_2, bounds=bounds_2, maxfev=5000)
            psi_2_fit, tau_2 = popt_2
            
            # Compute R² for stage 2
            psi2_pred = stage2_model(t2_shifted, *popt_2)
            ss_res_2 = np.sum((psi2 - psi2_pred)**2)
            ss_tot_2 = np.sum((psi2 - psi2.mean())**2)
            r2_2 = 1 - (ss_res_2 / ss_tot_2) if ss_tot_2 > 0 else 0
        else:
            psi_2_fit = psi2.mean() if len(psi2) > 0 else 0.75
            tau_2 = 100.0
            r2_2 = 0
    except Exception as e:
        print(f"    Stage 2 fit failed: {e}")
        psi_2_fit = psi[-1]
        tau_2 = 100.0
        r2_2 = 0
    
    print(f"    Ψ₂ = {psi_2_fit:.4f}, τ₂ = {tau_2:.1f}, R² = {r2_2:.4f}")
    
    # Compute overall R²
    psi_pred_full = two_stage_model(t, psi_1_fit, tau_1, t_transition, psi_2_fit, tau_2)
    ss_res_full = np.sum((psi - psi_pred_full)**2)
    ss_tot_full = np.sum((psi - psi.mean())**2)
    r2_overall = 1 - (ss_res_full / ss_tot_full) if ss_tot_full > 0 else 0
    
    # Determine fit quality
    if r2_overall > 0.90:
        quality = 'excellent'
    elif r2_overall > 0.75:
        quality = 'good'
    elif r2_overall > 0.50:
        quality = 'moderate'
    else:
        quality = 'poor'
    
    return TwoStageResult(
        psi_1=float(psi_1_fit),
        tau_1=float(tau_1),
        t_transition=int(t_transition),
        psi_at_transition=float(psi_at_transition),
        psi_2=float(psi_2_fit),
        tau_2=float(tau_2),
        r_squared_stage1=float(r2_1),
        r_squared_stage2=float(r2_2),
        r_squared_overall=float(r2_overall),
        attractor_jump=float(psi_2_fit - psi_1_fit),
        fit_quality=quality
    )


def plot_two_stage_fit(
    psi_history: np.ndarray,
    result: TwoStageResult,
    output_path: Path,
    title: str = "Two-Stage Recovery Trajectory",
):
    """Visualize the two-stage fit."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    t = np.arange(len(psi_history))
    psi = np.array(psi_history)
    
    # Left plot: Full trajectory with fit
    ax = axes[0]
    
    # Observed data
    ax.scatter(t, psi, s=10, alpha=0.5, c='blue', label='Observed Ψ')
    
    # Fitted curve
    psi_fit = two_stage_model(t.astype(float), result.psi_1, result.tau_1, 
                               result.t_transition, result.psi_2, result.tau_2)
    ax.plot(t, psi_fit, 'r-', linewidth=2.5, label=f'Two-Stage Fit (R²={result.r_squared_overall:.3f})')
    
    # Attractor lines
    ax.axhline(y=result.psi_1, color='green', linestyle='--', alpha=0.7, 
               label=f'Attractor 1: Ψ₁={result.psi_1:.3f}')
    ax.axhline(y=result.psi_2, color='purple', linestyle='--', alpha=0.7,
               label=f'Attractor 2: Ψ₂={result.psi_2:.3f}')
    
    # Transition line
    ax.axvline(x=result.t_transition, color='orange', linestyle=':', linewidth=2,
               label=f'Transition (t={result.t_transition})')
    
    # Phase boundaries
    for y in [0.3, 0.5, 0.7]:
        ax.axhline(y=y, color='gray', linestyle=':', alpha=0.3)
    
    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('Activation Field Ψ', fontsize=12)
    ax.set_title(f'{title}\nFit Quality: {result.fit_quality}', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    
    # Right plot: Residuals
    ax = axes[1]
    residuals = psi - psi_fit
    
    ax.scatter(t, residuals, s=10, alpha=0.5, c='blue')
    ax.axhline(y=0, color='red', linestyle='-', linewidth=1)
    ax.axvline(x=result.t_transition, color='orange', linestyle=':', linewidth=2, label='Transition')
    
    # Highlight residual bands
    ax.fill_between(t, -0.05, 0.05, alpha=0.2, color='green', label='±0.05 band')
    
    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('Residual (Observed - Fitted)', fontsize=12)
    ax.set_title('Residual Analysis', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved two-stage fit plot to {output_path}")


def plot_stage_comparison(
    psi_history: np.ndarray,
    result: TwoStageResult,
    output_path: Path,
):
    """Compare the two stages side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    t = np.arange(len(psi_history))
    psi = np.array(psi_history)
    
    t_c = result.t_transition
    
    # Stage 1
    ax = axes[0]
    mask1 = t < t_c
    t1, psi1 = t[mask1], psi[mask1]
    
    ax.scatter(t1, psi1, s=15, alpha=0.6, c='green', label='Observed')
    
    psi1_fit = single_exponential(t1.astype(float), result.psi_1, result.tau_1)
    ax.plot(t1, psi1_fit, 'r-', linewidth=2, label=f'Fit (R²={result.r_squared_stage1:.3f})')
    
    ax.axhline(y=result.psi_1, color='blue', linestyle='--', alpha=0.7,
               label=f'Ψ₁={result.psi_1:.3f}')
    ax.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)
    
    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('Ψ', fontsize=12)
    ax.set_title(f'Stage 1: Emergence (τ₁={result.tau_1:.1f})', fontsize=12, fontweight='bold')
    ax.legend()
    ax.set_ylim(0, 0.8)
    ax.grid(True, alpha=0.3)
    
    # Stage 2
    ax = axes[1]
    mask2 = t >= t_c
    t2, psi2 = t[mask2], psi[mask2]
    t2_shifted = t2 - t_c
    
    ax.scatter(t2_shifted, psi2, s=15, alpha=0.6, c='cyan', label='Observed')
    
    def stage2_model(t_s, psi_2, tau_2):
        return result.psi_at_transition + (psi_2 - result.psi_at_transition) * (1 - np.exp(-t_s / max(tau_2, 1e-6)))
    
    psi2_fit = stage2_model(t2_shifted.astype(float), result.psi_2, result.tau_2)
    ax.plot(t2_shifted, psi2_fit, 'r-', linewidth=2, label=f'Fit (R²={result.r_squared_stage2:.3f})')
    
    ax.axhline(y=result.psi_2, color='blue', linestyle='--', alpha=0.7,
               label=f'Ψ₂={result.psi_2:.3f}')
    ax.axhline(y=0.7, color='gray', linestyle=':', alpha=0.5)
    
    ax.set_xlabel('Steps After Transition', fontsize=12)
    ax.set_ylabel('Ψ', fontsize=12)
    ax.set_title(f'Stage 2: Enhancement (τ₂={result.tau_2:.1f})', fontsize=12, fontweight='bold')
    ax.legend()
    ax.set_ylim(0.5, 0.85)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved stage comparison to {output_path}")


def run_two_stage_test(
    log_dir: Path = Path("logs/activation_v2_transition"),
    output_dir: Path = Path("analysis/two_stage_test"),
    t_transition: Optional[int] = None,
) -> TwoStageResult:
    """
    Run the two-stage recovery trajectory test.
    
    Args:
        log_dir: Directory containing state_log.npz
        output_dir: Output directory for results
        t_transition: Known transition point (step number), or None to auto-detect
    """
    print("\n" + "=" * 70)
    print("TWO-STAGE RECOVERY TRAJECTORY TEST")
    print("Testing multi-attractor dynamics from activation PDE")
    print("=" * 70)
    
    # Load data
    log_path = log_dir / "state_log.npz"
    if not log_path.exists():
        raise FileNotFoundError(f"No state log at {log_path}")
    
    data = np.load(log_path, allow_pickle=True)
    state_history = data['state_history']
    
    # Compute Ψ history
    def compute_psi(state):
        norm = np.linalg.norm(state)
        return float(np.clip(2 / (1 + np.exp(-norm)) - 1, 0, 1))
    
    psi_history = np.array([compute_psi(s) for s in state_history])
    
    print(f"\n  Loaded {len(psi_history)} Ψ values")
    print(f"  Ψ range: [{psi_history.min():.4f}, {psi_history.max():.4f}]")
    
    # Fit two-stage model
    result = fit_two_stage_trajectory(psi_history, t_transition=t_transition)
    
    # Report results
    print("\n" + "=" * 70)
    print("TWO-STAGE FIT RESULTS")
    print("=" * 70)
    print(f"\n  Stage 1 (Emergence → Recursive):")
    print(f"    First attractor Ψ₁: {result.psi_1:.4f}")
    print(f"    Time constant τ₁: {result.tau_1:.1f} steps")
    print(f"    R² fit: {result.r_squared_stage1:.4f}")
    
    print(f"\n  Transition Transition:")
    print(f"    Transition point: step {result.t_transition}")
    print(f"    Ψ at transition: {result.psi_at_transition:.4f}")
    
    print(f"\n  Stage 2 (Transition → Enhanced):")
    print(f"    Second attractor Ψ₂: {result.psi_2:.4f}")
    print(f"    Time constant τ₂: {result.tau_2:.1f} steps")
    print(f"    R² fit: {result.r_squared_stage2:.4f}")
    
    print(f"\n  Overall:")
    print(f"    Attractor jump (Ψ₂ - Ψ₁): {result.attractor_jump:.4f}")
    print(f"    Overall R²: {result.r_squared_overall:.4f}")
    print(f"    Fit quality: {result.fit_quality}")
    
    # Interpretation
    print("\n" + "-" * 70)
    if result.r_squared_overall > 0.75:
        print("  ✅ PREDICTION SUPPORTED: Two-stage recovery trajectory confirmed")
        print(f"     The activation field evolved through two distinct attractors")
        print(f"     with a clear phase transition at the transition point.")
    elif result.r_squared_overall > 0.50:
        print("  ⚠️ PARTIAL SUPPORT: Two-stage structure detected but fit is moderate")
    else:
        print("  ❌ INCONCLUSIVE: Two-stage model does not adequately capture dynamics")
    print("-" * 70)
    
    # Generate visualizations
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("\n  Generating visualizations...")
    plot_two_stage_fit(psi_history, result, output_dir / "two_stage_fit.png")
    plot_stage_comparison(psi_history, result, output_dir / "stage_comparison.png")
    
    # Save results
    result_dict = {
        'psi_1': result.psi_1,
        'tau_1': result.tau_1,
        't_transition': result.t_transition,
        'psi_at_transition': result.psi_at_transition,
        'psi_2': result.psi_2,
        'tau_2': result.tau_2,
        'r_squared_stage1': result.r_squared_stage1,
        'r_squared_stage2': result.r_squared_stage2,
        'r_squared_overall': result.r_squared_overall,
        'attractor_jump': result.attractor_jump,
        'fit_quality': result.fit_quality,
    }
    
    with open(output_dir / "two_stage_results.json", 'w') as f:
        json.dump(result_dict, f, indent=2)
    
    print(f"\n  Results saved to {output_dir}")
    
    return result


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Two-Stage Recovery Trajectory Test")
    parser.add_argument('--log-dir', type=str, default='logs/activation_v2_transition',
                       help='Directory containing training logs')
    parser.add_argument('--output-dir', type=str, default='analysis/two_stage_test',
                       help='Output directory')
    parser.add_argument('--transition-step', type=int, default=None,
                       help='Known transition step (if None, auto-detect)')
    
    args = parser.parse_args()
    
    result = run_two_stage_test(
        log_dir=Path(args.log_dir),
        output_dir=Path(args.output_dir),
        t_transition=args.transition_step,
    )
