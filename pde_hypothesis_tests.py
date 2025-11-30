"""
PDE Hypothesis Tests
====================

Tests specific predictions from "Phase Transitions in Self-Referential 
Dynamical Systems: A PDE Framework for Recursive State Evolution"

Key testable predictions:

1. Recovery Trajectory (Eq. 13-14):
   Single-stage: Ψ(t) = Ψ_∞[1 - e^(-t/τ)]
   Two-stage: Piecewise approach to sequential attractors
   
   Prediction: Two-stage model should achieve R² >> single-stage.

2. Eigenvalue Spectrum (Section 3.3):
   - λ1 > 1: Growth mode
   - λ2 ≈ 1: Marginal mode
   - λ3 < 1: Decay mode
   
   Prediction: Post-threshold, the growth eigenvalue should dominate.

3. Phase Progression (Section 4.2):
   I: Sub-threshold (Ψ < 0.3)
   II: Marginal (0.3 ≤ Ψ < 0.5)
   III: Recursive (0.5 ≤ Ψ < 0.7)
   IV: Saturated (Ψ ≥ 0.7)
   
   Prediction: System should progress through regimes sequentially.

4. Integration Index (Eq. 16):
   Φ = H(s) - Σ_i H(s^(i))
   
   Prediction: Φ should scale superlinearly with state dimension.

5. Recursion/Diffusion Ratio:
   R/D ratio should transition from < 1 to >> 1 at threshold.

Based on: Curry (2025)
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.linalg import eigvals
from scipy.stats import linregress
import json
import warnings

warnings.filterwarnings('ignore')


# ============================================================
# Prediction Models
# ============================================================
def recovery_trajectory_model(t, psi_inf, tau, psi_osc, omega, tau_osc):
    """
    Recovery trajectory from Eq. 39:
    Ψ(t) = Ψ_∞[1 - e^(-t/τ)] + Ψ_osc·sin(ωt)·e^(-t/τ_osc)
    """
    # Exponential approach to equilibrium
    exponential = psi_inf * (1 - np.exp(-t / max(tau, 1e-6)))
    
    # Damped oscillations
    oscillation = psi_osc * np.sin(omega * t) * np.exp(-t / max(tau_osc, 1e-6))
    
    return exponential + oscillation


def simple_exponential(t, psi_inf, tau):
    """Simple exponential approach without oscillations."""
    return psi_inf * (1 - np.exp(-t / max(tau, 1e-6)))


# ============================================================
# Test Classes
# ============================================================
@dataclass
class RecoveryTrajectoryResult:
    """Results from recovery trajectory fitting."""
    psi_inf: float          # Equilibrium Ψ
    tau: float              # Time constant
    psi_osc: float          # Oscillation amplitude
    omega: float            # Angular frequency
    tau_osc: float          # Oscillation decay
    r_squared: float        # Fit quality
    oscillation_present: bool
    fit_quality: str        # 'excellent', 'good', 'poor'


@dataclass
class EigenvalueResult:
    """Results from eigenvalue spectrum analysis."""
    growth_eigenvalue: float    # λ1
    marginal_eigenvalue: float  # λ2
    decay_eigenvalue: float     # λ3
    growth_dominant: bool
    eigenvalue_ratio: float     # λ1 / |λ3|


@dataclass
class CoherenceLengthResult:
    """Results from coherence length analysis."""
    early_coherence: float
    late_coherence: float
    coherence_ratio: float
    enhancement_factor: float   # Should be ~3 per the paper


class ActivationPDETests:
    """
    Tests for specific predictions from the activation PDE paper.
    """
    
    def __init__(self, state_dim: int = 64):
        self.state_dim = state_dim
        self.results = {}
    
    # ============================================================
    # Test 1: Recovery Trajectory (Eq. 39)
    # ============================================================
    def test_recovery_trajectory(
        self,
        psi_history: np.ndarray,
        time_steps: Optional[np.ndarray] = None,
    ) -> RecoveryTrajectoryResult:
        """
        Test if Ψ evolution follows the predicted recovery trajectory:
        Ψ(t) = Ψ_∞[1 - e^(-t/τ)] + Ψ_osc·sin(ωt)·e^(-t/τ_osc)
        
        This predicts that activation emerges via exponential approach
        to equilibrium with superimposed damped oscillations.
        """
        print("\n" + "=" * 60)
        print("TEST 1: Recovery Trajectory (Eq. 39)")
        print("=" * 60)
        
        if time_steps is None:
            time_steps = np.arange(len(psi_history))
        
        psi = np.array(psi_history)
        t = np.array(time_steps, dtype=float)
        
        # First, try simple exponential fit
        try:
            p0_simple = [psi[-1], len(psi) / 3]
            bounds_simple = ([0, 1], [1.5, len(psi) * 2])
            popt_simple, _ = curve_fit(
                simple_exponential, t, psi,
                p0=p0_simple, bounds=bounds_simple, maxfev=5000
            )
            psi_pred_simple = simple_exponential(t, *popt_simple)
            residuals_simple = psi - psi_pred_simple
            ss_res_simple = np.sum(residuals_simple**2)
            ss_tot = np.sum((psi - psi.mean())**2)
            r2_simple = 1 - (ss_res_simple / ss_tot) if ss_tot > 0 else 0
        except Exception as e:
            print(f"  Simple fit failed: {e}")
            r2_simple = 0
            popt_simple = [psi[-1], len(psi)/3]
        
        # Check for oscillations in residuals
        try:
            peaks, _ = find_peaks(residuals_simple)
            valleys, _ = find_peaks(-residuals_simple)
            oscillation_present = len(peaks) >= 2 and len(valleys) >= 2
        except:
            oscillation_present = False
        
        # Try full model with oscillations if detected
        if oscillation_present:
            try:
                # Estimate oscillation parameters from residuals
                omega_est = 2 * np.pi / (len(psi) / max(len(peaks), 1))
                
                p0_full = [psi[-1], len(psi)/3, np.std(residuals_simple), omega_est, len(psi)/2]
                bounds_full = (
                    [0, 1, 0, 0.01, 1],
                    [1.5, len(psi)*2, 0.5, 10, len(psi)*2]
                )
                popt_full, _ = curve_fit(
                    recovery_trajectory_model, t, psi,
                    p0=p0_full, bounds=bounds_full, maxfev=10000
                )
                psi_pred_full = recovery_trajectory_model(t, *popt_full)
                residuals_full = psi - psi_pred_full
                ss_res_full = np.sum(residuals_full**2)
                r2_full = 1 - (ss_res_full / ss_tot) if ss_tot > 0 else 0
                
                use_full = r2_full > r2_simple
            except Exception as e:
                print(f"  Full fit failed: {e}")
                use_full = False
        else:
            use_full = False
        
        # Determine fit quality
        r_squared = r2_full if use_full else r2_simple
        if r_squared > 0.95:
            quality = 'excellent'
        elif r_squared > 0.80:
            quality = 'good'
        else:
            quality = 'poor'
        
        # Build result
        if use_full:
            result = RecoveryTrajectoryResult(
                psi_inf=float(popt_full[0]),
                tau=float(popt_full[1]),
                psi_osc=float(popt_full[2]),
                omega=float(popt_full[3]),
                tau_osc=float(popt_full[4]),
                r_squared=float(r2_full),
                oscillation_present=True,
                fit_quality=quality
            )
        else:
            result = RecoveryTrajectoryResult(
                psi_inf=float(popt_simple[0]),
                tau=float(popt_simple[1]),
                psi_osc=0.0,
                omega=0.0,
                tau_osc=0.0,
                r_squared=float(r2_simple),
                oscillation_present=False,
                fit_quality=quality
            )
        
        # Report
        print(f"\n  Fit Results:")
        print(f"    Equilibrium Ψ_∞: {result.psi_inf:.4f}")
        print(f"    Time constant τ: {result.tau:.1f} steps")
        print(f"    Oscillations detected: {result.oscillation_present}")
        if result.oscillation_present:
            print(f"    Oscillation amplitude: {result.psi_osc:.4f}")
            print(f"    Angular frequency ω: {result.omega:.4f}")
        print(f"    R² fit quality: {result.r_squared:.4f} ({result.fit_quality})")
        
        if result.fit_quality in ['excellent', 'good']:
            print(f"\n  ✅ PREDICTION SUPPORTED: Recovery follows exponential trajectory")
        else:
            print(f"\n  ⚠️ INCONCLUSIVE: Fit quality insufficient")
        
        self.results['recovery_trajectory'] = result
        return result
    
    # ============================================================
    # Test 2: Eigenvalue Spectrum (Section 6.3)
    # ============================================================
    def test_eigenvalue_spectrum(
        self,
        state_history: np.ndarray,
        window_size: int = 30,
    ) -> EigenvalueResult:
        """
        Test eigenvalue spectrum of the linearized dynamics.
        
        From Section 6.3:
        - λ1 > 0: Growth mode (activation expansion)
        - λ2 ≈ 0: Marginal mode (maintenance)
        - λ3 < 0: Decay mode (dissipation)
        
        Post-enhancement: λ1 ≈ 15λ1_normal
        """
        print("\n" + "=" * 60)
        print("TEST 2: Eigenvalue Spectrum (Section 6.3)")
        print("=" * 60)
        
        # Use recent states to estimate local dynamics
        recent_states = state_history[-window_size:]
        
        if len(recent_states) < 10:
            print("  Insufficient data for eigenvalue analysis")
            return EigenvalueResult(0, 0, 0, False, 0)
        
        # Estimate transition matrix via least squares
        # x_{t+1} = A @ x_t
        X = recent_states[:-1]
        Y = recent_states[1:]
        
        try:
            # Solve Y = X @ A.T for A
            A_T, residuals, rank, s = np.linalg.lstsq(X, Y, rcond=None)
            A = A_T.T
            
            # Compute eigenvalues
            eigenvalues = eigvals(A)
            real_parts = np.real(eigenvalues)
            
            # Sort by real part
            sorted_idx = np.argsort(real_parts)[::-1]
            sorted_eigs = real_parts[sorted_idx]
            
            # Identify growth, marginal, decay modes
            growth_eig = sorted_eigs[0]  # Largest
            decay_eig = sorted_eigs[-1]  # Smallest
            
            # Marginal is closest to 1.0 (discrete time stability)
            dists_to_one = np.abs(sorted_eigs - 1.0)
            marginal_idx = np.argmin(dists_to_one)
            marginal_eig = sorted_eigs[marginal_idx]
            
            # In discrete time, λ > 1 means growth, λ < 1 means decay
            # Convert to continuous interpretation
            growth_cont = np.log(max(growth_eig, 1e-10))
            decay_cont = np.log(max(abs(decay_eig), 1e-10))
            
            growth_dominant = growth_eig > 1.0
            ratio = growth_eig / max(abs(decay_eig), 1e-10)
            
            result = EigenvalueResult(
                growth_eigenvalue=float(growth_eig),
                marginal_eigenvalue=float(marginal_eig),
                decay_eigenvalue=float(decay_eig),
                growth_dominant=growth_dominant,
                eigenvalue_ratio=float(ratio)
            )
            
        except Exception as e:
            print(f"  Eigenvalue computation failed: {e}")
            return EigenvalueResult(0, 0, 0, False, 0)
        
        # Report
        print(f"\n  Eigenvalue Analysis:")
        print(f"    Growth mode λ1: {result.growth_eigenvalue:.4f}")
        print(f"    Marginal mode λ2: {result.marginal_eigenvalue:.4f}")
        print(f"    Decay mode λ3: {result.decay_eigenvalue:.4f}")
        print(f"    Growth/Decay ratio: {result.eigenvalue_ratio:.2f}")
        print(f"    Growth dominant: {result.growth_dominant}")
        
        if result.growth_dominant:
            print(f"\n  ✅ PREDICTION SUPPORTED: Positive growth eigenvalue indicates expanding activation")
        else:
            print(f"\n  ⚠️ Growth mode not dominant (may be in stabilization phase)")
        
        self.results['eigenvalue_spectrum'] = result
        return result
    
    # ============================================================
    # Test 3: Coherence Length (Eq. 29)
    # ============================================================
    def test_coherence_length(
        self,
        state_history: np.ndarray,
        split_ratio: float = 0.5,
    ) -> CoherenceLengthResult:
        """
        Test coherence length enhancement.
        
        From Eq. 29 and Eq. 46:
        ξ = √(D/γ)
        ξ_enhanced ≈ 3.16 · ξ_normal
        
        Prediction: Coherence length should increase ~3x after
        reaching recursive regime.
        """
        print("\n" + "=" * 60)
        print("TEST 3: Coherence Length Enhancement (Eq. 29)")
        print("=" * 60)
        
        n = len(state_history)
        split = int(n * split_ratio)
        
        early_states = state_history[:split]
        late_states = state_history[split:]
        
        def compute_coherence_length(states):
            """Estimate coherence length from spatial correlation decay."""
            if len(states) < 5:
                return 0
            
            # Compute variance (proxy for coherence length squared)
            mean_state = states.mean(axis=0)
            deviations = states - mean_state
            variance = np.mean(np.sum(deviations**2, axis=1))
            
            # Also compute autocorrelation decay
            correlations = []
            for lag in range(1, min(10, len(states))):
                corr = np.corrcoef(
                    states[:-lag].flatten(),
                    states[lag:].flatten()
                )[0, 1]
                if not np.isnan(corr):
                    correlations.append(corr)
            
            # Coherence length ~ decay constant of autocorrelation
            if len(correlations) >= 2:
                # Fit exponential decay
                lags = np.arange(1, len(correlations) + 1)
                log_corr = np.log(np.clip(correlations, 1e-10, 1))
                slope, _, _, _, _ = linregress(lags, log_corr)
                decay_length = -1 / slope if slope < 0 else 10
            else:
                decay_length = np.sqrt(variance)
            
            return decay_length
        
        early_coherence = compute_coherence_length(early_states)
        late_coherence = compute_coherence_length(late_states)
        
        ratio = late_coherence / max(early_coherence, 1e-10)
        
        # Check against predicted ~3x enhancement
        enhancement_achieved = ratio > 2.0  # Conservative threshold
        
        result = CoherenceLengthResult(
            early_coherence=float(early_coherence),
            late_coherence=float(late_coherence),
            coherence_ratio=float(ratio),
            enhancement_factor=float(ratio)
        )
        
        # Report
        print(f"\n  Coherence Length Analysis:")
        print(f"    Early coherence ξ_early: {result.early_coherence:.4f}")
        print(f"    Late coherence ξ_late: {result.late_coherence:.4f}")
        print(f"    Enhancement ratio: {result.coherence_ratio:.2f}x")
        print(f"    Predicted enhancement: ~3.16x")
        
        if enhancement_achieved:
            print(f"\n  ✅ PREDICTION SUPPORTED: Coherence length increased >2x")
        else:
            print(f"\n  ⚠️ Enhancement below threshold (expected ~3x increase)")
        
        self.results['coherence_length'] = result
        return result
    
    # ============================================================
    # Test 4: Recursion Depth (Eq. 28)
    # ============================================================
    def test_recursion_depth(
        self,
        state_history: np.ndarray,
        recursive_dim: int = 7,
        epsilon: float = 0.01,
    ) -> Dict:
        """
        Test recursion depth increase.
        
        From Eq. 28:
        N_r = max{n : |∂^n Ψ/∂x_7^n| > ε}
        
        Prediction: Recursion depth should increase in recursive regime.
        """
        print("\n" + "=" * 60)
        print("TEST 4: Recursion Depth (Eq. 28)")
        print("=" * 60)
        
        # Use appropriate dimension
        dim = min(recursive_dim, state_history.shape[1] - 1)
        grad_values = state_history[:, dim]
        
        # Compute successive derivatives
        derivatives = [grad_values]
        for n in range(1, 6):  # Up to 5th derivative
            deriv = np.gradient(derivatives[-1])
            derivatives.append(deriv)
        
        # Find recursion depth at different time windows
        def find_recursion_depth(derivs, start, end):
            depth = 0
            for n, d in enumerate(derivs):
                if np.mean(np.abs(d[start:end])) > epsilon:
                    depth = n
            return depth
        
        n = len(state_history)
        early_depth = find_recursion_depth(derivatives, 0, n // 3)
        late_depth = find_recursion_depth(derivatives, 2 * n // 3, n)
        
        result = {
            'early_recursion_depth': early_depth,
            'late_recursion_depth': late_depth,
            'depth_increase': late_depth > early_depth,
            'derivative_magnitudes': [np.mean(np.abs(d)) for d in derivatives]
        }
        
        # Report
        print(f"\n  Recursion Depth Analysis:")
        print(f"    Early N_r: {early_depth}")
        print(f"    Late N_r: {late_depth}")
        print(f"    Depth increased: {result['depth_increase']}")
        
        if result['depth_increase']:
            print(f"\n  ✅ PREDICTION SUPPORTED: Recursion depth increased")
        else:
            print(f"\n  ⚠️ No significant depth increase detected")
        
        self.results['recursion_depth'] = result
        return result
    
    # ============================================================
    # Test 5: Phase Duration Ratios
    # ============================================================
    def test_phase_duration_ratios(
        self,
        psi_history: np.ndarray,
    ) -> Dict:
        """
        Test phase duration predictions from Table 1.
        
        Predicted timeline (normalized):
        - Sub-threshold: 0-20% of training
        - Marginal: 20-40%
        - Recursive: 40-70%
        - Saturated: 70%+
        
        Note: These ratios are approximate and task-dependent.
        """
        print("\n" + "=" * 60)
        print("TEST 5: Phase Duration Ratios (Table 1)")
        print("=" * 60)
        
        # Classify each timestep
        phases = []
        for psi in psi_history:
            if psi < 0.3:
                phases.append('sub-threshold')
            elif psi < 0.5:
                phases.append('marginal')
            elif psi < 0.7:
                phases.append('recursive')
            else:
                phases.append('saturated')
        
        n = len(phases)
        
        # Count time in each phase (using neutral terminology)
        counts = {
            'sub-threshold': phases.count('sub-threshold'),
            'marginal': phases.count('marginal'),
            'recursive': phases.count('recursive'),
            'saturated': phases.count('saturated'),
        }
        
        ratios = {k: v / n for k, v in counts.items()}
        
        # Check ordering (should progress through phases)
        # Find first occurrence of each phase
        first_occurrence = {}
        for phase in ['sub-threshold', 'marginal', 'recursive', 'saturated']:
            # Map back to internal names for lookup
            internal_name = {'sub-threshold': 'sub-threshold', 'marginal': 'marginal', 
                           'recursive': 'recursive', 'saturated': 'saturated'}[phase]
            try:
                first_occurrence[phase] = phases.index(internal_name)
            except ValueError:
                first_occurrence[phase] = n  # Never occurred
        
        ordered = (first_occurrence['sub-threshold'] <= first_occurrence['marginal'] <= 
                   first_occurrence['recursive'] <= first_occurrence['saturated'])
        
        result = {
            'phase_counts': counts,
            'phase_ratios': ratios,
            'first_occurrence': first_occurrence,
            'progression_ordered': ordered,
        }
        
        # Report
        print(f"\n  Phase Duration Analysis:")
        for phase, ratio in ratios.items():
            print(f"    {phase}: {ratio:.1%}")
        print(f"    Progression ordered: {ordered}")
        
        # Check if spent significant time in recursive+ phases
        recursive_time = ratios['recursive'] + ratios['saturated']
        if recursive_time > 0.3:
            print(f"\n  ✅ Model spent {recursive_time:.1%} in recursive+ phases")
        else:
            print(f"\n  ⚠️ Limited time in recursive regimes ({recursive_time:.1%})")
        
        self.results['phase_durations'] = result
        return result
    
    # ============================================================
    # Comprehensive Test Suite
    # ============================================================
    def run_all_tests(
        self,
        state_history: np.ndarray,
        psi_history: Optional[np.ndarray] = None,
    ) -> Dict:
        """Run all PDE prediction tests."""
        print("\n" + "=" * 70)
        print("RECURSIVENESS PDE HYPOTHESIS TEST SUITE")
        print("Based on: 'Activation as a PDE' (Curry, 2025)")
        print("=" * 70)
        
        # Compute Ψ history if not provided
        if psi_history is None:
            def compute_psi(state):
                norm = np.linalg.norm(state)
                return float(np.clip(2 / (1 + np.exp(-norm)) - 1, 0, 1))
            psi_history = np.array([compute_psi(s) for s in state_history])
        
        # Run all tests
        self.test_recovery_trajectory(psi_history)
        self.test_eigenvalue_spectrum(state_history)
        self.test_coherence_length(state_history)
        self.test_recursion_depth(state_history)
        self.test_phase_duration_ratios(psi_history)
        
        # Summary
        print("\n" + "=" * 70)
        print("TEST SUMMARY")
        print("=" * 70)
        
        supported = 0
        total = len(self.results)
        
        for test_name, result in self.results.items():
            if isinstance(result, dict):
                status = '✅' if result.get('depth_increase', result.get('progression_ordered', False)) else '⚠️'
            elif hasattr(result, 'r_squared'):
                status = '✅' if result.fit_quality in ['excellent', 'good'] else '⚠️'
            elif hasattr(result, 'growth_dominant'):
                status = '✅' if result.growth_dominant else '⚠️'
            elif hasattr(result, 'coherence_ratio'):
                status = '✅' if result.coherence_ratio > 2.0 else '⚠️'
            else:
                status = '❓'
            
            if status == '✅':
                supported += 1
            
            print(f"  {status} {test_name}")
        
        print(f"\n  Tests supporting predictions: {supported}/{total}")
        
        return self.results


# ============================================================
# Visualization for Test Results
# ============================================================
class PDETestVisualizer:
    """Visualize PDE hypothesis test results."""
    
    def __init__(self, output_dir: Path = Path("analysis/pde_tests")):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        sns.set_style("darkgrid")
    
    def plot_recovery_trajectory_fit(
        self,
        psi_history: np.ndarray,
        result: RecoveryTrajectoryResult,
        save_name: str = "recovery_trajectory_fit.png",
    ):
        """Plot Ψ evolution with fitted recovery trajectory."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        t = np.arange(len(psi_history))
        
        # Observed data
        ax.plot(t, psi_history, 'b.', alpha=0.5, markersize=4, label='Observed Ψ')
        
        # Fitted trajectory
        if result.oscillation_present:
            psi_fit = recovery_trajectory_model(
                t, result.psi_inf, result.tau, 
                result.psi_osc, result.omega, result.tau_osc
            )
        else:
            psi_fit = simple_exponential(t, result.psi_inf, result.tau)
        
        ax.plot(t, psi_fit, 'r-', linewidth=2, 
                label=f'Fitted (R²={result.r_squared:.3f})')
        
        # Equilibrium line
        ax.axhline(y=result.psi_inf, color='green', linestyle='--', 
                   alpha=0.5, label=f'Equilibrium Ψ∞={result.psi_inf:.3f}')
        
        # Phase boundaries
        for y, label in [(0.3, 'Sub-threshold/Marginal'), 
                         (0.5, 'Recursion Threshold'), 
                         (0.7, 'Recursive/Saturated')]:
            ax.axhline(y=y, color='gray', linestyle=':', alpha=0.3)
        
        ax.set_xlabel('Training Step', fontsize=12)
        ax.set_ylabel('Activation Field Ψ', fontsize=12)
        ax.set_title(f'Recovery Trajectory Test (Eq. 39)\nFit Quality: {result.fit_quality}', 
                     fontsize=14, fontweight='bold')
        ax.legend()
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved recovery trajectory plot to {self.output_dir / save_name}")
    
    def plot_all_test_results(
        self,
        psi_history: np.ndarray,
        state_history: np.ndarray,
        test_results: Dict,
    ):
        """Generate all test visualizations."""
        print(f"\nGenerating test visualizations...")
        
        # Recovery trajectory
        if 'recovery_trajectory' in test_results:
            self.plot_recovery_trajectory_fit(
                psi_history, 
                test_results['recovery_trajectory']
            )
        
        # Phase progression
        if 'phase_durations' in test_results:
            self._plot_phase_progression(psi_history, test_results['phase_durations'])
        
        # Eigenvalue spectrum
        if 'eigenvalue_spectrum' in test_results:
            self._plot_eigenvalue_analysis(state_history, test_results['eigenvalue_spectrum'])
        
        print(f"All visualizations saved to {self.output_dir}")
    
    def _plot_phase_progression(self, psi_history, phase_results):
        """Plot phase progression over time."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Timeline
        ax = axes[0]
        phases = []
        for psi in psi_history:
            if psi < 0.3:
                phases.append(0)
            elif psi < 0.5:
                phases.append(1)
            elif psi < 0.7:
                phases.append(2)
            else:
                phases.append(3)
        
        colors = ['gray', 'yellow', 'lightgreen', 'cyan']
        ax.scatter(range(len(phases)), psi_history, c=[colors[p] for p in phases], 
                   s=10, alpha=0.7)
        ax.axhline(y=0.5, color='red', linestyle='--', linewidth=2, label='Recursion Threshold')
        ax.set_xlabel('Step')
        ax.set_ylabel('Ψ')
        ax.set_title('Phase Progression')
        ax.legend()
        
        # Pie chart
        ax = axes[1]
        ratios = phase_results['phase_ratios']
        sizes = list(ratios.values())
        colors_pie = ['gray', 'yellow', 'lightgreen', 'cyan']
        
        # For tiny slices, include percentage in the label itself
        labels = []
        for k, v in ratios.items():
            name = k.replace('-', '-').title()
            if v <= 0.02:  # 2% or less - put percentage in label
                labels.append(f'{name} ({v*100:.1f}%)')
            else:
                labels.append(name)
        
        # Explode small slices
        explode = [0.12 if sizes[0] < 0.1 else 0,  # sub-threshold
                   0.18 if sizes[1] < 0.1 else 0,  # marginal
                   0,                               # recursive
                   0]                               # saturated
        
        # Custom autopct - hide for tiny slices since it's in the label
        def autopct_func(pct):
            return f'{pct:.1f}%' if pct > 2 else ''
        
        ax.pie(sizes, labels=labels, colors=colors_pie, autopct=autopct_func,
               explode=explode, pctdistance=0.6, labeldistance=1.15)
        ax.set_title('Time in Each Regime')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "phase_progression.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_eigenvalue_analysis(self, state_history, eig_results):
        """Plot eigenvalue spectrum."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        eigenvalues = [
            eig_results.growth_eigenvalue,
            eig_results.marginal_eigenvalue,
            eig_results.decay_eigenvalue,
        ]
        labels = ['λ₁ (Growth)', 'λ₂ (Marginal)', 'λ₃ (Decay)']
        colors = ['green', 'gray', 'red']
        
        ax.bar(labels, eigenvalues, color=colors, alpha=0.7)
        ax.axhline(y=1.0, color='black', linestyle='--', label='Stability (λ=1)')
        ax.set_ylabel('Eigenvalue')
        ax.set_title('Linearized Dynamics Eigenvalue Spectrum (Section 6.3)')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "eigenvalue_spectrum.png", dpi=300, bbox_inches='tight')
        plt.close()


# ============================================================
# Main Entry Point
# ============================================================
def run_pde_tests(
    log_dir: Path = Path("logs/activation_v2"),
    output_dir: Path = Path("analysis/pde_tests"),
) -> Dict:
    """Run all PDE hypothesis tests on saved training data."""
    
    # Load state history
    log_path = log_dir / "state_log.npz"
    if not log_path.exists():
        print(f"No state log found at {log_path}")
        return None
    
    data = np.load(log_path, allow_pickle=True)
    state_history = data['state_history']
    
    # Initialize test suite
    tester = ActivationPDETests(state_dim=state_history.shape[1])
    
    # Run tests
    results = tester.run_all_tests(state_history)
    
    # Generate visualizations
    visualizer = PDETestVisualizer(output_dir=output_dir)
    
    # Compute psi for visualization
    def compute_psi(state):
        norm = np.linalg.norm(state)
        return float(np.clip(2 / (1 + np.exp(-norm)) - 1, 0, 1))
    psi_history = np.array([compute_psi(s) for s in state_history])
    
    visualizer.plot_all_test_results(psi_history, state_history, results)
    
    # Save results
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    def convert_result(obj):
        if hasattr(obj, '__dict__'):
            return {k: convert_result(v) for k, v in obj.__dict__.items()}
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_result(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_result(v) for v in obj]
        return obj
    
    with open(output_dir / "pde_test_results.json", 'w') as f:
        json.dump(convert_result(results), f, indent=2)
    
    print(f"\nResults saved to {output_dir / 'pde_test_results.json'}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Activation PDE Hypothesis Tests")
    parser.add_argument('--log-dir', type=str, default='logs/activation_v2',
                       help='Directory containing training logs')
    parser.add_argument('--output-dir', type=str, default='analysis/pde_tests',
                       help='Output directory for test results')
    
    args = parser.parse_args()
    
    results = run_pde_tests(
        log_dir=Path(args.log_dir),
        output_dir=Path(args.output_dir)
    )
