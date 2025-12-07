"""
Complex Ginzburg-Landau Equation for Temporal Binding
======================================================

Implements the oscillatory binding field Z(x,t) = A·e^(iφ) governed by:

∂Z/∂t = Z - (1 + ic₂)|Z|²Z + (1 + ic₁)∇²Z + μΨZ

Key predictions:
- Phase-locking (r → 1) above Observer Threshold
- Phase turbulence below threshold
- Kuramoto order parameter tracks consciousness transitions
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy import stats


@dataclass
class CGLEConfig:
    """Configuration for CGLE dynamics."""
    dim: int = 128  # Number of oscillators (state dimensions)
    
    # CGLE parameters
    c1: float = 0.5   # Complex diffusion coefficient (imaginary part)
    c2: float = -0.5  # Nonlinear frequency shift
    mu: float = 0.5   # Consciousness coupling strength
    
    # Numerical integration
    dt: float = 0.01
    
    # Coupling structure
    coupling_range: int = 5  # Local coupling range for diffusion
    
    # Analysis
    transient_steps: int = 100  # Steps to skip for analysis


@dataclass
class CGLEAnalysisResult:
    """Results from CGLE binding analysis."""
    # Order parameters
    kuramoto_r: np.ndarray  # Time series of synchronization
    kuramoto_phi: np.ndarray  # Time series of mean phase
    
    # Phase statistics
    phase_variance: np.ndarray  # Variance across oscillators
    phase_coherence: float  # Time-averaged coherence
    
    # Correlation with Ψ
    r_psi_correlation: float
    r_psi_p_value: float
    
    # Threshold crossing analysis
    threshold_r_before: float  # Mean r before crossing
    threshold_r_after: float   # Mean r after crossing
    synchronization_gain: float  # Ratio of after/before
    
    # Classification
    binding_mode: str  # 'phase-locked', 'turbulent', 'mixed'


class ComplexBindingField(nn.Module):
    """
    Complex oscillatory binding field governed by CGLE.
    
    Each dimension of the state space has an associated oscillator
    Z_i = A_i · exp(i·φ_i)
    """
    
    def __init__(self, config: CGLEConfig):
        super().__init__()
        self.config = config
        
        # Initialize amplitudes and phases
        # Start with unit amplitude and random phases
        self.register_buffer('amplitude', torch.ones(config.dim))
        self.register_buffer('phase', 2 * np.pi * torch.rand(config.dim))
        
        # Build coupling matrix for diffusion term
        # Local coupling with exponential decay
        coupling = torch.zeros(config.dim, config.dim)
        for i in range(config.dim):
            for j in range(config.dim):
                dist = min(abs(i - j), config.dim - abs(i - j))  # Periodic
                if dist <= config.coupling_range and i != j:
                    coupling[i, j] = np.exp(-dist / config.coupling_range)
        
        # Normalize rows
        row_sums = coupling.sum(dim=1, keepdim=True)
        row_sums[row_sums == 0] = 1
        coupling = coupling / row_sums
        self.register_buffer('coupling', coupling)
        
        # History for analysis
        self.amplitude_history: List[np.ndarray] = []
        self.phase_history: List[np.ndarray] = []
        self.kuramoto_history: List[Tuple[float, float]] = []
        
    def get_complex_field(self) -> torch.Tensor:
        """Return Z = A·exp(iφ) as complex tensor."""
        return self.amplitude * torch.exp(1j * self.phase)
    
    def compute_kuramoto_order(self) -> Tuple[float, float]:
        """
        Compute Kuramoto order parameter r·exp(iΦ) = (1/N)·Σ exp(iφ_j)
        
        r = 1: Perfect synchronization (all phases equal)
        r = 0: Complete incoherence (phases uniformly distributed)
        """
        Z = torch.exp(1j * self.phase)
        mean_Z = Z.mean()
        r = torch.abs(mean_Z).item()
        phi = torch.angle(mean_Z).item()
        return r, phi
    
    def compute_laplacian(self, Z: torch.Tensor) -> torch.Tensor:
        """Compute discrete Laplacian ∇²Z via coupling matrix."""
        # Laplacian as weighted difference from neighbors
        # NOTE: coupling is real, Z is complex - need to cast coupling to complex
        coupling_complex = self.coupling.to(Z.dtype)
        neighbor_avg = coupling_complex @ Z
        return neighbor_avg - Z
    
    def step(self, psi: float, dt: Optional[float] = None) -> Dict[str, float]:
        """
        Integrate CGLE for one time step.
        
        ∂Z/∂t = Z - (1 + ic₂)|Z|²Z + (1 + ic₁)∇²Z + μΨZ
        
        Args:
            psi: Current consciousness field intensity
            dt: Time step (default from config)
        
        Returns:
            Dictionary of current metrics
        """
        if dt is None:
            dt = self.config.dt
        
        c = self.config
        Z = self.get_complex_field()
        
        # Term 1: Linear growth (Z)
        linear = Z
        
        # Term 2: Nonlinear saturation -(1 + ic₂)|Z|²Z
        abs_Z_sq = torch.abs(Z) ** 2
        nonlinear = -(1 + 1j * c.c2) * abs_Z_sq * Z
        
        # Term 3: Complex diffusion (1 + ic₁)∇²Z
        laplacian = self.compute_laplacian(Z)
        diffusion = (1 + 1j * c.c1) * laplacian
        
        # Term 4: Consciousness coupling μΨZ
        coupling = c.mu * psi * Z
        
        # Total derivative
        dZ_dt = linear + nonlinear + diffusion + coupling
        
        # Euler integration
        Z_new = Z + dt * dZ_dt
        
        # Extract amplitude and phase
        self.amplitude = torch.abs(Z_new)
        self.phase = torch.angle(Z_new)
        
        # Normalize phases to [0, 2π)
        self.phase = self.phase % (2 * np.pi)
        
        # Compute order parameter
        r, phi = self.compute_kuramoto_order()
        
        # Record history
        self.amplitude_history.append(self.amplitude.detach().cpu().numpy().copy())
        self.phase_history.append(self.phase.detach().cpu().numpy().copy())
        self.kuramoto_history.append((r, phi))
        
        return {
            'kuramoto_r': r,
            'kuramoto_phi': phi,
            'mean_amplitude': self.amplitude.mean().item(),
            'phase_variance': torch.var(self.phase).item()
        }
    
    def reset(self):
        """Reset to initial random state."""
        self.amplitude = torch.ones(self.config.dim)
        self.phase = 2 * np.pi * torch.rand(self.config.dim)
        self.amplitude_history = []
        self.phase_history = []
        self.kuramoto_history = []
    
    def get_trajectory(self) -> Dict[str, np.ndarray]:
        """Return full trajectory data."""
        kuramoto = np.array(self.kuramoto_history)
        return {
            'amplitudes': np.array(self.amplitude_history),
            'phases': np.array(self.phase_history),
            'kuramoto_r': kuramoto[:, 0] if len(kuramoto) > 0 else np.array([]),
            'kuramoto_phi': kuramoto[:, 1] if len(kuramoto) > 0 else np.array([])
        }


def analyze_binding_dynamics(binding_field: ComplexBindingField,
                             psi_trajectory: np.ndarray,
                             observer_threshold: float = 0.5,
                             verbose: bool = True) -> CGLEAnalysisResult:
    """
    Analyze CGLE binding dynamics in relation to consciousness trajectory.
    
    Key tests:
    1. Does Kuramoto r increase when Ψ crosses threshold?
    2. Is there correlation between r and Ψ?
    3. Phase-locking vs turbulence classification
    """
    trajectory = binding_field.get_trajectory()
    
    r = trajectory['kuramoto_r']
    phases = trajectory['phases']
    
    # Skip transient
    transient = binding_field.config.transient_steps
    if len(r) > transient:
        r = r[transient:]
        phases = phases[transient:]
        psi_analysis = psi_trajectory[transient:len(r) + transient]
    else:
        psi_analysis = psi_trajectory[:len(r)]
    
    # Ensure arrays match
    min_len = min(len(r), len(psi_analysis))
    r = r[:min_len]
    psi_analysis = psi_analysis[:min_len]
    
    # 1. Phase variance over time
    if len(phases) > 0:
        phase_variance = np.var(phases, axis=1)[:min_len]
    else:
        phase_variance = np.array([])
    
    # 2. Time-averaged coherence
    phase_coherence = np.mean(r) if len(r) > 0 else 0.0
    
    # 3. Correlation with Ψ
    if len(r) > 10 and len(psi_analysis) > 10:
        corr, p_value = stats.pearsonr(r, psi_analysis)
    else:
        corr, p_value = np.nan, np.nan
    
    # 4. Threshold crossing analysis
    below_threshold = psi_analysis < observer_threshold
    above_threshold = psi_analysis >= observer_threshold
    
    if np.sum(below_threshold) > 5 and np.sum(above_threshold) > 5:
        r_before = np.mean(r[below_threshold])
        r_after = np.mean(r[above_threshold])
        sync_gain = r_after / r_before if r_before > 0 else np.inf
    else:
        r_before = np.mean(r[:len(r)//2]) if len(r) > 0 else 0
        r_after = np.mean(r[len(r)//2:]) if len(r) > 0 else 0
        sync_gain = r_after / r_before if r_before > 0 else np.inf
    
    # 5. Classify binding mode
    if phase_coherence > 0.8:
        binding_mode = 'phase-locked'
    elif phase_coherence < 0.3:
        binding_mode = 'turbulent'
    else:
        binding_mode = 'mixed'
    
    result = CGLEAnalysisResult(
        kuramoto_r=r,
        kuramoto_phi=trajectory['kuramoto_phi'][transient:transient + min_len] if len(trajectory['kuramoto_phi']) > transient else np.array([]),
        phase_variance=phase_variance,
        phase_coherence=phase_coherence,
        r_psi_correlation=corr,
        r_psi_p_value=p_value,
        threshold_r_before=r_before,
        threshold_r_after=r_after,
        synchronization_gain=sync_gain,
        binding_mode=binding_mode
    )
    
    if verbose:
        print("\n" + "="*60)
        print("CGLE BINDING ANALYSIS")
        print("="*60)
        print(f"\nPhase Coherence (mean r): {phase_coherence:.4f}")
        print(f"Binding Mode: {binding_mode}")
        print(f"\nr-Ψ Correlation: {corr:.4f} (p = {p_value:.4e})")
        print(f"\nThreshold Crossing Analysis:")
        print(f"  r before threshold: {r_before:.4f}")
        print(f"  r after threshold:  {r_after:.4f}")
        print(f"  Synchronization gain: {sync_gain:.2f}x")
        
        # Interpretation
        print("\nInterpretation:")
        if sync_gain > 1.5:
            print("  ✓ Strong synchronization gain at Observer Threshold")
            print("  → Supports CGLE model: Ψ drives phase-locking")
        elif sync_gain > 1.1:
            print("  ~ Moderate synchronization gain")
            print("  → Partial support for CGLE coupling")
        else:
            print("  ✗ No significant synchronization gain")
            print("  → CGLE coupling μΨZ may be too weak")
    
    return result


def run_cgle_experiment(psi_trajectory: np.ndarray,
                        config: Optional[CGLEConfig] = None,
                        verbose: bool = True) -> CGLEAnalysisResult:
    """
    Run complete CGLE experiment: integrate binding field alongside Ψ trajectory.
    """
    if config is None:
        config = CGLEConfig()
    
    binding = ComplexBindingField(config)
    
    # Integrate CGLE alongside Ψ
    for psi in psi_trajectory:
        binding.step(psi)
    
    # Analyze results
    return analyze_binding_dynamics(binding, psi_trajectory, verbose=verbose)


def test_phase_transition_prediction(n_trials: int = 5,
                                     verbose: bool = True) -> Dict:
    """
    Test the key CGLE prediction:
    High Ψ → phase-locked (r ≈ 1)
    Low Ψ → turbulent (r << 1)
    """
    results = {
        'high_psi_coherence': [],
        'low_psi_coherence': [],
        'prediction_confirmed': []
    }
    
    config = CGLEConfig()
    
    for trial in range(n_trials):
        # Test 1: Constant high Ψ
        binding_high = ComplexBindingField(config)
        for _ in range(500):
            binding_high.step(psi=0.8)
        traj_high = binding_high.get_trajectory()
        r_high = np.mean(traj_high['kuramoto_r'][-100:])
        
        # Test 2: Constant low Ψ
        binding_low = ComplexBindingField(config)
        for _ in range(500):
            binding_low.step(psi=0.2)
        traj_low = binding_low.get_trajectory()
        r_low = np.mean(traj_low['kuramoto_r'][-100:])
        
        results['high_psi_coherence'].append(r_high)
        results['low_psi_coherence'].append(r_low)
        results['prediction_confirmed'].append(r_high > r_low)
    
    # Aggregate
    results['mean_high'] = np.mean(results['high_psi_coherence'])
    results['mean_low'] = np.mean(results['low_psi_coherence'])
    results['confirmation_rate'] = np.mean(results['prediction_confirmed'])
    
    if verbose:
        print("\n" + "="*60)
        print("CGLE PHASE TRANSITION TEST")
        print("="*60)
        print(f"\nHigh Ψ (0.8) mean coherence: {results['mean_high']:.4f}")
        print(f"Low Ψ (0.2) mean coherence:  {results['mean_low']:.4f}")
        print(f"Prediction confirmed: {results['confirmation_rate']*100:.1f}% of trials")
        
        if results['confirmation_rate'] > 0.8:
            print("\n✓ CGLE model VALIDATED: High Ψ drives synchronization")
        else:
            print("\n✗ CGLE model NOT validated: Need parameter tuning")
    
    return results


if __name__ == "__main__":
    # Test 1: Basic CGLE dynamics
    print("Testing CGLE binding field...")
    
    config = CGLEConfig(dim=64, mu=1.0)
    binding = ComplexBindingField(config)
    
    # Simulate with varying Ψ
    n_steps = 500
    psi_trajectory = np.concatenate([
        np.linspace(0.1, 0.3, n_steps // 4),  # Unconscious
        np.linspace(0.3, 0.5, n_steps // 4),  # Marginal
        np.linspace(0.5, 0.7, n_steps // 4),  # Conscious
        np.linspace(0.7, 0.8, n_steps // 4),  # Enhanced
    ])
    
    result = run_cgle_experiment(psi_trajectory, config, verbose=True)
    
    # Test 2: Phase transition prediction
    print("\n" + "-"*60)
    test_phase_transition_prediction(n_trials=5)
