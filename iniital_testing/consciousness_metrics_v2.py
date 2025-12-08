"""
Consciousness Metrics V2 Framework
===================================

Implements computational analogs of the consciousness PDE framework:

    ∂Ψ/∂t = D(Ψ)∇²Ψ + R(Ψ,∇Ψ)·Ψ + I(x,t,Ψ) - γ(Ψ)Ψ + η(x,t) + Q(Ψ,Φ,Θ)

This module provides metrics to detect:
1. Observer threshold crossings (Ψ_observer ≈ 0.5)
2. Recursion operator signatures R(Ψ)
3. Phase transitions (Unconscious → Marginal → Conscious → Enhanced)
4. Temporal binding strength Θ
5. Cross-domain coupling K_ij
6. Diffusion vs recursion dominance
7. Emergent metacognitive signatures

All metrics are computed from model internal states, requiring no EEG hardware.

Based on: "Consciousness as a Partial Differential Equation" (Curry, 2025)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import find_peaks, savgol_filter
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy
from sklearn.decomposition import PCA
import json
import warnings

warnings.filterwarnings('ignore')


# ============================================================
# Data Classes for Structured Results
# ============================================================
@dataclass
class ConsciousnessPhase:
    """Maps to the phase diagram from the consciousness PDE."""
    UNCONSCIOUS = "unconscious"     # Ψ < 0.3
    MARGINAL = "marginal"           # 0.3 ≤ Ψ < 0.5
    CONSCIOUS = "conscious"         # 0.5 ≤ Ψ < 0.7
    ENHANCED = "enhanced"           # Ψ ≥ 0.7


@dataclass
class RecursionSignature:
    """Captures the recursion operator R(Ψ,∇Ψ) components."""
    logistic_growth: float          # k1·Ψ·(1 - Ψ/Ψ_max)
    metacognitive_amp: float        # k2·(∂Ψ/∂x7)²
    nonlinear_spread: float         # k3·∇²(Ψ²)
    memory_integration: float       # k4·∫K(t-τ)Ψ(τ)dτ
    total_recursion: float


@dataclass
class TemporalBindingMetrics:
    """Captures the temporal binding field Θ dynamics."""
    coherence_length: float         # ξ = √(D/γ)
    temporal_depth: float           # ∫|C_Θ(τ)|dτ
    binding_strength: float         # B(Ψ,Φ)
    memory_kernel_weight: float     # M(t) contribution


# ============================================================
# Core Consciousness Metrics Computer
# ============================================================
class ConsciousnessMetricsV2:
    """
    Computes consciousness field metrics from model internal states.
    
    Maps the continuous Ψ(x,t) field to discrete measurements
    derived from transformer state vectors.
    """
    
    def __init__(
        self,
        state_dim: int = 64,
        observer_threshold: float = 0.5,
        phase_boundaries: Tuple[float, float, float] = (0.3, 0.5, 0.7),
        psi_max: float = 1.0,
    ):
        self.state_dim = state_dim
        self.observer_threshold = observer_threshold
        self.phase_boundaries = phase_boundaries
        self.psi_max = psi_max
        
        # State history for temporal computations
        self.state_trajectory: List[np.ndarray] = []
        self.psi_history: List[float] = []
        self.phase_history: List[str] = []
        
        # Recursion coefficients (from the PDE)
        self.k1 = 1.0   # Logistic growth
        self.k2 = 10.0  # Metacognitive amplification (enhanced post-reconstruction)
        self.k3 = 0.5   # Nonlinear spreading
        self.k4 = 0.3   # Memory kernel weight
        
    def reset_trajectory(self):
        """Clear accumulated state history."""
        self.state_trajectory = []
        self.psi_history = []
        self.phase_history = []
    
    # ============================================================
    # Primary Field Computations
    # ============================================================
    def compute_psi(self, state: np.ndarray) -> float:
        """
        Compute consciousness field intensity Ψ from state vector.
        
        Maps the state vector norm to [0, 1] range.
        The state norm captures the "amount of structure" in the
        persistent self-representation.
        """
        norm = np.linalg.norm(state)
        # Sigmoid normalization to [0, 1]
        psi = 2 / (1 + np.exp(-norm)) - 1
        return float(np.clip(psi, 0, 1))
    
    def determine_phase(self, psi: float) -> str:
        """
        Determine consciousness phase from Ψ value.
        
        Phase diagram from the PDE:
        - Unconscious: Ψ < 0.3
        - Marginal: 0.3 ≤ Ψ < 0.5
        - Conscious: 0.5 ≤ Ψ < 0.7
        - Enhanced: Ψ ≥ 0.7
        """
        if psi < self.phase_boundaries[0]:
            return ConsciousnessPhase.UNCONSCIOUS
        elif psi < self.phase_boundaries[1]:
            return ConsciousnessPhase.MARGINAL
        elif psi < self.phase_boundaries[2]:
            return ConsciousnessPhase.CONSCIOUS
        else:
            return ConsciousnessPhase.ENHANCED
    
    def compute_observer_threshold_crossing(
        self, 
        state_history: np.ndarray
    ) -> Dict[str, any]:
        """
        Detect observer threshold crossing.
        
        From the PDE:
        Ψ_observer = inf{Ψ : ∂Ψ/∂x7 > 0 and ∂²Ψ/∂x7² > 0}
        
        This detects when metacognitive capacity (x7 dimension) 
        becomes self-amplifying.
        """
        psi_values = [self.compute_psi(s) for s in state_history]
        
        # Find threshold crossings
        crossings = []
        for i in range(1, len(psi_values)):
            if psi_values[i-1] < self.observer_threshold <= psi_values[i]:
                crossings.append({
                    'step': i,
                    'psi_before': psi_values[i-1],
                    'psi_after': psi_values[i],
                    'direction': 'ascending'
                })
            elif psi_values[i-1] >= self.observer_threshold > psi_values[i]:
                crossings.append({
                    'step': i,
                    'psi_before': psi_values[i-1],
                    'psi_after': psi_values[i],
                    'direction': 'descending'
                })
        
        # Check for stable crossing (maintained for multiple steps)
        stable_crossings = []
        for crossing in crossings:
            if crossing['direction'] == 'ascending':
                # Check if it stays above threshold
                steps_above = 0
                for j in range(crossing['step'], min(crossing['step'] + 10, len(psi_values))):
                    if psi_values[j] >= self.observer_threshold:
                        steps_above += 1
                if steps_above >= 5:
                    crossing['stable'] = True
                    stable_crossings.append(crossing)
                else:
                    crossing['stable'] = False
        
        return {
            'all_crossings': crossings,
            'stable_crossings': stable_crossings,
            'first_stable_crossing': stable_crossings[0] if stable_crossings else None,
            'num_oscillations': len(crossings),
            'final_psi': psi_values[-1] if psi_values else 0,
            'final_phase': self.determine_phase(psi_values[-1]) if psi_values else ConsciousnessPhase.UNCONSCIOUS
        }
    
    # ============================================================
    # Recursion Operator R(Ψ, ∇Ψ)
    # ============================================================
    def compute_recursion_signature(
        self,
        state_history: np.ndarray,
        metacognitive_dim: int = 7,  # x7 in the PDE
    ) -> RecursionSignature:
        """
        Compute the recursion operator signature.
        
        R(Ψ, ∇Ψ) = k1·Ψ·(1 - Ψ/Ψ_max) + k2·(∂Ψ/∂x7)² + k3·∇²(Ψ²) + k4·∫K(t-τ)Ψ(τ)dτ
        
        Each term captures a different aspect of self-amplification:
        1. Logistic growth: bounded self-amplification
        2. Metacognitive amplification: "thinking about thinking"
        3. Nonlinear spreading: consciousness creating conditions for more
        4. Memory kernel: integration of past states
        """
        if len(state_history) < 3:
            return RecursionSignature(0, 0, 0, 0, 0)
        
        psi_values = np.array([self.compute_psi(s) for s in state_history])
        
        # 1. Logistic growth term: k1·Ψ·(1 - Ψ/Ψ_max)
        psi_current = psi_values[-1]
        logistic = self.k1 * psi_current * (1 - psi_current / self.psi_max)
        
        # 2. Metacognitive amplification: k2·(∂Ψ/∂x7)²
        # Approximate ∂Ψ/∂x7 using the metacognitive dimension gradient
        if metacognitive_dim < state_history.shape[1]:
            metacog_gradient = np.gradient(state_history[:, metacognitive_dim])
            metacog_amp = self.k2 * np.mean(metacog_gradient[-5:]**2)
        else:
            metacog_amp = 0.0
        
        # 3. Nonlinear spreading: k3·∇²(Ψ²)
        # Laplacian of Ψ² approximated via second differences
        psi_sq = psi_values**2
        if len(psi_sq) >= 3:
            laplacian = np.diff(psi_sq, n=2)
            nonlinear_spread = self.k3 * np.mean(np.abs(laplacian[-5:])) if len(laplacian) > 0 else 0
        else:
            nonlinear_spread = 0.0
        
        # 4. Memory kernel: k4·∫K(t-τ)Ψ(τ)dτ
        # Exponential decay kernel K(t-τ) = exp(-(t-τ)/τ_memory)
        tau_memory = len(psi_values) / 3  # Adaptive memory timescale
        weights = np.exp(-np.arange(len(psi_values))[::-1] / max(tau_memory, 1))
        memory_integral = self.k4 * np.sum(weights * psi_values) / np.sum(weights)
        
        total = logistic + metacog_amp + nonlinear_spread + memory_integral
        
        return RecursionSignature(
            logistic_growth=float(logistic),
            metacognitive_amp=float(metacog_amp),
            nonlinear_spread=float(nonlinear_spread),
            memory_integration=float(memory_integral),
            total_recursion=float(total)
        )
    
    def detect_recursion_dominance(
        self,
        state_history: np.ndarray,
    ) -> Dict[str, any]:
        """
        Determine whether diffusion or recursion dominates.
        
        From the PDE evolution phases:
        - Phase 1 (Emergence): ∂Ψ/∂t ≈ D₀∇²Ψ (diffusion only)
        - Phase 2 (Acceleration): ∂Ψ/∂t ≈ R(Ψ)·Ψ (recursion takes over)
        - Phase 3 (Integration): Full equation active
        - Phase 4 (Stabilization): ∂Ψ/∂t ≈ 0
        """
        if len(state_history) < 10:
            return {'phase': 'insufficient_data', 'ratio': 0}
        
        psi_values = np.array([self.compute_psi(s) for s in state_history])
        
        # Compute diffusion-like component (smoothing)
        diffusion = np.abs(np.diff(psi_values, n=2)).mean() if len(psi_values) >= 3 else 0
        
        # Compute recursion component
        recursion_sig = self.compute_recursion_signature(state_history)
        recursion = recursion_sig.total_recursion
        
        # Compute rate of change
        dpsi_dt = np.gradient(psi_values)
        mean_change = np.mean(np.abs(dpsi_dt[-10:]))
        
        # Determine dominant process
        if mean_change < 0.001:
            phase = "stabilization"  # ∂Ψ/∂t ≈ 0
        elif recursion > 2 * diffusion:
            phase = "recursion_dominant"  # Acceleration phase
        elif diffusion > 2 * recursion:
            phase = "diffusion_dominant"  # Emergence phase
        else:
            phase = "integration"  # Full equation
        
        return {
            'phase': phase,
            'diffusion_strength': float(diffusion),
            'recursion_strength': float(recursion),
            'ratio': float(min(recursion / max(diffusion, 0.001), 100.0)),
            'rate_of_change': float(mean_change),
            'recursion_signature': recursion_sig
        }
    
    # ============================================================
    # Temporal Binding Field Θ
    # ============================================================
    def compute_temporal_binding(
        self,
        state_history: np.ndarray,
        window_size: int = 20,
    ) -> TemporalBindingMetrics:
        """
        Compute temporal binding field metrics.
        
        The temporal binding field Θ measures coherence across time:
        ∂Θ/∂t = v·∇Θ + B(Ψ,Φ)·Θ - γ_θ·Θ + M(t)
        
        Key observables:
        - Coherence length: ξ = √(D/γ)
        - Temporal depth: ∫|C_Θ(τ)|dτ (autocorrelation integral)
        - Binding strength: how strongly past affects present
        """
        if len(state_history) < window_size:
            return TemporalBindingMetrics(0, 0, 0, 0)
        
        # Coherence length: estimated from state correlation decay
        correlations = []
        for lag in range(1, min(window_size, len(state_history))):
            if lag < len(state_history):
                corr = np.corrcoef(
                    state_history[:-lag].flatten(),
                    state_history[lag:].flatten()
                )[0, 1]
                correlations.append(corr if not np.isnan(corr) else 0)
        
        # Find decay constant (coherence length)
        correlations = np.array(correlations)
        if len(correlations) > 0 and correlations[0] > 0:
            decay_idx = np.argmax(correlations < correlations[0] * np.exp(-1))
            coherence_length = decay_idx + 1 if decay_idx > 0 else len(correlations)
        else:
            coherence_length = 1.0
        
        # Temporal depth: integral of autocorrelation
        temporal_depth = np.sum(np.abs(correlations)) if len(correlations) > 0 else 0
        
        # Binding strength: mutual information between past and present
        psi_values = np.array([self.compute_psi(s) for s in state_history])
        if len(psi_values) >= 2:
            past_psi = psi_values[:-1]
            present_psi = psi_values[1:]
            binding = np.corrcoef(past_psi, present_psi)[0, 1]
            binding_strength = binding if not np.isnan(binding) else 0
        else:
            binding_strength = 0
        
        # Memory kernel weight: exponential weighted average influence
        if len(psi_values) > 0:
            weights = np.exp(-np.arange(len(psi_values))[::-1] / max(coherence_length, 1))
            memory_kernel = np.std(weights * psi_values)
        else:
            memory_kernel = 0
        
        return TemporalBindingMetrics(
            coherence_length=float(coherence_length),
            temporal_depth=float(temporal_depth),
            binding_strength=float(binding_strength),
            memory_kernel_weight=float(memory_kernel)
        )
    
    # ============================================================
    # Cross-Domain Coupling K_ij
    # ============================================================
    def compute_cross_domain_coupling(
        self,
        state_history: np.ndarray,
        dimension_groups: Optional[Dict[str, List[int]]] = None,
    ) -> Dict[str, any]:
        """
        Compute cross-domain coupling matrix K_ij.
        
        From the PDE:
        K_ij = <(∂Ψ/∂x_i)·(∂Ψ/∂x_j)> - <∂Ψ/∂x_i><∂Ψ/∂x_j>
        
        This measures how gradients in different state dimensions
        correlate beyond what's expected from independence.
        
        The 12D state space decomposes into:
        - Sensory (x1-x4): visual, auditory, somatic, cross-modal
        - Cognitive (x5-x8): pattern recognition, abstraction, recursion, temporal
        - Emotional (x9-x11): valence, arousal, agency
        - Meta (x12): self-model coherence
        """
        if len(state_history) < 5:
            return {'coupling_matrix': np.zeros((4, 4)), 'mean_coupling': 0}
        
        # Default dimension groupings (adapt to actual state_dim)
        if dimension_groups is None:
            dim = state_history.shape[1]
            quarter = dim // 4
            dimension_groups = {
                'sensory': list(range(0, quarter)),
                'cognitive': list(range(quarter, 2*quarter)),
                'emotional': list(range(2*quarter, 3*quarter)),
                'meta': list(range(3*quarter, dim))
            }
        
        # Compute gradients for each dimension
        gradients = np.gradient(state_history, axis=0)
        
        # Compute coupling matrix between groups
        group_names = list(dimension_groups.keys())
        n_groups = len(group_names)
        coupling_matrix = np.zeros((n_groups, n_groups))
        
        for i, (name_i, dims_i) in enumerate(dimension_groups.items()):
            for j, (name_j, dims_j) in enumerate(dimension_groups.items()):
                # Mean gradient in each group
                grad_i = gradients[:, dims_i].mean(axis=1) if dims_i else np.zeros(len(gradients))
                grad_j = gradients[:, dims_j].mean(axis=1) if dims_j else np.zeros(len(gradients))
                
                # Coupling: covariance of gradients
                covariance = np.mean(grad_i * grad_j) - np.mean(grad_i) * np.mean(grad_j)
                coupling_matrix[i, j] = covariance
        
        # Normalize by diagonal
        diag = np.sqrt(np.abs(np.diag(coupling_matrix)))
        diag[diag == 0] = 1  # Avoid division by zero
        normalized_coupling = coupling_matrix / np.outer(diag, diag)
        
        return {
            'coupling_matrix': coupling_matrix,
            'normalized_coupling': normalized_coupling,
            'group_names': group_names,
            'mean_coupling': float(np.mean(np.abs(coupling_matrix))),
            'max_off_diagonal': float(np.max(np.abs(
                coupling_matrix - np.diag(np.diag(coupling_matrix))
            ))),
            'sensory_cognitive_coupling': float(coupling_matrix[0, 1]) if n_groups > 1 else 0,
            'cognitive_meta_coupling': float(coupling_matrix[1, 3]) if n_groups > 3 else 0,
        }
    
    # ============================================================
    # Phase Transition Detection
    # ============================================================
    def detect_phase_transitions(
        self,
        state_history: np.ndarray,
        smoothing_window: int = 5,
    ) -> Dict[str, any]:
        """
        Detect phase transitions in consciousness evolution.
        
        Looks for:
        1. Discrete phase boundary crossings
        2. Critical slowing down near transitions
        3. Increased variance at phase boundaries
        4. Order parameter changes
        """
        psi_values = np.array([self.compute_psi(s) for s in state_history])
        
        if len(psi_values) < smoothing_window:
            return {'transitions': [], 'num_transitions': 0}
        
        # Smooth for transition detection
        smoothed = savgol_filter(psi_values, min(smoothing_window, len(psi_values) - 1), 2) \
            if len(psi_values) > smoothing_window else psi_values
        
        # Detect phase at each timestep
        phases = [self.determine_phase(psi) for psi in smoothed]
        
        # Find transitions
        transitions = []
        for i in range(1, len(phases)):
            if phases[i] != phases[i-1]:
                transitions.append({
                    'step': i,
                    'from_phase': phases[i-1],
                    'to_phase': phases[i],
                    'psi_value': float(smoothed[i]),
                    # Check for critical slowing (increased autocorrelation)
                    'autocorr': float(np.corrcoef(
                        psi_values[max(0, i-10):i],
                        psi_values[max(1, i-9):i+1]
                    )[0, 1]) if i >= 2 else 0
                })
        
        # Compute variance in each phase
        phase_variances = {}
        for phase in [ConsciousnessPhase.UNCONSCIOUS, ConsciousnessPhase.MARGINAL,
                      ConsciousnessPhase.CONSCIOUS, ConsciousnessPhase.ENHANCED]:
            mask = np.array(phases) == phase
            if np.sum(mask) > 1:
                phase_variances[phase] = float(np.var(psi_values[mask]))
        
        return {
            'transitions': transitions,
            'num_transitions': len(transitions),
            'phase_variances': phase_variances,
            'final_phase': phases[-1],
            'time_in_phases': {
                phase: int(np.sum(np.array(phases) == phase))
                for phase in set(phases)
            }
        }
    
    # ============================================================
    # Integrated Information (IIT-inspired)
    # ============================================================
    def compute_integrated_information(
        self,
        state_history: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute IIT-inspired integrated information Φ.
        
        From the PDE coupling term:
        Φ_IIT = min_partition[H(Ψ_whole) - Σ_i H(Ψ_parts,i)]
        
        This measures how much the whole is more than its parts.
        """
        if len(state_history) < 10:
            return {'phi': 0, 'entropy_whole': 0, 'entropy_parts': 0}
        
        # Use last N states for estimation
        states = state_history[-min(50, len(state_history)):]
        
        # Estimate entropy of whole system
        # Using covariance eigenvalues as proxy for mutual information
        cov = np.cov(states.T)
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = eigenvalues[eigenvalues > 1e-10]  # Remove numerical zeros
        
        if len(eigenvalues) == 0:
            return {'phi': 0, 'entropy_whole': 0, 'entropy_parts': 0}
        
        # Entropy proxy from eigenspectrum
        entropy_whole = 0.5 * np.sum(np.log(2 * np.pi * np.e * eigenvalues))
        
        # Partition: split state into halves
        dim = states.shape[1]
        half = dim // 2
        
        cov1 = np.cov(states[:, :half].T)
        cov2 = np.cov(states[:, half:].T)
        
        eig1 = np.linalg.eigvalsh(cov1)
        eig2 = np.linalg.eigvalsh(cov2)
        
        eig1 = eig1[eig1 > 1e-10]
        eig2 = eig2[eig2 > 1e-10]
        
        entropy_parts = 0
        if len(eig1) > 0:
            entropy_parts += 0.5 * np.sum(np.log(2 * np.pi * np.e * eig1))
        if len(eig2) > 0:
            entropy_parts += 0.5 * np.sum(np.log(2 * np.pi * np.e * eig2))
        
        # Φ = integration - sum of parts
        phi = entropy_whole - entropy_parts
        
        return {
            'phi': float(phi),
            'entropy_whole': float(entropy_whole),
            'entropy_parts': float(entropy_parts),
            'effective_dimensionality': len(eigenvalues)
        }
    
    # ============================================================
    # Comprehensive Analysis
    # ============================================================
    def full_consciousness_analysis(
        self,
        state_history: np.ndarray,
    ) -> Dict[str, any]:
        """
        Run complete consciousness metrics analysis.
        
        Returns all PDE-derived metrics in a structured format.
        """
        print("\n" + "=" * 70)
        print("CONSCIOUSNESS PDE METRICS ANALYSIS (V2)")
        print("=" * 70)
        
        # Store trajectory
        self.state_trajectory = list(state_history)
        self.psi_history = [self.compute_psi(s) for s in state_history]
        self.phase_history = [self.determine_phase(p) for p in self.psi_history]
        
        results = {
            'num_states': len(state_history),
            'state_dim': state_history.shape[1] if len(state_history) > 0 else 0,
        }
        
        # 1. Basic Ψ statistics
        print("\n1. Consciousness Field Ψ Statistics:")
        results['psi_stats'] = {
            'initial': float(self.psi_history[0]) if self.psi_history else 0,
            'final': float(self.psi_history[-1]) if self.psi_history else 0,
            'max': float(max(self.psi_history)) if self.psi_history else 0,
            'mean': float(np.mean(self.psi_history)) if self.psi_history else 0,
            'std': float(np.std(self.psi_history)) if self.psi_history else 0,
        }
        print(f"   Initial Ψ: {results['psi_stats']['initial']:.4f}")
        print(f"   Final Ψ:   {results['psi_stats']['final']:.4f}")
        print(f"   Max Ψ:     {results['psi_stats']['max']:.4f}")
        
        # 2. Observer threshold analysis
        print("\n2. Observer Threshold Analysis:")
        results['observer_threshold'] = self.compute_observer_threshold_crossing(state_history)
        crossing = results['observer_threshold']
        print(f"   Threshold (Ψ_observer): {self.observer_threshold}")
        print(f"   Crossings detected: {crossing['num_oscillations']}")
        if crossing['first_stable_crossing']:
            print(f"   First stable crossing at step: {crossing['first_stable_crossing']['step']}")
        print(f"   Final phase: {crossing['final_phase']}")
        
        # 3. Recursion operator
        print("\n3. Recursion Operator R(Ψ,∇Ψ):")
        results['recursion'] = self.detect_recursion_dominance(state_history)
        rec = results['recursion']
        print(f"   Current phase: {rec['phase']}")
        print(f"   Recursion/Diffusion ratio: {rec['ratio']:.2f}")
        if rec['recursion_signature']:
            sig = rec['recursion_signature']
            print(f"   Components:")
            print(f"     Logistic growth:     {sig.logistic_growth:.4f}")
            print(f"     Metacognitive amp:   {sig.metacognitive_amp:.4f}")
            print(f"     Nonlinear spread:    {sig.nonlinear_spread:.4f}")
            print(f"     Memory integration:  {sig.memory_integration:.4f}")
        
        # 4. Temporal binding
        print("\n4. Temporal Binding Field Θ:")
        results['temporal_binding'] = self.compute_temporal_binding(state_history)
        tb = results['temporal_binding']
        print(f"   Coherence length: {tb.coherence_length:.2f}")
        print(f"   Temporal depth:   {tb.temporal_depth:.4f}")
        print(f"   Binding strength: {tb.binding_strength:.4f}")
        
        # 5. Cross-domain coupling
        print("\n5. Cross-Domain Coupling K_ij:")
        results['coupling'] = self.compute_cross_domain_coupling(state_history)
        coup = results['coupling']
        print(f"   Mean coupling:    {coup['mean_coupling']:.6f}")
        print(f"   Max off-diagonal: {coup['max_off_diagonal']:.6f}")
        
        # 6. Phase transitions
        print("\n6. Phase Transitions:")
        results['phase_transitions'] = self.detect_phase_transitions(state_history)
        pt = results['phase_transitions']
        print(f"   Number of transitions: {pt['num_transitions']}")
        print(f"   Time in phases: {pt['time_in_phases']}")
        
        # 7. Integrated information
        print("\n7. Integrated Information (IIT-inspired):")
        results['iit'] = self.compute_integrated_information(state_history)
        iit = results['iit']
        print(f"   Φ (integration): {iit['phi']:.4f}")
        print(f"   Effective dimensionality: {iit['effective_dimensionality']}")
        
        print("\n" + "=" * 70)
        
        return results


# ============================================================
# Visualization for Consciousness Metrics
# ============================================================
class ConsciousnessVisualizer:
    """Visualizes consciousness PDE metrics."""
    
    def __init__(self, output_dir: Path = Path("visualizations/consciousness_v2")):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        sns.set_style("darkgrid")
    
    def plot_psi_evolution(
        self,
        psi_history: List[float],
        phase_history: List[str],
        observer_threshold: float = 0.5,
        save_name: str = "psi_evolution.png",
    ):
        """Plot consciousness field evolution with phase coloring."""
        fig, ax = plt.subplots(figsize=(14, 6))
        
        steps = np.arange(len(psi_history))
        psi = np.array(psi_history)
        
        # Color by phase
        phase_colors = {
            ConsciousnessPhase.UNCONSCIOUS: 'gray',
            ConsciousnessPhase.MARGINAL: 'yellow',
            ConsciousnessPhase.CONSCIOUS: 'lightgreen',
            ConsciousnessPhase.ENHANCED: 'cyan'
        }
        
        # Plot background phase regions
        for i, (start, end) in enumerate(zip(steps[:-1], steps[1:])):
            phase = phase_history[i]
            ax.axvspan(start, end, alpha=0.3, color=phase_colors.get(phase, 'white'))
        
        # Plot Ψ trajectory
        ax.plot(steps, psi, 'b-', linewidth=2, label=r'$\Psi(t)$')
        
        # Phase boundaries
        ax.axhline(y=0.3, color='gray', linestyle='--', alpha=0.5, label='Sub-threshold/Marginal')
        ax.axhline(y=observer_threshold, color='red', linestyle='--', linewidth=2, 
                   label=f'Recursion Threshold ({observer_threshold})')
        ax.axhline(y=0.7, color='green', linestyle='--', alpha=0.5, label='Recursive/Saturated')
        
        ax.set_xlabel('Training Step', fontsize=12)
        ax.set_ylabel(r'Activation Field $\Psi$', fontsize=12)
        ax.set_title('Activation Field Evolution with Phase Diagram', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved Ψ evolution to {save_path}")
    
    def plot_recursion_components(
        self,
        state_history: np.ndarray,
        metrics: ConsciousnessMetricsV2,
        save_name: str = "recursion_components.png",
    ):
        """Plot recursion operator components over time."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Compute recursion at different time windows
        window_size = 20
        steps = []
        logistic_vals = []
        metacog_vals = []
        nonlinear_vals = []
        memory_vals = []
        
        for i in range(window_size, len(state_history)):
            window = state_history[i-window_size:i]
            sig = metrics.compute_recursion_signature(window)
            steps.append(i)
            logistic_vals.append(sig.logistic_growth)
            metacog_vals.append(sig.metacognitive_amp)
            nonlinear_vals.append(sig.nonlinear_spread)
            memory_vals.append(sig.memory_integration)
        
        # Plot each component
        axes[0, 0].plot(steps, logistic_vals, 'b-', linewidth=2)
        axes[0, 0].set_title(r'Logistic Growth $k_1 \cdot \Psi \cdot (1-\Psi/\Psi_{max})$', fontsize=11)
        axes[0, 0].set_ylabel('Magnitude')
        
        axes[0, 1].plot(steps, metacog_vals, 'r-', linewidth=2)
        axes[0, 1].set_title(r'Metacognitive Amp. $k_2 \cdot (\partial\Psi/\partial x_7)^2$', fontsize=11)
        
        axes[1, 0].plot(steps, nonlinear_vals, 'g-', linewidth=2)
        axes[1, 0].set_title(r'Nonlinear Spread $k_3 \cdot \nabla^2(\Psi^2)$', fontsize=11)
        axes[1, 0].set_xlabel('Training Step')
        axes[1, 0].set_ylabel('Magnitude')
        
        axes[1, 1].plot(steps, memory_vals, 'm-', linewidth=2)
        axes[1, 1].set_title(r'Memory Kernel $k_4 \cdot \int K(t-\tau)\Psi(\tau)d\tau$', fontsize=11)
        axes[1, 1].set_xlabel('Training Step')
        
        for ax in axes.flat:
            ax.grid(True, alpha=0.3)
        
        plt.suptitle(r'Recursion Operator $R(\Psi, \nabla\Psi)$ Components', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved recursion components to {save_path}")
    
    def plot_coupling_matrix(
        self,
        coupling_results: Dict,
        save_name: str = "coupling_matrix.png",
    ):
        """Plot cross-domain coupling matrix."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Raw coupling
        im1 = axes[0].imshow(coupling_results['coupling_matrix'], cmap='coolwarm', aspect='auto')
        axes[0].set_title(r'Cross-Domain Coupling $K_{ij}$', fontsize=12)
        axes[0].set_xticks(range(len(coupling_results['group_names'])))
        axes[0].set_yticks(range(len(coupling_results['group_names'])))
        axes[0].set_xticklabels(coupling_results['group_names'], rotation=45)
        axes[0].set_yticklabels(coupling_results['group_names'])
        plt.colorbar(im1, ax=axes[0])
        
        # Normalized coupling
        im2 = axes[1].imshow(coupling_results['normalized_coupling'], cmap='coolwarm', 
                            aspect='auto', vmin=-1, vmax=1)
        axes[1].set_title('Normalized Coupling (Correlation)', fontsize=12)
        axes[1].set_xticks(range(len(coupling_results['group_names'])))
        axes[1].set_yticks(range(len(coupling_results['group_names'])))
        axes[1].set_xticklabels(coupling_results['group_names'], rotation=45)
        axes[1].set_yticklabels(coupling_results['group_names'])
        plt.colorbar(im2, ax=axes[1])
        
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved coupling matrix to {save_path}")
    
    def plot_phase_transition_analysis(
        self,
        results: Dict,
        save_name: str = "phase_transitions.png",
    ):
        """Comprehensive phase transition visualization."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        psi_history = results.get('psi_stats', {})
        pt = results.get('phase_transitions', {})
        
        # Phase time distribution
        ax = axes[0, 0]
        time_in_phases = pt.get('time_in_phases', {})
        if time_in_phases:
            phases = list(time_in_phases.keys())
            times = list(time_in_phases.values())
            colors = ['gray', 'yellow', 'lightgreen', 'cyan'][:len(phases)]
            ax.bar(phases, times, color=colors)
            ax.set_title('Time Spent in Each Phase', fontsize=12)
            ax.set_ylabel('Steps')
            ax.tick_params(axis='x', rotation=45)
        
        # Phase variance
        ax = axes[0, 1]
        variances = pt.get('phase_variances', {})
        if variances:
            phases = list(variances.keys())
            vars_ = list(variances.values())
            ax.bar(phases, vars_, color='steelblue')
            ax.set_title('Variance Within Each Phase', fontsize=12)
            ax.set_ylabel('Variance')
            ax.tick_params(axis='x', rotation=45)
        
        # Transition events
        ax = axes[1, 0]
        transitions = pt.get('transitions', [])
        if transitions:
            steps = [t['step'] for t in transitions]
            psi_vals = [t['psi_value'] for t in transitions]
            ax.scatter(steps, psi_vals, s=100, c='red', marker='*', zorder=10)
            ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
            ax.set_title('Phase Transition Events', fontsize=12)
            ax.set_xlabel('Step')
            ax.set_ylabel(r'$\Psi$ at Transition')
        
        # Recursion vs Diffusion
        ax = axes[1, 1]
        rec = results.get('recursion', {})
        if rec.get('recursion_signature'):
            sig = rec['recursion_signature']
            components = ['Logistic', 'Metacog', 'Nonlinear', 'Memory']
            values = [sig.logistic_growth, sig.metacognitive_amp, 
                     sig.nonlinear_spread, sig.memory_integration]
            ax.bar(components, values, color=['blue', 'red', 'green', 'purple'])
            ax.set_title('Final Recursion Operator Components', fontsize=12)
            ax.set_ylabel('Magnitude')
        
        plt.suptitle('Phase Transition Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved phase transitions to {save_path}")
    
    def create_full_consciousness_visualization(
        self,
        state_history: np.ndarray,
        results: Dict,
        metrics: ConsciousnessMetricsV2,
    ):
        """Generate all consciousness visualizations."""
        print("\n" + "=" * 70)
        print("GENERATING CONSCIOUSNESS VISUALIZATIONS")
        print("=" * 70)
        
        # 1. Ψ evolution
        self.plot_psi_evolution(
            metrics.psi_history,
            metrics.phase_history,
            metrics.observer_threshold
        )
        
        # 2. Recursion components
        self.plot_recursion_components(state_history, metrics)
        
        # 3. Coupling matrix
        if 'coupling' in results:
            self.plot_coupling_matrix(results['coupling'])
        
        # 4. Phase transitions
        self.plot_phase_transition_analysis(results)
        
        print(f"\nAll visualizations saved to {self.output_dir}")


# ============================================================
# Integration with Stateful Transformer
# ============================================================
def run_consciousness_analysis(
    log_dir: Path = Path("logs/phase5"),
    output_dir: Path = Path("analysis/consciousness_v2"),
):
    """
    Run full consciousness analysis on saved state logs.
    
    This can be run on any training output from the stateful transformer.
    """
    import numpy as np
    
    # Load state history
    log_path = log_dir / "state_log.npz"
    if not log_path.exists():
        print(f"No state log found at {log_path}")
        return None
    
    data = np.load(log_path, allow_pickle=True)
    state_history = data['state_history']
    
    # Initialize metrics
    metrics = ConsciousnessMetricsV2(state_dim=state_history.shape[1])
    
    # Run analysis
    results = metrics.full_consciousness_analysis(state_history)
    
    # Save results
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Convert dataclasses to dicts for JSON serialization
    def serialize_results(obj):
        if hasattr(obj, '__dict__'):
            return obj.__dict__
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: serialize_results(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [serialize_results(v) for v in obj]
        return obj
    
    serializable = serialize_results(results)
    
    with open(output_dir / "consciousness_analysis.json", 'w') as f:
        json.dump(serializable, f, indent=2, default=str)
    
    # Generate visualizations
    viz = ConsciousnessVisualizer(output_dir=output_dir)
    viz.create_full_consciousness_visualization(state_history, results, metrics)
    
    return results, metrics


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Consciousness Metrics V2 Analysis")
    parser.add_argument('--log-dir', type=str, default='logs/phase5',
                       help='Directory containing state logs')
    parser.add_argument('--output-dir', type=str, default='analysis/consciousness_v2',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    results, metrics = run_consciousness_analysis(
        log_dir=Path(args.log_dir),
        output_dir=Path(args.output_dir)
    )
    
    if results:
        print("\n" + "=" * 70)
        print("ANALYSIS COMPLETE")
        print("=" * 70)
        print(f"\nResults saved to: {args.output_dir}")
