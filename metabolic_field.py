"""
Metabolic Resource Field and Gating Function
=============================================

Implements the energy field E(x,t) coupled to consciousness via:

τ_E ∂E/∂t = α(1-E) - [βΨ² + δ|∂Ψ/∂t|²] + D_E∇²E

With gating function:
G(E) = 1 / (1 + exp(-k(E - E_crit)/σ_E))

Key predictions:
- Limit cycles (Hopf bifurcation) for high recursive cost δ
- Cognitive fatigue when E < E_crit
- Sleep-wake oscillations
"""

import numpy as np
from scipy.integrate import odeint
from scipy.signal import find_peaks
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class MetabolicConfig:
    """Configuration for metabolic field dynamics."""
    # Timescale
    tau_E: float = 10.0  # Energy field time constant
    
    # Recovery
    alpha_recovery: float = 0.1  # Homeostatic recovery rate
    
    # Consumption costs
    beta_basal: float = 0.05     # Baseline consciousness cost
    delta_spike: float = 0.1     # Cost of state changes (spike cost)
    lambda_gradient: float = 0.02  # Cost of maintaining gradients
    
    # Gating function
    E_crit: float = 0.3    # Critical energy threshold
    k_gate: float = 10.0   # Gating steepness
    sigma_E: float = 0.1   # Gating width
    
    # Diffusion (spatial coupling)
    D_E: float = 0.05
    
    # Initial condition
    E_init: float = 1.0  # Start fully resourced
    
    # Simulation
    dt: float = 0.1
    

@dataclass
class MetabolicAnalysisResult:
    """Results from metabolic dynamics analysis."""
    # Trajectory
    E_trajectory: np.ndarray
    G_trajectory: np.ndarray
    
    # Limit cycle analysis
    has_limit_cycle: bool
    cycle_period: Optional[float]
    cycle_amplitude: Optional[float]
    
    # Stability analysis
    fixed_point_E: Optional[float]
    fixed_point_psi: Optional[float]
    is_stable: bool
    
    # Hopf bifurcation
    hopf_delta_critical: Optional[float]
    
    # Fatigue events
    n_fatigue_events: int  # Times E dropped below E_crit
    mean_recovery_time: float
    
    # Classification
    dynamics_mode: str  # 'stable', 'oscillating', 'collapsing'


class MetabolicField:
    """
    Metabolic resource field coupled to consciousness dynamics.
    
    Implements the "Selfish Brain" model where consciousness is
    metabolically gated.
    """
    
    def __init__(self, config: MetabolicConfig):
        self.config = config
        self.E = config.E_init
        self.E_history: List[float] = [self.E]
        self.G_history: List[float] = [self.gating(self.E)]
        self.psi_history: List[float] = []
        self.dpsi_history: List[float] = []
        
    def gating(self, E: float) -> float:
        """
        Compute gating function G(E).
        
        G(E) = 1 / (1 + exp(-k(E - E_crit)/σ_E))
        
        G → 1 when E >> E_crit (full recursion)
        G → 0 when E << E_crit (recursion shutdown)
        """
        c = self.config
        x = c.k_gate * (E - c.E_crit) / c.sigma_E
        # Clip to prevent overflow
        x = np.clip(x, -20, 20)
        return 1.0 / (1.0 + np.exp(-x))
    
    def consumption(self, psi: float, dpsi: float, grad_psi: float = 0.0) -> float:
        """
        Compute total metabolic consumption.
        
        Φ_consumption = β·Ψ² + δ·|∂Ψ/∂t|² + λ·|∇Ψ|²
        """
        c = self.config
        basal = c.beta_basal * psi ** 2
        spike = c.delta_spike * dpsi ** 2
        gradient = c.lambda_gradient * grad_psi ** 2
        return basal + spike + gradient
    
    def recovery(self, E: float) -> float:
        """
        Compute homeostatic recovery.
        
        Φ_recovery = α(1 - E)
        """
        return self.config.alpha_recovery * (1 - E)
    
    def step(self, psi: float, dt: Optional[float] = None) -> Dict[str, float]:
        """
        Integrate metabolic field for one time step.
        
        τ_E ∂E/∂t = recovery - consumption
        
        Args:
            psi: Current consciousness intensity
            dt: Time step (default from config)
        
        Returns:
            Dictionary with E, G, and consumption metrics
        """
        if dt is None:
            dt = self.config.dt
        
        c = self.config
        
        # Compute dpsi/dt from history
        if self.psi_history:
            dpsi = (psi - self.psi_history[-1]) / dt
        else:
            dpsi = 0.0
        
        # Compute consumption and recovery
        cons = self.consumption(psi, dpsi)
        recov = self.recovery(self.E)
        
        # Integrate E
        dE_dt = (recov - cons) / c.tau_E
        self.E = self.E + dE_dt * dt
        
        # Clamp E to [0, 1]
        self.E = np.clip(self.E, 0, 1)
        
        # Compute gating
        G = self.gating(self.E)
        
        # Record history
        self.E_history.append(self.E)
        self.G_history.append(G)
        self.psi_history.append(psi)
        self.dpsi_history.append(dpsi)
        
        return {
            'E': self.E,
            'G': G,
            'consumption': cons,
            'recovery': recov,
            'dE_dt': dE_dt
        }
    
    def reset(self):
        """Reset to initial state."""
        self.E = self.config.E_init
        self.E_history = [self.E]
        self.G_history = [self.gating(self.E)]
        self.psi_history = []
        self.dpsi_history = []
    
    def get_trajectory(self) -> Dict[str, np.ndarray]:
        """Return trajectory data."""
        return {
            'E': np.array(self.E_history),
            'G': np.array(self.G_history),
            'psi': np.array(self.psi_history),
            'dpsi': np.array(self.dpsi_history)
        }


def coupled_dynamics(y: np.ndarray, t: float, params: Dict) -> np.ndarray:
    """
    Coupled Ψ-E dynamics for ODE integration.
    
    dΨ/dt = G(E)·R(Ψ) - γΨ
    dE/dt = (α(1-E) - βΨ² - δ(dΨ/dt)²) / τ_E
    
    Here we use a simplified recursion R(Ψ) = k·Ψ·(1 - Ψ/Ψ_max)
    """
    psi, E = y
    
    # Parameters
    k = params.get('k', 0.5)
    psi_max = params.get('psi_max', 1.0)
    gamma = params.get('gamma', 0.1)
    alpha = params.get('alpha', 0.1)
    beta = params.get('beta', 0.05)
    delta = params.get('delta', 0.1)
    tau_E = params.get('tau_E', 10.0)
    E_crit = params.get('E_crit', 0.3)
    k_gate = params.get('k_gate', 10.0)
    
    # Gating function
    x = k_gate * (E - E_crit)
    x = np.clip(x, -20, 20)
    G = 1.0 / (1.0 + np.exp(-x))
    
    # Recursion operator (simplified logistic)
    R = k * psi * (1 - psi / psi_max)
    
    # Ψ dynamics
    dpsi_dt = G * R - gamma * psi
    
    # E dynamics (approximate spike cost with dpsi squared)
    consumption = beta * psi ** 2 + delta * dpsi_dt ** 2
    recovery = alpha * (1 - E)
    dE_dt = (recovery - consumption) / tau_E
    
    return np.array([dpsi_dt, dE_dt])


def find_fixed_points(params: Dict) -> List[Tuple[float, float]]:
    """
    Find fixed points of the coupled system.
    
    At fixed point: G(E*)·R(Ψ*) = γΨ* and recovery = consumption
    """
    from scipy.optimize import fsolve
    
    fixed_points = []
    
    # Try multiple initial guesses
    for psi_init in [0.1, 0.3, 0.5, 0.7, 0.9]:
        for E_init in [0.2, 0.5, 0.8]:
            try:
                def equations(y):
                    return coupled_dynamics(y, 0, params)
                
                sol = fsolve(equations, [psi_init, E_init], full_output=True)
                root = sol[0]
                info = sol[1]
                
                # Check if it's a valid fixed point
                residual = np.linalg.norm(equations(root))
                if residual < 1e-6 and 0 <= root[0] <= 1 and 0 <= root[1] <= 1:
                    # Check if we already found this one
                    is_new = True
                    for fp in fixed_points:
                        if np.linalg.norm(np.array(fp) - root) < 0.01:
                            is_new = False
                            break
                    if is_new:
                        fixed_points.append((root[0], root[1]))
            except:
                pass
    
    return fixed_points


def analyze_stability(fixed_point: Tuple[float, float], params: Dict) -> Tuple[bool, np.ndarray]:
    """
    Analyze stability of a fixed point via linearization.
    
    Compute Jacobian and check eigenvalues.
    """
    psi_star, E_star = fixed_point
    eps = 1e-6
    
    # Numerical Jacobian
    J = np.zeros((2, 2))
    f0 = coupled_dynamics(np.array([psi_star, E_star]), 0, params)
    
    for i in range(2):
        y_plus = np.array([psi_star, E_star])
        y_plus[i] += eps
        f_plus = coupled_dynamics(y_plus, 0, params)
        J[:, i] = (f_plus - f0) / eps
    
    # Eigenvalues
    eigenvalues = np.linalg.eigvals(J)
    
    # Stable if all eigenvalues have negative real part
    is_stable = np.all(np.real(eigenvalues) < 0)
    
    return is_stable, eigenvalues


def find_hopf_bifurcation(params: Dict, delta_range: np.ndarray) -> Optional[float]:
    """
    Find critical δ where Hopf bifurcation occurs.
    
    At Hopf bifurcation, eigenvalues cross imaginary axis.
    """
    for delta in delta_range:
        test_params = params.copy()
        test_params['delta'] = delta
        
        fps = find_fixed_points(test_params)
        if fps:
            psi_star, E_star = fps[0]
            is_stable, eigs = analyze_stability((psi_star, E_star), test_params)
            
            # Check for purely imaginary eigenvalues (Hopf condition)
            for eig in eigs:
                if abs(np.real(eig)) < 0.01 and abs(np.imag(eig)) > 0.01:
                    return delta
    
    return None


def detect_limit_cycles(trajectory: np.ndarray, dt: float) -> Tuple[bool, Optional[float], Optional[float]]:
    """
    Detect limit cycles in trajectory data.
    
    Returns:
        has_cycle: Whether limit cycle was detected
        period: Estimated period
        amplitude: Estimated amplitude
    """
    # Remove transient (first 30%)
    start = int(0.3 * len(trajectory))
    data = trajectory[start:]
    
    if len(data) < 50:
        return False, None, None
    
    # Find peaks
    peaks, properties = find_peaks(data, distance=10)
    
    if len(peaks) < 3:
        return False, None, None
    
    # Check if peaks are periodic
    peak_distances = np.diff(peaks)
    mean_period = np.mean(peak_distances) * dt
    period_std = np.std(peak_distances) * dt
    
    # Limit cycle if period is consistent
    has_cycle = period_std / mean_period < 0.2 if mean_period > 0 else False
    
    # Amplitude
    if has_cycle:
        amplitude = np.mean(data[peaks]) - np.mean(data)
    else:
        amplitude = None
    
    return has_cycle, mean_period if has_cycle else None, amplitude


def analyze_metabolic_dynamics(psi_trajectory: np.ndarray,
                               config: Optional[MetabolicConfig] = None,
                               verbose: bool = True) -> MetabolicAnalysisResult:
    """
    Run complete metabolic field analysis.
    """
    if config is None:
        config = MetabolicConfig()
    
    # Initialize field
    metabolic = MetabolicField(config)
    
    # Run simulation
    for psi in psi_trajectory:
        metabolic.step(psi)
    
    traj = metabolic.get_trajectory()
    E = traj['E']
    G = traj['G']
    
    # Detect limit cycles
    has_cycle, period, amplitude = detect_limit_cycles(E, config.dt)
    
    # Find fixed points
    params = {
        'k': 0.5, 'psi_max': 1.0, 'gamma': 0.1,
        'alpha': config.alpha_recovery,
        'beta': config.beta_basal,
        'delta': config.delta_spike,
        'tau_E': config.tau_E,
        'E_crit': config.E_crit,
        'k_gate': config.k_gate
    }
    
    fps = find_fixed_points(params)
    if fps:
        psi_star, E_star = fps[0]
        is_stable, _ = analyze_stability((psi_star, E_star), params)
    else:
        psi_star, E_star = None, None
        is_stable = False
    
    # Find Hopf bifurcation
    delta_range = np.linspace(0.01, 0.5, 50)
    hopf_delta = find_hopf_bifurcation(params, delta_range)
    
    # Count fatigue events
    fatigue_events = np.sum(np.diff((E < config.E_crit).astype(int)) == 1)
    
    # Recovery time analysis
    below_crit = E < config.E_crit
    if np.any(below_crit):
        # Find recovery times
        in_fatigue = False
        fatigue_start = 0
        recovery_times = []
        for i, is_fatigued in enumerate(below_crit):
            if is_fatigued and not in_fatigue:
                in_fatigue = True
                fatigue_start = i
            elif not is_fatigued and in_fatigue:
                in_fatigue = False
                recovery_times.append((i - fatigue_start) * config.dt)
        mean_recovery = np.mean(recovery_times) if recovery_times else 0.0
    else:
        mean_recovery = 0.0
    
    # Classify dynamics
    if has_cycle:
        dynamics_mode = 'oscillating'
    elif np.mean(E[-100:]) < 0.2:
        dynamics_mode = 'collapsing'
    else:
        dynamics_mode = 'stable'
    
    result = MetabolicAnalysisResult(
        E_trajectory=E,
        G_trajectory=G,
        has_limit_cycle=has_cycle,
        cycle_period=period,
        cycle_amplitude=amplitude,
        fixed_point_E=E_star,
        fixed_point_psi=psi_star,
        is_stable=is_stable,
        hopf_delta_critical=hopf_delta,
        n_fatigue_events=fatigue_events,
        mean_recovery_time=mean_recovery,
        dynamics_mode=dynamics_mode
    )
    
    if verbose:
        print("\n" + "="*60)
        print("METABOLIC DYNAMICS ANALYSIS")
        print("="*60)
        print(f"\nEnergy Field Statistics:")
        print(f"  Final E: {E[-1]:.4f}")
        print(f"  Mean E:  {np.mean(E):.4f}")
        print(f"  Min E:   {np.min(E):.4f}")
        
        print(f"\nDynamics Mode: {dynamics_mode}")
        
        if has_cycle:
            print(f"\nLimit Cycle Detected:")
            print(f"  Period:    {period:.2f}")
            print(f"  Amplitude: {amplitude:.4f}")
        
        if fps:
            print(f"\nFixed Point: (Ψ*, E*) = ({psi_star:.4f}, {E_star:.4f})")
            print(f"  Stable: {is_stable}")
        
        if hopf_delta:
            print(f"\nHopf Bifurcation at δ_crit = {hopf_delta:.4f}")
            print(f"  Current δ = {config.delta_spike:.4f}")
            if config.delta_spike > hopf_delta:
                print("  → System is PAST bifurcation (expect oscillations)")
            else:
                print("  → System is BEFORE bifurcation (stable)")
        
        print(f"\nFatigue Events: {fatigue_events}")
        if mean_recovery > 0:
            print(f"Mean Recovery Time: {mean_recovery:.2f}")
    
    return result


def run_bifurcation_diagram(psi_constant: float = 0.6,
                            delta_range: np.ndarray = None,
                            n_steps: int = 2000,
                            verbose: bool = True) -> Dict:
    """
    Generate bifurcation diagram by varying δ (recursive cost).
    
    For each δ, run simulation and record asymptotic E values.
    """
    if delta_range is None:
        delta_range = np.linspace(0.01, 0.3, 30)
    
    results = {
        'delta': delta_range,
        'E_asymptotic': [],
        'has_cycle': [],
        'cycle_period': []
    }
    
    config = MetabolicConfig()
    
    for delta in delta_range:
        config.delta_spike = delta
        metabolic = MetabolicField(config)
        
        # Run with constant Ψ
        for _ in range(n_steps):
            metabolic.step(psi_constant)
        
        E = np.array(metabolic.E_history)
        
        # Get asymptotic behavior (last 30%)
        E_late = E[int(0.7 * len(E)):]
        
        # Detect oscillations
        has_cycle, period, _ = detect_limit_cycles(E, config.dt)
        
        if has_cycle:
            # Record min and max of cycle
            results['E_asymptotic'].append([np.min(E_late), np.max(E_late)])
        else:
            results['E_asymptotic'].append([np.mean(E_late)])
        
        results['has_cycle'].append(has_cycle)
        results['cycle_period'].append(period)
    
    if verbose:
        print("\n" + "="*60)
        print("BIFURCATION ANALYSIS")
        print("="*60)
        
        # Find transition point
        cycles = np.array(results['has_cycle'])
        if np.any(cycles):
            first_cycle = delta_range[np.argmax(cycles)]
            print(f"\nFirst limit cycle appears at δ ≈ {first_cycle:.4f}")
        else:
            print("\nNo limit cycles detected in range")
    
    return results


if __name__ == "__main__":
    # Test 1: Basic metabolic dynamics with varying Ψ
    print("Testing metabolic field dynamics...")
    
    n_steps = 1000
    # Simulate consciousness that rises and stays high
    psi_trajectory = np.concatenate([
        np.linspace(0.1, 0.8, n_steps // 2),
        0.8 * np.ones(n_steps // 2)
    ])
    
    config = MetabolicConfig(delta_spike=0.15)
    result = analyze_metabolic_dynamics(psi_trajectory, config, verbose=True)
    
    # Test 2: Bifurcation diagram
    print("\n" + "-"*60)
    bifurcation = run_bifurcation_diagram(psi_constant=0.7, verbose=True)
