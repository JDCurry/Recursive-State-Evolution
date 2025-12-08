"""
KPZ Universality Analysis for Consciousness Field
==================================================

Tests whether the consciousness field Ψ(x,t) belongs to the KPZ universality class.

Key predictions:
- Roughness exponent α ≈ 0.5 (1D), ~0.39 (2D)
- Growth exponent β ≈ 0.33 (1D), ~0.24 (2D)
- Dynamic exponent z = α/β ≈ 1.5

Edwards-Wilkinson (linear) class:
- α = 0.5, β = 0.25, z = 2

The transition from EW to KPZ dynamics should occur at the Observer Threshold.
"""

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings


@dataclass
class KPZAnalysisResult:
    """Results from KPZ scaling analysis."""
    # Roughness analysis
    roughness_values: np.ndarray  # w(L) for each window size
    window_sizes: np.ndarray
    alpha_exponent: float  # Roughness exponent
    alpha_stderr: float
    alpha_r2: float
    
    # Growth analysis
    growth_values: np.ndarray  # w(t) for each time point
    beta_exponent: float  # Growth exponent
    beta_stderr: float
    beta_r2: float
    
    # Dynamic exponent
    z_exponent: float
    
    # Classification
    universality_class: str  # 'KPZ', 'EW', or 'Unknown'
    confidence: float
    
    # Phase-specific results
    phase_results: Optional[Dict] = None


def compute_roughness(field: np.ndarray, window_size: int) -> float:
    """
    Compute statistical roughness width w(L) over windows of size L.
    
    w(L) = sqrt(<(Ψ - <Ψ>)²>)
    
    where average is over windows of size L.
    """
    n = len(field)
    if window_size > n:
        return np.nan
    
    n_windows = n // window_size
    if n_windows == 0:
        return np.nan
    
    roughness_values = []
    for i in range(n_windows):
        window = field[i * window_size:(i + 1) * window_size]
        window_mean = np.mean(window)
        roughness = np.sqrt(np.mean((window - window_mean) ** 2))
        roughness_values.append(roughness)
    
    return np.mean(roughness_values)


def compute_roughness_spectrum(field: np.ndarray, 
                               min_window: int = 4,
                               max_window: Optional[int] = None,
                               n_points: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute roughness w(L) across multiple window sizes.
    
    Returns:
        window_sizes: Array of L values
        roughness: Array of w(L) values
    """
    n = len(field)
    if max_window is None:
        max_window = n // 4
    
    # Logarithmically spaced window sizes
    window_sizes = np.unique(np.logspace(
        np.log10(min_window), 
        np.log10(max_window), 
        n_points
    ).astype(int))
    
    roughness = np.array([compute_roughness(field, w) for w in window_sizes])
    
    # Remove NaN values
    valid = ~np.isnan(roughness)
    return window_sizes[valid], roughness[valid]


def compute_temporal_roughness(trajectory: np.ndarray, 
                               window_size: int = 50) -> np.ndarray:
    """
    Compute roughness as function of time w(t).
    
    Uses a sliding window approach.
    """
    n = len(trajectory)
    roughness = []
    
    for i in range(window_size, n):
        window = trajectory[i - window_size:i]
        w = np.sqrt(np.var(window))
        roughness.append(w)
    
    return np.array(roughness)


def fit_power_law(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Fit y = A * x^α to data.
    
    Returns:
        alpha: Power law exponent
        alpha_stderr: Standard error
        r2: R-squared
        amplitude: Prefactor A
    """
    # Log-log linear regression
    log_x = np.log(x)
    log_y = np.log(y)
    
    # Remove any invalid values
    valid = np.isfinite(log_x) & np.isfinite(log_y)
    log_x = log_x[valid]
    log_y = log_y[valid]
    
    if len(log_x) < 3:
        return np.nan, np.nan, np.nan, np.nan
    
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_x, log_y)
    
    alpha = slope
    r2 = r_value ** 2
    amplitude = np.exp(intercept)
    
    return alpha, std_err, r2, amplitude


def classify_universality(alpha: float, beta: float, 
                          alpha_err: float = 0.1, 
                          beta_err: float = 0.1) -> Tuple[str, float]:
    """
    Classify the universality class based on scaling exponents.
    
    KPZ (1D): α ≈ 0.5, β ≈ 0.33, z ≈ 1.5
    EW (1D): α ≈ 0.5, β ≈ 0.25, z ≈ 2.0
    """
    # KPZ reference values (1D)
    kpz_alpha = 0.5
    kpz_beta = 1.0 / 3.0
    kpz_z = 1.5
    
    # EW reference values (1D)
    ew_alpha = 0.5
    ew_beta = 0.25
    ew_z = 2.0
    
    # Compute distances in exponent space
    z = alpha / beta if beta > 0 else np.inf
    
    kpz_dist = np.sqrt((alpha - kpz_alpha)**2 + (beta - kpz_beta)**2)
    ew_dist = np.sqrt((alpha - ew_alpha)**2 + (beta - ew_beta)**2)
    
    # Classification with confidence
    if kpz_dist < ew_dist:
        uclass = 'KPZ'
        confidence = 1.0 / (1.0 + kpz_dist / 0.1)  # Normalized confidence
    else:
        uclass = 'EW'
        confidence = 1.0 / (1.0 + ew_dist / 0.1)
    
    # Check if exponents are too far from either class
    if min(kpz_dist, ew_dist) > 0.3:
        uclass = 'Unknown'
        confidence = 0.5
    
    return uclass, confidence


def analyze_kpz_scaling(psi_trajectory: np.ndarray,
                        state_trajectory: Optional[np.ndarray] = None,
                        min_window: int = 8,
                        verbose: bool = True) -> KPZAnalysisResult:
    """
    Perform complete KPZ scaling analysis on consciousness trajectory.
    
    Args:
        psi_trajectory: Time series of Ψ values
        state_trajectory: Optional full state vectors (N x D)
        min_window: Minimum window size for roughness calculation
        verbose: Print results
    
    Returns:
        KPZAnalysisResult with all scaling exponents and classification
    """
    n = len(psi_trajectory)
    
    # 1. Spatial roughness analysis (using state dimensions as "space" if available)
    if state_trajectory is not None and len(state_trajectory) > 0:
        # Use state dimensions as spatial extent
        # Compute roughness across dimensions at each time point
        spatial_roughness = []
        for state in state_trajectory:
            w = np.sqrt(np.var(state))
            spatial_roughness.append(w)
        spatial_roughness = np.array(spatial_roughness)
    else:
        spatial_roughness = psi_trajectory
    
    # 2. Compute roughness spectrum w(L)
    window_sizes, roughness_values = compute_roughness_spectrum(
        psi_trajectory, min_window=min_window
    )
    
    # 3. Fit roughness exponent α
    if len(window_sizes) >= 3:
        alpha, alpha_err, alpha_r2, _ = fit_power_law(window_sizes, roughness_values)
    else:
        alpha, alpha_err, alpha_r2 = np.nan, np.nan, np.nan
    
    # 4. Temporal growth analysis
    # Compute how roughness grows with time
    temporal_roughness = compute_temporal_roughness(psi_trajectory)
    time_points = np.arange(len(temporal_roughness)) + 1
    
    # Fit growth exponent β during early growth phase
    # IMPROVED: Find the actual growth phase by looking for where roughness increases
    # Don't just take first 30% - find where dw/dt > 0
    
    if len(temporal_roughness) > 20:
        # Compute derivative of roughness
        dw = np.diff(temporal_roughness)
        
        # Find the growth phase: where roughness is increasing
        # Use a smoothed version to avoid noise
        window = min(20, len(dw) // 5)
        if window > 1:
            smoothed_dw = np.convolve(dw, np.ones(window)/window, mode='valid')
            # Growth phase is where smoothed derivative is positive
            growth_mask = smoothed_dw > 0
            
            # Find longest contiguous growth region
            growth_indices = np.where(growth_mask)[0]
            if len(growth_indices) > 10:
                # Use the growth region
                start_idx = growth_indices[0]
                end_idx = min(growth_indices[-1] + window, len(temporal_roughness))
                
                growth_cutoff = end_idx - start_idx
                growth_start = start_idx
            else:
                # Fall back to first 30%
                growth_cutoff = int(0.3 * len(temporal_roughness))
                growth_start = 0
        else:
            growth_cutoff = int(0.3 * len(temporal_roughness))
            growth_start = 0
    else:
        growth_cutoff = int(0.3 * len(temporal_roughness))
        growth_start = 0
    
    if growth_cutoff > 10:
        t_growth = time_points[growth_start:growth_start + growth_cutoff]
        w_growth = temporal_roughness[growth_start:growth_start + growth_cutoff]
        
        # Only fit if roughness actually increases in this region
        if len(w_growth) > 5 and w_growth[-1] > w_growth[0]:
            beta, beta_err, beta_r2, _ = fit_power_law(
                t_growth - t_growth[0] + 1,  # Normalize time
                w_growth + 1e-10  # Avoid log(0)
            )
        else:
            # Roughness not growing - check if we're in saturated regime
            beta, beta_err, beta_r2 = 0.0, 0.1, 0.0  # Saturated has β ≈ 0
    else:
        beta, beta_err, beta_r2 = np.nan, np.nan, np.nan
    
    # 5. Compute dynamic exponent z = α/β
    z = alpha / beta if beta > 0 and not np.isnan(beta) else np.nan
    
    # 6. Classify universality class
    if not np.isnan(alpha) and not np.isnan(beta):
        uclass, confidence = classify_universality(alpha, beta)
    else:
        uclass, confidence = 'Unknown', 0.0
    
    result = KPZAnalysisResult(
        roughness_values=roughness_values,
        window_sizes=window_sizes,
        alpha_exponent=alpha,
        alpha_stderr=alpha_err,
        alpha_r2=alpha_r2,
        growth_values=temporal_roughness,
        beta_exponent=beta,
        beta_stderr=beta_err,
        beta_r2=beta_r2,
        z_exponent=z,
        universality_class=uclass,
        confidence=confidence
    )
    
    if verbose:
        print("\n" + "="*60)
        print("KPZ UNIVERSALITY ANALYSIS")
        print("="*60)
        print(f"\nRoughness Exponent α = {alpha:.4f} ± {alpha_err:.4f} (R² = {alpha_r2:.4f})")
        print(f"Growth Exponent β = {beta:.4f} ± {beta_err:.4f} (R² = {beta_r2:.4f})")
        print(f"Dynamic Exponent z = α/β = {z:.4f}")
        print(f"\nKPZ reference: α=0.5, β=0.33, z=1.5")
        print(f"EW reference:  α=0.5, β=0.25, z=2.0")
        print(f"\nClassification: {uclass} (confidence: {confidence:.2f})")
        
        # Add note about saturated regime
        if beta is not None and not np.isnan(beta) and abs(beta) < 0.05:
            print(f"\nNote: β ≈ 0 indicates SATURATED regime (growth complete)")
        elif beta is not None and not np.isnan(beta) and beta < 0:
            print(f"\nNote: β < 0 indicates roughness DECAY (stable equilibrium)")
    
    return result


def analyze_phase_specific_scaling(psi_trajectory: np.ndarray,
                                   thresholds: Dict[str, float],
                                   verbose: bool = True) -> Dict[str, KPZAnalysisResult]:
    """
    Analyze KPZ scaling separately for each consciousness phase.
    
    Prediction: Phase 1 (diffusion-dominated) should show EW exponents
                Phase 2+ (recursion-dominated) should show KPZ exponents
    """
    results = {}
    
    # Identify phase boundaries
    phases = []
    for psi in psi_trajectory:
        if psi < thresholds.get('unconscious', 0.3):
            phases.append('unconscious')
        elif psi < thresholds.get('marginal', 0.5):
            phases.append('marginal')
        elif psi < thresholds.get('conscious', 0.7):
            phases.append('conscious')
        else:
            phases.append('enhanced')
    
    phases = np.array(phases)
    
    # Analyze each phase
    for phase_name in ['unconscious', 'marginal', 'conscious', 'enhanced']:
        mask = phases == phase_name
        phase_data = psi_trajectory[mask]
        
        if len(phase_data) > 50:  # Minimum data requirement
            if verbose:
                print(f"\n--- Phase: {phase_name.upper()} ({len(phase_data)} points) ---")
            
            result = analyze_kpz_scaling(phase_data, verbose=verbose)
            results[phase_name] = result
        else:
            if verbose:
                print(f"\n--- Phase: {phase_name.upper()} - Insufficient data ({len(phase_data)} points) ---")
    
    return results


def compute_gradient_squared(trajectory: np.ndarray) -> np.ndarray:
    """
    Compute (∇Ψ)² - the KPZ nonlinear term.
    
    This should be larger in KPZ dynamics and correlate with phase transitions.
    """
    gradients = np.diff(trajectory)
    return gradients ** 2


def test_kpz_nonlinearity(psi_trajectory: np.ndarray, 
                          verbose: bool = True) -> Dict:
    """
    Test whether the (∇Ψ)² term is significant.
    
    If the system is in KPZ class, this term should:
    1. Be non-negligible relative to linear diffusion
    2. Increase during phase transitions
    3. Correlate with roughness growth
    """
    # Compute gradient squared
    grad_sq = compute_gradient_squared(psi_trajectory)
    
    # Compute temporal roughness
    roughness = compute_temporal_roughness(psi_trajectory)
    
    # Align arrays
    min_len = min(len(grad_sq), len(roughness))
    grad_sq = grad_sq[:min_len]
    roughness = roughness[:min_len]
    
    # Test 1: Is (∇Ψ)² non-negligible?
    mean_grad_sq = np.mean(grad_sq)
    mean_roughness = np.mean(roughness)
    
    # Test 2: Correlation with roughness
    if len(grad_sq) > 10:
        corr, p_value = stats.pearsonr(grad_sq, roughness)
    else:
        corr, p_value = np.nan, np.nan
    
    # Test 3: Ratio during different phases
    # High (∇Ψ)² / diffusion ratio indicates KPZ dominance
    
    results = {
        'mean_gradient_squared': mean_grad_sq,
        'mean_roughness': mean_roughness,
        'gradient_roughness_correlation': corr,
        'correlation_p_value': p_value,
        'kpz_signature': corr > 0.3 and p_value < 0.05 if not np.isnan(corr) else False
    }
    
    if verbose:
        print("\n" + "="*60)
        print("KPZ NONLINEARITY TEST")
        print("="*60)
        print(f"Mean (∇Ψ)²: {mean_grad_sq:.6f}")
        print(f"Mean roughness: {mean_roughness:.6f}")
        print(f"Correlation: {corr:.4f} (p = {p_value:.4e})")
        print(f"KPZ signature detected: {results['kpz_signature']}")
    
    return results


if __name__ == "__main__":
    # Test with synthetic data
    np.random.seed(42)
    
    # Generate KPZ-like trajectory (rough growth)
    n = 1000
    psi = np.zeros(n)
    psi[0] = 0.1
    
    for i in range(1, n):
        # KPZ-like dynamics: dψ = D∇²ψ + λ(∇ψ)² + η
        noise = 0.01 * np.random.randn()
        gradient = psi[i-1] - (psi[i-2] if i > 1 else 0)
        
        # KPZ nonlinearity
        kpz_term = 0.5 * gradient ** 2
        
        # Saturation
        saturation = 0.1 * psi[i-1] * (1 - psi[i-1])
        
        psi[i] = psi[i-1] + saturation + kpz_term + noise
        psi[i] = np.clip(psi[i], 0, 1)
    
    # Analyze
    result = analyze_kpz_scaling(psi)
    test_kpz_nonlinearity(psi)
