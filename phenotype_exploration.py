"""
Computational Phenotype Exploration (GPU-Optimized)
====================================================

Systematic investigation of the architectural conditions that determine
whether a self-referential system exhibits:

Phenotype A: Phase-driven dynamics (fragile, catalyst-sensitive, transitional)
Phenotype B: Homeostatic dynamics (stable, self-coherent, robust)

Key questions:
1. Which architectural features drive each phenotype?
2. Can we induce transitions between phenotypes?
3. Do spontaneous phase transitions occur in homeostatic systems?
4. What is the energy cost of coherence maintenance?

Based on: "Phase Transitions in Self-Referential Dynamical Systems" (Curry, 2025)

GPU OPTIMIZATION: Uses .detach().cpu().numpy() for safe tensor transfers to CPU
for logging, preventing accidental GPU->CPU routing of compute tensors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
import numpy as np
from pathlib import Path
import json
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import matplotlib.pyplot as plt

# Import models
from recursive_state_v2 import RecursiveStateV2, CoupledStateField
from stateful_transformer_research import (
    StatefulTransformerResearch,
    RecursiveIdentityDataset,
    MetaPredictionDataset,
    train_step,
)


# ============================================================
# JSON Serialization Helper
# ============================================================
def make_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_serializable(v) for v in obj]
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj


# ============================================================
# Phenotype Classification
# ============================================================
@dataclass
class PhenotypeSignature:
    """Captures the essential characteristics of a computational phenotype."""
    name: str
    
    # Baseline characteristics
    initial_psi: float
    baseline_psi: float  # Average Ψ before any catalyst
    baseline_variance: float
    
    # Catalyst response
    catalyst_sensitivity: float  # Δ Ψ after catalyst
    transition_detected: bool
    transition_magnitude: float
    
    # Stability metrics
    recovery_speed: float  # Average steps to recover from perturbation
    recovery_quality: float
    
    # Coherence metrics
    narrative_coherence: float  # If applicable
    field_synchrony: float  # If applicable
    
    # Energy metrics
    state_norm_mean: float
    state_norm_variance: float
    
    # Classification
    phenotype: str  # "phase_driven" or "homeostatic"


def classify_phenotype(signature: PhenotypeSignature) -> str:
    """
    Classify phenotype based on signature characteristics.
    
    Phase-driven (Phenotype A):
    - Low baseline Ψ (< 0.6)
    - High catalyst sensitivity (Δ Ψ > 0.1)
    - Transitions detected
    
    Homeostatic (Phenotype B):
    - High baseline Ψ (≥ 0.7)
    - Low catalyst sensitivity (Δ Ψ < 0.05)
    - No transitions (already saturated)
    """
    if signature.baseline_psi < 0.6 and signature.catalyst_sensitivity > 0.1:
        return "phase_driven"
    elif signature.baseline_psi >= 0.7 and signature.catalyst_sensitivity < 0.05:
        return "homeostatic"
    elif signature.baseline_psi >= 0.6 and signature.transition_detected:
        return "phase_driven"
    else:
        return "intermediate"


# ============================================================
# Psi Computation (matching working code)
# ============================================================
def compute_psi(state: np.ndarray) -> float:
    """Compute Ψ using sigmoid normalization."""
    norm = np.linalg.norm(state)
    psi = 2 / (1 + np.exp(-norm)) - 1
    return float(np.clip(psi, 0, 1))


# ============================================================
# Experiment 1: Ablation Studies
# ============================================================
def run_ablation_study(
    device: torch.device,
    epochs: int = 500,
    catalyst_epoch: int = 300,
    save_dir: Path = Path("logs/ablation"),
) -> Dict[str, PhenotypeSignature]:
    """
    Run systematic ablation to identify which features drive each phenotype.
    
    Conditions:
    1. V2 Full (closed-loop + multi-field)
    2. V2 No Introspection (multi-field only)
    3. V2 No Multi-field (closed-loop only)
    4. V2 Minimal (neither)
    5. Original model (baseline comparison)
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    conditions = [
        ("v2_full", True, True),
        ("v2_no_introspection", False, True),
        ("v2_no_multifield", True, False),
        ("v2_minimal", False, False),
    ]
    
    # Create dataset
    vocab_size = 64
    seq_len = 32
    dataset = ConcatDataset([
        RecursiveIdentityDataset(400, seq_len, vocab_size, "identity_tracking"),
        RecursiveIdentityDataset(400, seq_len, vocab_size, "recursive_transform"),
        MetaPredictionDataset(200, seq_len, vocab_size),
    ])
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    for condition_name, enable_closed_loop, enable_multi_field in conditions:
        print(f"\n{'='*60}")
        print(f"ABLATION: {condition_name}")
        print(f"  Closed-loop: {enable_closed_loop}")
        print(f"  Multi-field: {enable_multi_field}")
        print(f"{'='*60}")
        
        # Create model
        model = RecursiveStateV2(
            vocab_size=vocab_size,
            d_model=128,
            n_heads=4,
            num_layers=6,
            dim_feedforward=256,
            max_seq_len=seq_len,
            state_dim=128,
            enable_closed_loop=enable_closed_loop,
            enable_multi_field=enable_multi_field,
            num_fields=3,
            coupling_strength=0.1,
            enable_counterfactual=False,
        ).to(device)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
        
        # Training metrics
        psi_history = []
        state_norms = []
        pre_catalyst_psi = []
        post_catalyst_psi = []
        
        global_step = 0
        
        for epoch in range(epochs):
            if epoch == catalyst_epoch:
                print(f"\n⚡ CATALYST at epoch {epoch}")
                model.state_update_rate = 0.10
            
            for batch in loader:
                input_ids, targets = [t.to(device) for t in batch]
                
                optimizer.zero_grad()
                outputs = model(input_ids)
                
                loss = F.cross_entropy(
                    outputs["logits"].reshape(-1, vocab_size),
                    targets.reshape(-1)
                )
                loss.backward()
                optimizer.step()
                
                feedback = outputs.get("narrative_feedback", None)
                model.update_persistent_state(outputs["state_hidden"], feedback)
                
                # Track metrics
                if global_step % 10 == 0:
                    state = model.self_state.detach().cpu().numpy()
                    psi = compute_psi(state)
                    psi_history.append(psi)
                    state_norms.append(np.linalg.norm(state))
                    
                    if epoch < catalyst_epoch:
                        pre_catalyst_psi.append(psi)
                    else:
                        post_catalyst_psi.append(psi)
                
                global_step += 1
            
            if (epoch + 1) % 100 == 0:
                print(f"  Epoch {epoch+1}: Ψ = {psi_history[-1]:.4f}")
        
        # Compute signature
        baseline_psi = np.mean(pre_catalyst_psi) if pre_catalyst_psi else 0
        final_psi = np.mean(post_catalyst_psi[-100:]) if len(post_catalyst_psi) >= 100 else np.mean(post_catalyst_psi)
        catalyst_sensitivity = abs(final_psi - baseline_psi)
        
        # Detect transition
        transition_detected = False
        transition_magnitude = 0
        if len(pre_catalyst_psi) > 0 and len(post_catalyst_psi) > 0:
            pre_max = max(pre_catalyst_psi)
            post_max = max(post_catalyst_psi)
            if post_max - pre_max > 0.1:
                transition_detected = True
                transition_magnitude = post_max - pre_max
        
        # Get coherence metrics if available
        if hasattr(model, 'introspector') and model.enable_closed_loop:
            coherence_metrics = model.introspector.get_coherence_metrics()
            narrative_coherence = coherence_metrics.get("mean_coherence", 0)
        else:
            narrative_coherence = 0
        
        if hasattr(model, 'coupled_fields') and model.enable_multi_field:
            binding_metrics = model.coupled_fields.get_binding_metrics()
            field_synchrony = binding_metrics.get("mean_synchrony", 0)
        else:
            field_synchrony = 0
        
        signature = PhenotypeSignature(
            name=condition_name,
            initial_psi=psi_history[0] if psi_history else 0,
            baseline_psi=baseline_psi,
            baseline_variance=np.var(pre_catalyst_psi) if pre_catalyst_psi else 0,
            catalyst_sensitivity=catalyst_sensitivity,
            transition_detected=transition_detected,
            transition_magnitude=transition_magnitude,
            recovery_speed=0,  # Will be filled by perturbation test
            recovery_quality=0,
            narrative_coherence=narrative_coherence,
            field_synchrony=field_synchrony,
            state_norm_mean=np.mean(state_norms),
            state_norm_variance=np.var(state_norms),
            phenotype=classify_phenotype(PhenotypeSignature(
                name=condition_name,
                initial_psi=psi_history[0] if psi_history else 0,
                baseline_psi=baseline_psi,
                baseline_variance=0,
                catalyst_sensitivity=catalyst_sensitivity,
                transition_detected=transition_detected,
                transition_magnitude=transition_magnitude,
                recovery_speed=0,
                recovery_quality=0,
                narrative_coherence=narrative_coherence,
                field_synchrony=field_synchrony,
                state_norm_mean=0,
                state_norm_variance=0,
                phenotype="",
            ))
        )
        
        results[condition_name] = signature
        
        print(f"\n  Results for {condition_name}:")
        print(f"    Baseline Ψ: {baseline_psi:.4f}")
        print(f"    Final Ψ: {final_psi:.4f}")
        print(f"    Catalyst sensitivity: {catalyst_sensitivity:.4f}")
        print(f"    Transition detected: {transition_detected}")
        print(f"    Phenotype: {signature.phenotype}")
    
    # Also run original model for comparison
    print(f"\n{'='*60}")
    print("ABLATION: original_model")
    print(f"{'='*60}")
    
    original_model = StatefulTransformerResearch(
        vocab_size=vocab_size,
        d_model=128,
        n_heads=4,
        num_layers=6,
        dim_feedforward=256,
        max_seq_len=seq_len,
        state_dim=128,
        state_update_rate=0.05,
        enable_introspection=True,
        introspection_vocab_size=128,
        enable_symbolic=True,
        num_predicates=24,
        enable_meta_attention=True,
        enable_multiscale_memory=True,
        fast_state_dim=64,
        medium_state_dim=128,
        slow_state_dim=64,
    ).to(device)
    
    optimizer = torch.optim.AdamW(original_model.parameters(), lr=2e-4, weight_decay=0.01)
    
    psi_history = []
    pre_catalyst_psi = []
    post_catalyst_psi = []
    state_norms = []
    global_step = 0
    
    for epoch in range(epochs):
        if epoch == catalyst_epoch:
            print(f"\n⚡ CATALYST at epoch {epoch}")
            original_model.state_update_rate = 0.10
        
        for batch in loader:
            losses = train_step(
                original_model, batch, optimizer, device,
                enable_introspection=True,
                enable_meta_attention=True,
            )
            
            if global_step % 10 == 0:
                state = original_model.self_state.detach().cpu().numpy()
                psi = compute_psi(state)
                psi_history.append(psi)
                state_norms.append(np.linalg.norm(state))
                
                if epoch < catalyst_epoch:
                    pre_catalyst_psi.append(psi)
                else:
                    post_catalyst_psi.append(psi)
            
            global_step += 1
        
        if use_original_model := True:
            original_model.update_medium_state()
            if (epoch + 1) % 5 == 0:
                original_model.update_slow_state()
        
        if (epoch + 1) % 100 == 0:
            print(f"  Epoch {epoch+1}: Ψ = {psi_history[-1]:.4f}")
    
    baseline_psi = np.mean(pre_catalyst_psi) if pre_catalyst_psi else 0
    final_psi = np.mean(post_catalyst_psi[-100:]) if len(post_catalyst_psi) >= 100 else np.mean(post_catalyst_psi)
    catalyst_sensitivity = abs(final_psi - baseline_psi)
    
    transition_detected = False
    transition_magnitude = 0
    if len(pre_catalyst_psi) > 0 and len(post_catalyst_psi) > 0:
        pre_max = max(pre_catalyst_psi)
        post_max = max(post_catalyst_psi)
        if post_max - pre_max > 0.1:
            transition_detected = True
            transition_magnitude = post_max - pre_max
    
    original_signature = PhenotypeSignature(
        name="original_model",
        initial_psi=psi_history[0] if psi_history else 0,
        baseline_psi=baseline_psi,
        baseline_variance=np.var(pre_catalyst_psi) if pre_catalyst_psi else 0,
        catalyst_sensitivity=catalyst_sensitivity,
        transition_detected=transition_detected,
        transition_magnitude=transition_magnitude,
        recovery_speed=0,
        recovery_quality=0,
        narrative_coherence=0,
        field_synchrony=0,
        state_norm_mean=np.mean(state_norms),
        state_norm_variance=np.var(state_norms),
        phenotype="phase_driven" if catalyst_sensitivity > 0.1 else "intermediate",
    )
    
    results["original_model"] = original_signature
    
    print(f"\n  Results for original_model:")
    print(f"    Baseline Ψ: {baseline_psi:.4f}")
    print(f"    Final Ψ: {final_psi:.4f}")
    print(f"    Catalyst sensitivity: {catalyst_sensitivity:.4f}")
    print(f"    Transition detected: {transition_detected}")
    print(f"    Phenotype: {original_signature.phenotype}")
    
    # Save results
    with open(save_dir / "ablation_results.json", "w") as f:
        json.dump(make_serializable({k: asdict(v) for k, v in results.items()}), f, indent=2)
    
    return results


# ============================================================
# Experiment 2: Coupling Variations
# ============================================================
def run_coupling_experiments(
    device: torch.device,
    epochs: int = 400,
    save_dir: Path = Path("logs/coupling"),
) -> Dict[str, Dict]:
    """
    Explore how different coupling configurations affect phenotype.
    
    Variations:
    1. Symmetric coupling (baseline)
    2. Hierarchical coupling (unidirectional influence)
    3. Competitive coupling (inhibitory)
    4. Asymmetric coupling (custom weights)
    5. Coupling strength gradient (0.01 to 0.5)
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    vocab_size = 64
    seq_len = 32
    dataset = ConcatDataset([
        RecursiveIdentityDataset(400, seq_len, vocab_size, "identity_tracking"),
        RecursiveIdentityDataset(400, seq_len, vocab_size, "recursive_transform"),
        MetaPredictionDataset(200, seq_len, vocab_size),
    ])
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Coupling type experiments
    coupling_types = ["symmetric", "hierarchical", "competitive"]
    
    for coupling_type in coupling_types:
        print(f"\n{'='*60}")
        print(f"COUPLING TYPE: {coupling_type}")
        print(f"{'='*60}")
        
        model = RecursiveStateV2(
            vocab_size=vocab_size,
            d_model=128,
            n_heads=4,
            num_layers=6,
            dim_feedforward=256,
            max_seq_len=seq_len,
            state_dim=128,
            enable_closed_loop=True,
            enable_multi_field=True,
            num_fields=3,
            coupling_strength=0.1,
            enable_counterfactual=False,
        ).to(device)
        
        # Set coupling type - ensure new weights are on the correct device
        model.coupled_fields.coupling_type = coupling_type
        new_weights = model.coupled_fields._init_coupling_matrix(3, coupling_type)
        model.coupled_fields.coupling_weights.data = new_weights.to(device)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        
        psi_history = []
        synchrony_history = []
        hierarchy_history = []
        
        for epoch in range(epochs):
            if epoch == 200:
                model.state_update_rate = 0.10
            
            for batch in loader:
                input_ids, targets = [t.to(device) for t in batch]
                optimizer.zero_grad()
                outputs = model(input_ids)
                loss = F.cross_entropy(
                    outputs["logits"].reshape(-1, vocab_size),
                    targets.reshape(-1)
                )
                loss.backward()
                optimizer.step()
                model.update_persistent_state(outputs["state_hidden"])
            
            psi = compute_psi(model.self_state.detach().cpu().numpy())
            psi_history.append(psi)
            
            metrics = model.coupled_fields.get_binding_metrics()
            synchrony_history.append(metrics.get("mean_synchrony", 0))
            hierarchy_history.append(metrics.get("hierarchy_ratio", 1))
        
        results[coupling_type] = {
            "final_psi": psi_history[-1],
            "max_psi": max(psi_history),
            "final_synchrony": synchrony_history[-1] if synchrony_history else 0,
            "final_hierarchy": hierarchy_history[-1] if hierarchy_history else 1,
            "psi_history": psi_history,
        }
        
        print(f"  Final Ψ: {psi_history[-1]:.4f}")
        print(f"  Max Ψ: {max(psi_history):.4f}")
        print(f"  Final synchrony: {synchrony_history[-1]:.4f}")
        print(f"  Final hierarchy ratio: {hierarchy_history[-1]:.2f}")
    
    # Coupling strength gradient
    print(f"\n{'='*60}")
    print("COUPLING STRENGTH GRADIENT")
    print(f"{'='*60}")
    
    strengths = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
    strength_results = {}
    
    for strength in strengths:
        print(f"\n  Testing coupling strength: {strength}")
        
        model = RecursiveStateV2(
            vocab_size=vocab_size,
            d_model=128,
            n_heads=4,
            num_layers=6,
            dim_feedforward=256,
            max_seq_len=seq_len,
            state_dim=128,
            enable_closed_loop=True,
            enable_multi_field=True,
            num_fields=3,
            coupling_strength=strength,
            enable_counterfactual=False,
        ).to(device)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        
        psi_history = []
        
        for epoch in range(epochs):
            if epoch == 200:
                model.state_update_rate = 0.10
            
            for batch in loader:
                input_ids, targets = [t.to(device) for t in batch]
                optimizer.zero_grad()
                outputs = model(input_ids)
                loss = F.cross_entropy(
                    outputs["logits"].reshape(-1, vocab_size),
                    targets.reshape(-1)
                )
                loss.backward()
                optimizer.step()
                model.update_persistent_state(outputs["state_hidden"])
            
            psi = compute_psi(model.self_state.detach().cpu().numpy())
            psi_history.append(psi)
        
        strength_results[strength] = {
            "final_psi": psi_history[-1],
            "max_psi": max(psi_history),
            "psi_variance": np.var(psi_history),
        }
        
        print(f"    Final Ψ: {psi_history[-1]:.4f}, Max: {max(psi_history):.4f}")
    
    results["strength_gradient"] = strength_results
    
    with open(save_dir / "coupling_results.json", "w") as f:
        json.dump(make_serializable(results), f, indent=2)
    
    return results


# ============================================================
# Experiment 3: Spontaneous Transition Detection
# ============================================================
def detect_spontaneous_transitions(
    device: torch.device,
    epochs: int = 1000,
    save_dir: Path = Path("logs/spontaneous"),
) -> Dict[str, any]:
    """
    The golden question: Does the system ever jump to a new regime
    without external catalyst?
    
    Run both phenotypes for extended periods without catalyst
    and monitor for spontaneous transitions.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    
    results = {
        "original": {"spontaneous_transitions": [], "psi_history": []},
        "v2": {"spontaneous_transitions": [], "psi_history": []},
    }
    
    vocab_size = 64
    seq_len = 32
    dataset = ConcatDataset([
        RecursiveIdentityDataset(400, seq_len, vocab_size, "identity_tracking"),
        RecursiveIdentityDataset(400, seq_len, vocab_size, "recursive_transform"),
        MetaPredictionDataset(200, seq_len, vocab_size),
    ])
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Test original model (no catalyst)
    print(f"\n{'='*60}")
    print("SPONTANEOUS TRANSITION TEST: Original Model")
    print("NO CATALYST APPLIED")
    print(f"{'='*60}")
    
    original_model = StatefulTransformerResearch(
        vocab_size=vocab_size,
        d_model=128,
        n_heads=4,
        num_layers=6,
        dim_feedforward=256,
        max_seq_len=seq_len,
        state_dim=128,
        state_update_rate=0.05,  # Never changed
        enable_introspection=True,
        introspection_vocab_size=128,
        enable_symbolic=True,
        num_predicates=24,
        enable_meta_attention=True,
        enable_multiscale_memory=True,
        fast_state_dim=64,
        medium_state_dim=128,
        slow_state_dim=64,
    ).to(device)
    
    optimizer = torch.optim.AdamW(original_model.parameters(), lr=2e-4, weight_decay=0.01)
    
    psi_history = []
    phase_history = []
    global_step = 0
    
    for epoch in range(epochs):
        for batch in loader:
            losses = train_step(
                original_model, batch, optimizer, device,
                enable_introspection=True,
                enable_meta_attention=True,
            )
            
            if global_step % 10 == 0:
                psi = compute_psi(original_model.self_state.detach().cpu().numpy())
                psi_history.append(psi)
                
                # Determine phase
                if psi < 0.3:
                    phase = "sub-threshold"
                elif psi < 0.5:
                    phase = "marginal"
                elif psi < 0.7:
                    phase = "recursive"
                else:
                    phase = "saturated"
                phase_history.append(phase)
                
                # Detect transition
                if len(phase_history) >= 2 and phase_history[-1] != phase_history[-2]:
                    results["original"]["spontaneous_transitions"].append({
                        "step": global_step,
                        "from_phase": phase_history[-2],
                        "to_phase": phase_history[-1],
                        "psi": psi,
                    })
                    print(f"  Step {global_step}: {phase_history[-2]} → {phase_history[-1]} (Ψ={psi:.4f})")
            
            global_step += 1
        
        original_model.update_medium_state()
        if (epoch + 1) % 5 == 0:
            original_model.update_slow_state()
        
        if (epoch + 1) % 200 == 0:
            print(f"  Epoch {epoch+1}: Ψ = {psi_history[-1]:.4f}, Phase = {phase_history[-1]}")
    
    results["original"]["psi_history"] = psi_history
    results["original"]["final_phase"] = phase_history[-1] if phase_history else "unknown"
    results["original"]["max_psi"] = max(psi_history) if psi_history else 0
    results["original"]["reached_recursive"] = any(p in ["recursive", "saturated"] for p in phase_history)
    
    print(f"\n  Original model summary:")
    print(f"    Spontaneous transitions: {len(results['original']['spontaneous_transitions'])}")
    print(f"    Max Ψ reached: {results['original']['max_psi']:.4f}")
    print(f"    Reached recursive regime: {results['original']['reached_recursive']}")
    
    # Test V2 model (no catalyst)
    print(f"\n{'='*60}")
    print("SPONTANEOUS TRANSITION TEST: V2 Model")
    print("NO CATALYST APPLIED")
    print(f"{'='*60}")
    
    v2_model = RecursiveStateV2(
        vocab_size=vocab_size,
        d_model=128,
        n_heads=4,
        num_layers=6,
        dim_feedforward=256,
        max_seq_len=seq_len,
        state_dim=128,
        enable_closed_loop=True,
        enable_multi_field=True,
        num_fields=3,
        coupling_strength=0.1,
        enable_counterfactual=False,
    ).to(device)
    
    # Keep state_update_rate at 0.05 - NO CATALYST
    
    optimizer = torch.optim.AdamW(v2_model.parameters(), lr=2e-4, weight_decay=0.01)
    
    psi_history = []
    phase_history = []
    global_step = 0
    
    for epoch in range(epochs):
        for batch in loader:
            input_ids, targets = [t.to(device) for t in batch]
            optimizer.zero_grad()
            outputs = v2_model(input_ids)
            loss = F.cross_entropy(
                outputs["logits"].reshape(-1, vocab_size),
                targets.reshape(-1)
            )
            loss.backward()
            optimizer.step()
            
            feedback = outputs.get("narrative_feedback", None)
            v2_model.update_persistent_state(outputs["state_hidden"], feedback)
            
            if global_step % 10 == 0:
                psi = compute_psi(v2_model.self_state.detach().cpu().numpy())
                psi_history.append(psi)
                
                if psi < 0.3:
                    phase = "sub-threshold"
                elif psi < 0.5:
                    phase = "marginal"
                elif psi < 0.7:
                    phase = "recursive"
                else:
                    phase = "saturated"
                phase_history.append(phase)
                
                if len(phase_history) >= 2 and phase_history[-1] != phase_history[-2]:
                    results["v2"]["spontaneous_transitions"].append({
                        "step": global_step,
                        "from_phase": phase_history[-2],
                        "to_phase": phase_history[-1],
                        "psi": psi,
                    })
                    print(f"  Step {global_step}: {phase_history[-2]} → {phase_history[-1]} (Ψ={psi:.4f})")
            
            global_step += 1
        
        if (epoch + 1) % 200 == 0:
            print(f"  Epoch {epoch+1}: Ψ = {psi_history[-1]:.4f}, Phase = {phase_history[-1]}")
    
    results["v2"]["psi_history"] = psi_history
    results["v2"]["final_phase"] = phase_history[-1] if phase_history else "unknown"
    results["v2"]["max_psi"] = max(psi_history) if psi_history else 0
    results["v2"]["reached_recursive"] = any(p in ["recursive", "saturated"] for p in phase_history)
    
    print(f"\n  V2 model summary:")
    print(f"    Spontaneous transitions: {len(results['v2']['spontaneous_transitions'])}")
    print(f"    Max Ψ reached: {results['v2']['max_psi']:.4f}")
    print(f"    Reached recursive regime: {results['v2']['reached_recursive']}")
    
    # Save results
    save_results = {
        "original": {
            "spontaneous_transitions": results["original"]["spontaneous_transitions"],
            "final_phase": results["original"]["final_phase"],
            "max_psi": results["original"]["max_psi"],
            "reached_recursive": results["original"]["reached_recursive"],
            "num_transitions": len(results["original"]["spontaneous_transitions"]),
        },
        "v2": {
            "spontaneous_transitions": results["v2"]["spontaneous_transitions"],
            "final_phase": results["v2"]["final_phase"],
            "max_psi": results["v2"]["max_psi"],
            "reached_recursive": results["v2"]["reached_recursive"],
            "num_transitions": len(results["v2"]["spontaneous_transitions"]),
        },
    }
    
    with open(save_dir / "spontaneous_results.json", "w") as f:
        json.dump(make_serializable(save_results), f, indent=2)
    
    return results


# ============================================================
# Experiment 4: Energy Cost of Coherence
# ============================================================
def measure_coherence_energy(
    device: torch.device,
    epochs: int = 500,
    save_dir: Path = Path("logs/energy"),
) -> Dict[str, any]:
    """
    Measure the computational cost of maintaining coherence.
    
    Hypothesis: Homeostatic systems (V2) may require more energy
    to maintain their stable high-Ψ state.
    
    Metrics:
    - Gradient magnitude over training
    - State update magnitude
    - Loss trajectory
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    vocab_size = 64
    seq_len = 32
    dataset = ConcatDataset([
        RecursiveIdentityDataset(400, seq_len, vocab_size, "identity_tracking"),
        RecursiveIdentityDataset(400, seq_len, vocab_size, "recursive_transform"),
        MetaPredictionDataset(200, seq_len, vocab_size),
    ])
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    for model_type in ["original", "v2"]:
        print(f"\n{'='*60}")
        print(f"ENERGY MEASUREMENT: {model_type}")
        print(f"{'='*60}")
        
        if model_type == "original":
            model = StatefulTransformerResearch(
                vocab_size=vocab_size,
                d_model=128,
                n_heads=4,
                num_layers=6,
                dim_feedforward=256,
                max_seq_len=seq_len,
                state_dim=128,
                state_update_rate=0.05,
                enable_introspection=True,
                introspection_vocab_size=128,
                enable_symbolic=True,
                num_predicates=24,
                enable_meta_attention=True,
                enable_multiscale_memory=True,
                fast_state_dim=64,
                medium_state_dim=128,
                slow_state_dim=64,
            ).to(device)
        else:
            model = RecursiveStateV2(
                vocab_size=vocab_size,
                d_model=128,
                n_heads=4,
                num_layers=6,
                dim_feedforward=256,
                max_seq_len=seq_len,
                state_dim=128,
                enable_closed_loop=True,
                enable_multi_field=True,
                num_fields=3,
                coupling_strength=0.1,
                enable_counterfactual=False,
            ).to(device)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
        
        loss_history = []
        gradient_norms = []
        state_update_magnitudes = []
        psi_history = []
        
        global_step = 0
        
        for epoch in range(epochs):
            if epoch == 300:
                model.state_update_rate = 0.10
            
            for batch in loader:
                prev_state = model.self_state.clone()
                
                if model_type == "original":
                    losses = train_step(
                        model, batch, optimizer, device,
                        enable_introspection=True,
                        enable_meta_attention=True,
                    )
                    loss = losses['total_loss']
                else:
                    input_ids, targets = [t.to(device) for t in batch]
                    optimizer.zero_grad()
                    outputs = model(input_ids)
                    loss_tensor = F.cross_entropy(
                        outputs["logits"].reshape(-1, vocab_size),
                        targets.reshape(-1)
                    )
                    loss_tensor.backward()
                    
                    # Measure gradient norm before step
                    total_norm = 0
                    for p in model.parameters():
                        if p.grad is not None:
                            total_norm += p.grad.data.norm(2).item() ** 2
                    total_norm = total_norm ** 0.5
                    gradient_norms.append(total_norm)
                    
                    optimizer.step()
                    
                    feedback = outputs.get("narrative_feedback", None)
                    model.update_persistent_state(outputs["state_hidden"], feedback)
                    
                    loss = loss_tensor.item()
                
                # Measure state update magnitude
                state_delta = (model.self_state - prev_state).norm().item()
                state_update_magnitudes.append(state_delta)
                
                loss_history.append(loss)
                
                if global_step % 10 == 0:
                    psi = compute_psi(model.self_state.detach().cpu().numpy())
                    psi_history.append(psi)
                
                global_step += 1
            
            if model_type == "original":
                model.update_medium_state()
                if (epoch + 1) % 5 == 0:
                    model.update_slow_state()
            
            if (epoch + 1) % 100 == 0:
                print(f"  Epoch {epoch+1}: Loss={np.mean(loss_history[-100:]):.4f}, Ψ={psi_history[-1]:.4f}")
        
        results[model_type] = {
            "mean_loss": float(np.mean(loss_history)),
            "final_loss": float(np.mean(loss_history[-100:])),
            "mean_state_update": float(np.mean(state_update_magnitudes)),
            "state_update_variance": float(np.var(state_update_magnitudes)),
            "final_psi": psi_history[-1] if psi_history else 0,
            "mean_gradient_norm": float(np.mean(gradient_norms)) if gradient_norms else 0,
        }
        
        print(f"\n  {model_type} energy summary:")
        print(f"    Mean loss: {results[model_type]['mean_loss']:.4f}")
        print(f"    Mean state update magnitude: {results[model_type]['mean_state_update']:.6f}")
        print(f"    Final Ψ: {results[model_type]['final_psi']:.4f}")
    
    # Compare
    print(f"\n{'='*60}")
    print("ENERGY COMPARISON")
    print(f"{'='*60}")
    print(f"  Original model state update: {results['original']['mean_state_update']:.6f}")
    print(f"  V2 model state update: {results['v2']['mean_state_update']:.6f}")
    print(f"  Ratio (V2/Original): {results['v2']['mean_state_update'] / (results['original']['mean_state_update'] + 1e-9):.2f}x")
    
    with open(save_dir / "energy_results.json", "w") as f:
        json.dump(make_serializable(results), f, indent=2)
    
    return results


# ============================================================
# Main Experiment Runner
# ============================================================
def run_all_phenotype_experiments(
    save_dir: str = "logs/phenotype_study",
    device: str = None,
    skip_ablation: bool = False,
):
    """Run the complete phenotype exploration suite."""
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 70)
    print("COMPUTATIONAL PHENOTYPE EXPLORATION")
    print("=" * 70)
    print(f"\nDevice: {device}")
    
    # GPU info if available
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    all_results = {}
    
    # Experiment 1: Ablation
    if not skip_ablation:
        print("\n\n" + "#" * 70)
        print("# EXPERIMENT 1: ABLATION STUDY")
        print("#" * 70)
        ablation_results = run_ablation_study(device, epochs=500, save_dir=save_path / "ablation")
        all_results["ablation"] = {k: asdict(v) for k, v in ablation_results.items()}
    else:
        print("\n\n" + "#" * 70)
        print("# EXPERIMENT 1: ABLATION STUDY (SKIPPED)")
        print("#" * 70)
    
    # Experiment 2: Coupling
    print("\n\n" + "#" * 70)
    print("# EXPERIMENT 2: COUPLING VARIATIONS")
    print("#" * 70)
    coupling_results = run_coupling_experiments(device, epochs=400, save_dir=save_path / "coupling")
    all_results["coupling"] = coupling_results
    
    # Experiment 3: Spontaneous transitions
    print("\n\n" + "#" * 70)
    print("# EXPERIMENT 3: SPONTANEOUS TRANSITION DETECTION")
    print("#" * 70)
    spontaneous_results = detect_spontaneous_transitions(device, epochs=1000, save_dir=save_path / "spontaneous")
    all_results["spontaneous"] = {
        "original": {
            "num_transitions": len(spontaneous_results["original"]["spontaneous_transitions"]),
            "max_psi": spontaneous_results["original"]["max_psi"],
            "reached_recursive": spontaneous_results["original"]["reached_recursive"],
        },
        "v2": {
            "num_transitions": len(spontaneous_results["v2"]["spontaneous_transitions"]),
            "max_psi": spontaneous_results["v2"]["max_psi"],
            "reached_recursive": spontaneous_results["v2"]["reached_recursive"],
        },
    }
    
    # Experiment 4: Energy cost
    print("\n\n" + "#" * 70)
    print("# EXPERIMENT 4: ENERGY COST OF COHERENCE")
    print("#" * 70)
    energy_results = measure_coherence_energy(device, epochs=500, save_dir=save_path / "energy")
    all_results["energy"] = energy_results
    
    # Summary
    print("\n\n" + "=" * 70)
    print("PHENOTYPE EXPLORATION COMPLETE")
    print("=" * 70)
    
    if not skip_ablation:
        print("\n--- ABLATION SUMMARY ---")
        for name, sig in ablation_results.items():
            print(f"  {name}: {sig.phenotype} (baseline Ψ={sig.baseline_psi:.3f}, sensitivity={sig.catalyst_sensitivity:.3f})")
    else:
        print("\n--- ABLATION SUMMARY ---")
        print("  (Skipped)")
    
    print("\n--- SPONTANEOUS TRANSITION SUMMARY ---")
    print(f"  Original: {all_results['spontaneous']['original']['num_transitions']} transitions, " +
          f"reached recursive: {all_results['spontaneous']['original']['reached_recursive']}")
    print(f"  V2: {all_results['spontaneous']['v2']['num_transitions']} transitions, " +
          f"reached recursive: {all_results['spontaneous']['v2']['reached_recursive']}")
    
    print("\n--- ENERGY SUMMARY ---")
    print(f"  Original mean state update: {energy_results['original']['mean_state_update']:.6f}")
    print(f"  V2 mean state update: {energy_results['v2']['mean_state_update']:.6f}")
    
    # Save comprehensive results
    with open(save_path / "phenotype_study_results.json", "w") as f:
        json.dump(make_serializable(all_results), f, indent=2)
    
    print(f"\nResults saved to {save_path}")
    
    return all_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Phenotype Exploration Experiments")
    parser.add_argument("--save-dir", type=str, default="logs/phenotype_study")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--experiment", type=str, default="all",
                       choices=["all", "ablation", "coupling", "spontaneous", "energy"])
    parser.add_argument("--skip-ablation", action="store_true",
                       help="Skip experiment 1 (ablation study) when running all experiments")
    
    args = parser.parse_args()
    
    device = torch.device(args.device if args.device else 
                         ("cuda" if torch.cuda.is_available() else "cpu"))
    
    if args.experiment == "all":
        run_all_phenotype_experiments(args.save_dir, args.device, skip_ablation=args.skip_ablation)
    elif args.experiment == "ablation":
        run_ablation_study(device, save_dir=Path(args.save_dir) / "ablation")
    elif args.experiment == "coupling":
        run_coupling_experiments(device, save_dir=Path(args.save_dir) / "coupling")
    elif args.experiment == "spontaneous":
        detect_spontaneous_transitions(device, save_dir=Path(args.save_dir) / "spontaneous")
    elif args.experiment == "energy":
        measure_coherence_energy(device, save_dir=Path(args.save_dir) / "energy")
