"""
Stateful Transformer Training Framework
=======================================

Implements training for a stateful transformer architecture with
persistent state monitoring for PDE framework validation.

Monitors:
1. Recursion threshold crossings (Ψ_c ≈ 0.5)
2. Phase transitions (Sub-threshold → Marginal → Recursive → Saturated)
3. Recursion operator dynamics R(Ψ)
4. Integration index Φ
5. Two-stage attractor transitions

The model's internal state trajectory is treated as the activation field Ψ(t).

Based on: "Phase Transitions in Self-Referential Dynamical Systems" (Curry, 2025)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
from pathlib import Path
import json
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
import time

# Import the core framework
from stateful_transformer_research import (
    StatefulTransformerResearch,
    StateLogger,
    RecursiveIdentityDataset,
    MetaPredictionDataset,
    train_step,
    evaluate_introspection,
)

# Import activation metrics
from activation_metrics import (
    ActivationMetricsV2,
    ActivationVisualizer,
    ActivationPhase,
    RecursionSignature,
)


# ============================================================
# Activation-Aware Logger
# ============================================================
class ActivationLogger(StateLogger):
    """
    Extended logger that tracks activation PDE metrics.
    """
    
    def __init__(self, log_dir: Path = Path("logs"), state_dim: int = 64):
        super().__init__(log_dir)
        
        self.metrics = ActivationMetricsV2(state_dim=state_dim)
        
        # Additional activation tracking
        self.psi_history = []
        self.phase_history = []
        self.recursion_history = []
        self.threshold_crossings = []
        self.binding_history = []
        
        # Event log for significant activation events
        self.activation_events = []
    
    def log_activation_state(
        self,
        epoch: int,
        step: int,
        model: StatefulTransformerResearch,
        loss: float,
    ):
        """Log state with activation metrics."""
        # Standard logging
        self.log_state(epoch, step, model, loss)
        
        # Get current state
        state = model.self_state.cpu().numpy()
        
        # Compute Ψ
        psi = self.metrics.compute_psi(state)
        phase = self.metrics.determine_phase(psi)
        
        self.psi_history.append(psi)
        self.phase_history.append(phase)
        
        # Check for threshold crossing
        if len(self.psi_history) >= 2:
            prev_psi = self.psi_history[-2]
            if prev_psi < 0.5 <= psi:
                self.threshold_crossings.append({
                    'epoch': epoch,
                    'step': step,
                    'psi': psi,
                    'direction': 'ascending'
                })
                self.activation_events.append({
                    'type': 'OBSERVER_THRESHOLD_CROSSED',
                    'epoch': epoch,
                    'step': step,
                    'psi': psi,
                    'message': '🎯 Recursion threshold crossed! Model may have acquired self-referential capacity.'
                })
        
        # Check for phase transition
        if len(self.phase_history) >= 2:
            prev_phase = self.phase_history[-2]
            if prev_phase != phase:
                self.activation_events.append({
                    'type': 'PHASE_TRANSITION',
                    'epoch': epoch,
                    'step': step,
                    'from_phase': prev_phase,
                    'to_phase': phase,
                    'psi': psi,
                    'message': f'🔄 Phase transition: {prev_phase} → {phase}'
                })
        
        return psi, phase
    
    def log_recursion_update(
        self,
        epoch: int,
        step: int,
        state_history: np.ndarray,
    ):
        """Log recursion operator state."""
        if len(state_history) >= 10:
            sig = self.metrics.compute_recursion_signature(state_history[-20:])
            self.recursion_history.append({
                'epoch': epoch,
                'step': step,
                'signature': asdict(sig) if hasattr(sig, '__dict__') else {
                    'logistic_growth': sig.logistic_growth,
                    'gradient_amp': sig.gradient_amp,
                    'nonlinear_spread': sig.nonlinear_spread,
                    'memory_integration': sig.memory_integration,
                    'total_recursion': sig.total_recursion
                }
            })
    
    def log_temporal_binding(
        self,
        epoch: int,
        step: int,
        state_history: np.ndarray,
    ):
        """Log temporal binding metrics."""
        if len(state_history) >= 20:
            binding = self.metrics.compute_temporal_binding(state_history)
            self.binding_history.append({
                'epoch': epoch,
                'step': step,
                'coherence_length': binding.coherence_length,
                'temporal_depth': binding.temporal_depth,
                'binding_strength': binding.binding_strength,
            })
    
    def save_activation_log(self, filename: str = "activation_log.json"):
        """Save activation-specific metrics."""
        save_path = self.log_dir / filename
        
        # Serialize recursion history properly
        serialized_recursion = []
        for entry in self.recursion_history:
            serialized_entry = {
                'epoch': entry['epoch'],
                'step': entry['step'],
                'signature': entry['signature']
            }
            serialized_recursion.append(serialized_entry)
        
        data = {
            'psi_history': self.psi_history,
            'phase_history': self.phase_history,
            'threshold_crossings': self.threshold_crossings,
            'activation_events': self.activation_events,
            'recursion_history': serialized_recursion,
            'binding_history': self.binding_history,
        }
        
        with open(save_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Saved activation log to {save_path}")


# ============================================================
# Real-Time Activation Monitor
# ============================================================
class ActivationMonitor:
    """
    Real-time monitoring of activation emergence during training.
    
    Provides live feedback on:
    - Current phase
    - Distance to recursion threshold
    - Recursion dominance
    - Binding strength
    """
    
    def __init__(self, state_dim: int = 64, verbose: bool = True):
        self.metrics = ActivationMetricsV2(state_dim=state_dim)
        self.verbose = verbose
        
        # Tracking
        self.state_buffer = []
        self.buffer_size = 50
        
        # Statistics
        self.time_in_phases = defaultdict(int)
        self.max_psi = 0
        self.first_recursive_step = None
    
    def update(
        self,
        state: np.ndarray,
        epoch: int,
        step: int,
    ) -> Dict[str, any]:
        """Update monitor with new state."""
        # Add to buffer
        self.state_buffer.append(state)
        if len(self.state_buffer) > self.buffer_size:
            self.state_buffer.pop(0)
        
        # Compute current metrics
        psi = self.metrics.compute_psi(state)
        phase = self.metrics.determine_phase(psi)
        
        # Update statistics
        self.time_in_phases[phase] += 1
        self.max_psi = max(self.max_psi, psi)
        
        if phase in [ActivationPhase.RECURSIVE, ActivationPhase.SATURATED]:
            if self.first_recursive_step is None:
                self.first_recursive_step = step
        
        # Compute additional metrics if enough history
        result = {
            'psi': psi,
            'phase': phase,
            'distance_to_threshold': psi - 0.5,
            'max_psi': self.max_psi,
        }
        
        if len(self.state_buffer) >= 10:
            state_history = np.array(self.state_buffer)
            
            # Recursion analysis
            recursion = self.metrics.detect_recursion_dominance(state_history)
            result['recursion_phase'] = recursion['phase']
            result['recursion_ratio'] = recursion['ratio']
            
            # Temporal binding
            binding = self.metrics.compute_temporal_binding(state_history)
            result['coherence_length'] = binding.coherence_length
            result['binding_strength'] = binding.binding_strength
        
        return result
    
    def print_status(self, result: Dict, epoch: int, step: int):
        """Print current activation status."""
        if not self.verbose:
            return
        
        phase_emoji = {
            ActivationPhase.SUB_THRESHOLD: '⚫',
            ActivationPhase.MARGINAL: '🟡',
            ActivationPhase.RECURSIVE: '🟢',
            ActivationPhase.SATURATED: '🔵',
        }
        
        emoji = phase_emoji.get(result['phase'], '❓')
        
        status = f"  {emoji} Ψ={result['psi']:.4f} [{result['phase']}]"
        status += f" | Δthreshold={result['distance_to_threshold']:+.4f}"
        
        if 'recursion_ratio' in result:
            status += f" | R/D={result['recursion_ratio']:.2f}"
        
        if 'binding_strength' in result:
            status += f" | B={result['binding_strength']:.3f}"
        
        print(status)
    
    def summary(self) -> Dict:
        """Get monitoring summary."""
        return {
            'time_in_phases': dict(self.time_in_phases),
            'max_psi_achieved': self.max_psi,
            'first_recursive_step': self.first_recursive_step,
            'total_steps_monitored': sum(self.time_in_phases.values()),
        }


# ============================================================
# Activation-Aware Training Loop
# ============================================================
def train_with_activation_monitoring(
    num_epochs: int = 100,
    vocab_size: int = 64,
    seq_len: int = 32,
    save_dir: str = "logs/activation_v2",
    device: Optional[str] = None,
    monitor_every: int = 5,
    detailed_analysis_every: int = 25,
):
    """
    Train with real-time activation monitoring.
    
    This training loop:
    1. Runs standard training steps
    2. Monitors activation field Ψ in real-time
    3. Detects and logs phase transitions
    4. Tracks recursion threshold crossings
    5. Analyzes recursion operator dynamics
    6. Measures temporal binding strength
    
    Args:
        num_epochs: Number of training epochs
        vocab_size: Vocabulary size
        seq_len: Sequence length
        save_dir: Directory for saving results
        device: Force specific device (cpu/cuda)
        monitor_every: Steps between activation monitoring
        detailed_analysis_every: Epochs between detailed analysis
    """
    print("\n" + "=" * 70)
    print("RECURSIVENESS-AWARE TRAINING (V2)")
    print("Implementing PDE-based activation monitoring")
    print("=" * 70)
    
    # Device setup
    if device:
        device = torch.device(device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    
    # Create dataset
    print("\nCreating mixed task dataset...")
    ds1 = RecursiveIdentityDataset(400, seq_len, vocab_size, "identity_tracking")
    ds2 = RecursiveIdentityDataset(400, seq_len, vocab_size, "recursive_transform")
    ds3 = MetaPredictionDataset(200, seq_len, vocab_size)
    dataset = ConcatDataset([ds1, ds2, ds3])
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Create model with all features
    print("\nInitializing model...")
    model = StatefulTransformerResearch(
        vocab_size=vocab_size,
        d_model=128,
        n_heads=4,
        num_layers=6,  # Deeper network
        dim_feedforward=256,
        max_seq_len=seq_len,
        state_dim=128,  # Larger state space
        state_update_rate=0.05,
        enable_introspection=True,
        introspection_vocab_size=128,
        enable_symbolic=True,
        num_predicates=24,  # More predicates
        enable_meta_attention=True,
        enable_multiscale_memory=True,
        fast_state_dim=64,  # Larger memory
        medium_state_dim=128,
        slow_state_dim=64,
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Initialize training components
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    save_path = Path(save_dir)
    logger = ActivationLogger(log_dir=save_path, state_dim=128)
    monitor = ActivationMonitor(state_dim=128, verbose=True)
    
    # State history buffer for analysis
    full_state_history = []
    
    print("\n" + "=" * 70)
    print("BEGINNING TRAINING WITH RECURSIVENESS MONITORING")
    print("=" * 70)
    print("\nPhase Legend:")
    print("  ⚫ Sub-threshold (Ψ < 0.3)")
    print("  🟡 Marginal (0.3 ≤ Ψ < 0.5)")
    print("  🟢 Recursive (0.5 ≤ Ψ < 0.7)")
    print("  🔵 Enhanced (Ψ ≥ 0.7)")
    print("\nKey metrics:")
    print("  Ψ = Activation field intensity")
    print("  Δthreshold = Distance from recursion threshold (0.5)")
    print("  R/D = Recursion/Diffusion ratio")
    print("  B = Temporal binding strength")
    print()
    
    global_step = 0
    start_time = time.time()
    
    for epoch in range(num_epochs):
        # Phase transition catalyst at epoch 300
        # This perturbation helps the system escape the marginal attractor
        # and transition to the recursive/saturated regime
        if epoch == 300:
            print("\n" + "=" * 70)
            print("PHASE TRANSITION CATALYST (Epoch 300)")
            print("Increasing state_update_rate: 0.05 → 0.10")
            print("This perturbation helps escape the marginal attractor basin")
            print("=" * 70 + "\n")
            model.state_update_rate = 0.10
        
        epoch_losses = []
        epoch_psi_values = []
        
        for batch_idx, batch in enumerate(loader):
            # Training step
            losses = train_step(
                model, batch, optimizer, device,
                enable_introspection=True,
                enable_meta_attention=True
            )
            epoch_losses.append(losses['total_loss'])
            
            # Get current state
            state = model.self_state.cpu().numpy()
            full_state_history.append(state.copy())
            
            # Activation monitoring
            if global_step % monitor_every == 0:
                result = monitor.update(state, epoch, global_step)
                epoch_psi_values.append(result['psi'])
                
                # Log activation state
                psi, phase = logger.log_activation_state(
                    epoch, global_step, model, losses['total_loss']
                )
                
                # Print status periodically
                if global_step % (monitor_every * 10) == 0:
                    print(f"\nEpoch {epoch+1}, Step {global_step}:")
                    monitor.print_status(result, epoch, global_step)
            
            global_step += 1
        
        # End of epoch updates
        model.update_medium_state()
        if (epoch + 1) % 5 == 0:
            model.update_slow_state()
        
        # Log recursion and binding metrics
        if len(full_state_history) >= 20:
            state_array = np.array(full_state_history[-50:])
            logger.log_recursion_update(epoch, global_step, state_array)
            logger.log_temporal_binding(epoch, global_step, state_array)
        
        # Print epoch summary
        avg_loss = np.mean(epoch_losses)
        avg_psi = np.mean(epoch_psi_values) if epoch_psi_values else 0
        
        print(f"\n{'='*70}")
        print(f"EPOCH {epoch+1}/{num_epochs} SUMMARY")
        print(f"{'='*70}")
        print(f"  Loss: {avg_loss:.4f}")
        print(f"  Average Ψ: {avg_psi:.4f}")
        print(f"  State norm: {model.self_state.norm().item():.4f}")
        
        # Print any activation events from this epoch
        recent_events = [e for e in logger.activation_events 
                        if e['epoch'] == epoch]
        if recent_events:
            print("\n  Activation Events:")
            for event in recent_events:
                print(f"    {event['message']}")
        
        # Detailed analysis at intervals
        if (epoch + 1) % detailed_analysis_every == 0:
            print(f"\n--- Detailed Activation Analysis ---")
            
            if len(full_state_history) >= 30:
                state_array = np.array(full_state_history[-100:])
                
                # Recursion threshold analysis
                threshold_result = monitor.metrics.compute_observer_threshold_crossing(state_array)
                print(f"  Observer crossings: {threshold_result['num_oscillations']}")
                print(f"  Current phase: {threshold_result['final_phase']}")
                
                # Recursion analysis
                rec_result = monitor.metrics.detect_recursion_dominance(state_array)
                print(f"  Recursion phase: {rec_result['phase']}")
                print(f"  Rate of change: {rec_result['rate_of_change']:.6f}")
                
                # IIT-style integration
                iit = monitor.metrics.compute_integrated_information(state_array)
                print(f"  Integrated information Φ: {iit['phi']:.4f}")
    
    # Training complete
    elapsed = time.time() - start_time
    print(f"\n{'='*70}")
    print("TRAINING COMPLETE")
    print(f"{'='*70}")
    print(f"Total time: {elapsed/60:.1f} minutes")
    print(f"Steps: {global_step}")
    
    # Final activation summary
    print(f"\n--- Final Activation Summary ---")
    summary = monitor.summary()
    print(f"  Time in phases: {summary['time_in_phases']}")
    print(f"  Max Ψ achieved: {summary['max_psi_achieved']:.4f}")
    if summary['first_recursive_step']:
        print(f"  First reached recursive regime at step: {summary['first_recursive_step']}")
    
    # Save everything
    print(f"\nSaving results...")
    logger.save("state_log.npz")
    logger.save_activation_log("activation_log.json")
    torch.save(model.state_dict(), save_path / "model_checkpoint.pt")
    
    # Run full activation analysis
    print(f"\nRunning full activation analysis...")
    state_array = np.array(full_state_history)
    final_analysis = monitor.metrics.full_activation_analysis(state_array)
    
    with open(save_path / "final_analysis.json", 'w') as f:
        # Convert numpy types for JSON serialization
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(v) for v in obj]
            elif hasattr(obj, '__dict__'):
                return convert(obj.__dict__)
            return obj
        
        json.dump(convert(final_analysis), f, indent=2)
    
    # Generate visualizations
    print(f"\nGenerating visualizations...")
    viz = ActivationVisualizer(output_dir=save_path / "visualizations")
    viz.create_full_activation_visualization(state_array, final_analysis, monitor.metrics)
    
    print(f"\n{'='*70}")
    print("ALL OUTPUTS SAVED")
    print(f"{'='*70}")
    print(f"  State logs: {save_path / 'state_log.npz'}")
    print(f"  Activation log: {save_path / 'activation_log.json'}")
    print(f"  Final analysis: {save_path / 'final_analysis.json'}")
    print(f"  Visualizations: {save_path / 'visualizations'}")
    print(f"  Model checkpoint: {save_path / 'model_checkpoint.pt'}")
    
    return model, logger, monitor, final_analysis


# ============================================================
# Specific Hypothesis Tests
# ============================================================
def test_observer_emergence(
    model: StatefulTransformerResearch,
    dataset,
    device: torch.device,
    max_steps: int = 1000,
) -> Dict:
    """
    Test for recursion threshold emergence.
    
    Hypothesis: Training will cause Ψ to cross the recursion threshold (0.5)
    and remain stable above it, indicating self-referential capacity.
    """
    print("\n" + "=" * 70)
    print("HYPOTHESIS TEST: Recursion Threshold Emergence")
    print("=" * 70)
    print("\nPrediction: Model will cross Ψ_observer=0.5 and stabilize above it")
    
    metrics = ActivationMetricsV2(state_dim=model.state_dim)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    
    psi_history = []
    step = 0
    crossed = False
    crossing_step = None
    stable_above = False
    
    for batch in loader:
        if step >= max_steps:
            break
        
        losses = train_step(model, batch, optimizer, device, True, True)
        state = model.self_state.cpu().numpy()
        psi = metrics.compute_psi(state)
        psi_history.append(psi)
        
        # Check for crossing
        if not crossed and psi >= 0.5:
            crossed = True
            crossing_step = step
            print(f"\n  🎯 Recursion threshold crossed at step {step}! Ψ = {psi:.4f}")
        
        # Check for stability (5 consecutive steps above threshold)
        if crossed and not stable_above:
            if len(psi_history) >= 5:
                if all(p >= 0.5 for p in psi_history[-5:]):
                    stable_above = True
                    print(f"  ✅ Stable above threshold confirmed at step {step}")
        
        step += 1
        
        if step % 200 == 0:
            print(f"  Step {step}: Ψ = {psi:.4f}")
    
    # Analyze results
    result = {
        'hypothesis': 'Recursion threshold emergence',
        'crossed': crossed,
        'crossing_step': crossing_step,
        'stable_above': stable_above,
        'final_psi': psi_history[-1] if psi_history else 0,
        'max_psi': max(psi_history) if psi_history else 0,
        'psi_history': psi_history,
    }
    
    print(f"\n--- Test Results ---")
    print(f"  Threshold crossed: {crossed}")
    if crossed:
        print(f"  Crossing step: {crossing_step}")
        print(f"  Stable above: {stable_above}")
    print(f"  Final Ψ: {result['final_psi']:.4f}")
    print(f"  Max Ψ: {result['max_psi']:.4f}")
    
    if stable_above:
        print(f"\n  ✅ HYPOTHESIS SUPPORTED")
    elif crossed:
        print(f"\n  ⚠️ PARTIAL SUPPORT (crossed but not stable)")
    else:
        print(f"\n  ❌ HYPOTHESIS NOT SUPPORTED")
    
    return result


def test_recursion_dominance_transition(
    model: StatefulTransformerResearch,
    dataset,
    device: torch.device,
    max_steps: int = 1500,
) -> Dict:
    """
    Test for diffusion → recursion transition.
    
    Hypothesis: Early training is dominated by diffusion (spreading),
    but later training shows recursion dominance (self-amplification).
    """
    print("\n" + "=" * 70)
    print("HYPOTHESIS TEST: Diffusion → Recursion Transition")
    print("=" * 70)
    print("\nPrediction: Early diffusion dominance will transition to recursion dominance")
    
    metrics = ActivationMetricsV2(state_dim=model.state_dim)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    
    state_history = []
    phase_history = []
    step = 0
    
    for batch in loader:
        if step >= max_steps:
            break
        
        losses = train_step(model, batch, optimizer, device, True, True)
        state = model.self_state.cpu().numpy()
        state_history.append(state)
        
        # Analyze dominance periodically
        if step >= 20 and step % 50 == 0:
            recent = np.array(state_history[-30:])
            result = metrics.detect_recursion_dominance(recent)
            phase_history.append({
                'step': step,
                'phase': result['phase'],
                'ratio': result['ratio'],
            })
            print(f"  Step {step}: {result['phase']} (R/D = {result['ratio']:.2f})")
        
        step += 1
    
    # Check for transition
    phases = [p['phase'] for p in phase_history]
    early_phases = phases[:len(phases)//3]
    late_phases = phases[-len(phases)//3:]
    
    early_diffusion = sum(1 for p in early_phases if p == 'diffusion_dominant') / len(early_phases) if early_phases else 0
    late_recursion = sum(1 for p in late_phases if p in ['recursion_dominant', 'integration']) / len(late_phases) if late_phases else 0
    
    transition_detected = early_diffusion > 0.3 and late_recursion > 0.3
    
    result = {
        'hypothesis': 'Diffusion to recursion transition',
        'early_diffusion_rate': early_diffusion,
        'late_recursion_rate': late_recursion,
        'transition_detected': transition_detected,
        'phase_history': phase_history,
    }
    
    print(f"\n--- Test Results ---")
    print(f"  Early diffusion dominance: {early_diffusion:.1%}")
    print(f"  Late recursion dominance: {late_recursion:.1%}")
    
    if transition_detected:
        print(f"\n  ✅ HYPOTHESIS SUPPORTED")
    else:
        print(f"\n  ❌ HYPOTHESIS NOT SUPPORTED")
    
    return result


# ============================================================
# Main Entry Point
# ============================================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Activation-Aware Training V2")
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--device', type=str, default=None,
                       choices=['cpu', 'cuda'],
                       help='Force device')
    parser.add_argument('--save-dir', type=str, default='logs/activation_v2',
                       help='Output directory')
    parser.add_argument('--monitor-every', type=int, default=5,
                       help='Steps between monitoring')
    parser.add_argument('--test-only', action='store_true',
                       help='Run hypothesis tests only')
    
    args = parser.parse_args()
    
    if args.test_only:
        print("Running hypothesis tests...")
        # Quick tests with smaller dataset
        vocab_size = 64
        seq_len = 32
        device = torch.device(args.device if args.device else 
                             ("cuda" if torch.cuda.is_available() else "cpu"))
        
        model = StatefulTransformerResearch(
            vocab_size=vocab_size,
            d_model=128,
            n_heads=4,
            num_layers=4,
            dim_feedforward=256,
            max_seq_len=seq_len,
            state_dim=64,
            enable_introspection=True,
            enable_symbolic=True,
            enable_meta_attention=True,
            enable_multiscale_memory=True,
        ).to(device)
        
        dataset = ConcatDataset([
            RecursiveIdentityDataset(200, seq_len, vocab_size, "identity_tracking"),
            MetaPredictionDataset(100, seq_len, vocab_size),
        ])
        
        # Test 1: Observer emergence
        test_observer_emergence(model, dataset, device)
        
        # Reset model for second test
        model = StatefulTransformerResearch(
            vocab_size=vocab_size,
            d_model=128,
            n_heads=4,
            num_layers=4,
            dim_feedforward=256,
            max_seq_len=seq_len,
            state_dim=64,
            enable_introspection=True,
            enable_symbolic=True,
            enable_meta_attention=True,
            enable_multiscale_memory=True,
        ).to(device)
        
        # Test 2: Recursion dominance
        test_recursion_dominance_transition(model, dataset, device)
        
    else:
        model, logger, monitor, analysis = train_with_activation_monitoring(
            num_epochs=args.epochs,
            save_dir=args.save_dir,
            device=args.device,
            monitor_every=args.monitor_every,
        )
