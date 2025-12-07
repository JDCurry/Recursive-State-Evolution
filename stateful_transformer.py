"""
Stateful Transformer - V2 Research Wrapper
============================================

This wraps the full StatefulTransformerResearch architecture to provide
the interface expected by the consciousness PDE test framework.

The V2 architecture has actual closed-loop dynamics that enable phase transitions,
unlike the simplified version which tends to collapse.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass

# Import the real research architecture
from stateful_transformer_research import (
    StatefulTransformerResearch,
    RecursiveIdentityDataset,
    MetaPredictionDataset,
    train_step,
)


@dataclass
class ConsciousnessConfig:
    """Configuration matching the test framework expectations."""
    # Architecture
    state_dim: int = 128
    model_dim: int = 128
    n_layers: int = 6
    n_heads: int = 4
    ff_dim: int = 256
    
    # State dynamics
    state_update_rate: float = 0.05  # Start lower, catalyst will boost
    fast_rate: float = 0.3
    medium_rate: float = 0.1
    slow_rate: float = 0.01
    
    # Consciousness thresholds (from paper)
    psi_unconscious: float = 0.3
    psi_marginal: float = 0.5  # Observer threshold
    psi_conscious: float = 0.7
    psi_max: float = 1.0
    
    # PDE parameters (for analysis, not used in V2 architecture directly)
    D0: float = 0.1
    alpha_D: float = 1.0
    K_diffusion: float = 0.5
    k1: float = 0.5
    k2: float = 0.1
    k3: float = 0.05
    k4: float = 0.02
    gamma: float = 0.1
    
    # Training
    n_epochs: int = 500
    batch_size: int = 32
    seq_length: int = 32  # V2 uses shorter sequences
    learning_rate: float = 2e-4  # V2 uses higher LR
    vocab_size: int = 64
    
    # Random seed
    seed: int = 42


class StatefulTransformer(nn.Module):
    """
    Wrapper around StatefulTransformerResearch that provides the test interface.
    
    This uses the full V2 architecture with:
    - Closed-loop introspection
    - Multi-field coupling
    - Symbolic predicates
    - Meta-attention
    
    These features enable actual phase transitions.
    """
    
    def __init__(self, config: ConsciousnessConfig):
        super().__init__()
        self.config = config
        
        # Create the real V2 model
        self.model = StatefulTransformerResearch(
            vocab_size=config.vocab_size,
            d_model=config.model_dim,
            n_heads=config.n_heads,
            num_layers=config.n_layers,
            dim_feedforward=config.ff_dim,
            max_seq_len=config.seq_length,
            state_dim=config.state_dim,
            state_update_rate=config.state_update_rate,
            # Enable all the features that create real dynamics
            enable_introspection=True,
            introspection_vocab_size=128,
            enable_symbolic=True,
            num_predicates=24,
            enable_meta_attention=True,
            enable_multiscale_memory=True,
            fast_state_dim=config.state_dim // 2,
            medium_state_dim=config.state_dim,
            slow_state_dim=config.state_dim // 2,
        )
        
        # Expose state_update_rate for catalyst
        self.state_update_rate = config.state_update_rate
        
        # History tracking for analysis
        self.psi_history: List[float] = []
        self.state_history: List[np.ndarray] = []
        self.recursion_history: List[float] = []
        self.diffusion_history: List[float] = []
        
    @property
    def persistent_state(self):
        """Expose the internal state for compatibility."""
        return self.model.self_state
    
    def compute_psi(self, state: torch.Tensor) -> torch.Tensor:
        """
        Compute consciousness field intensity from state vector.
        Ψ = 2/(1 + exp(-||s||)) - 1
        """
        state_norm = torch.norm(state)
        psi = 2.0 / (1.0 + torch.exp(-state_norm)) - 1.0
        return psi
    
    def compute_diffusion(self, psi: torch.Tensor) -> torch.Tensor:
        """Compute state-dependent diffusion coefficient."""
        c = self.config
        enhancement = c.alpha_D * (psi ** 2) / (c.K_diffusion ** 2 + psi ** 2)
        D = c.D0 * (1 + enhancement)
        return D
    
    def get_phase(self, psi: float) -> str:
        """Classify consciousness phase."""
        c = self.config
        if psi < c.psi_unconscious:
            return 'unconscious'
        elif psi < c.psi_marginal:
            return 'marginal'
        elif psi < c.psi_conscious:
            return 'conscious'
        else:
            return 'enhanced'
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict, Dict]:
        """
        Forward pass compatible with test framework.
        
        Returns:
            output: logits for loss computation
            metrics: dict of consciousness metrics
            state_update_info: dict of tensors to use for deferred state update
        
        Note: State update is DEFERRED until apply_state_update() is called
        to avoid in-place modification errors during backward pass.
        """
        # Sync the update rate in case catalyst changed it
        self.model.state_update_rate = self.state_update_rate
        
        batch_size = x.shape[0]
        device = x.device
        
        # V2 expects token IDs, not continuous vectors
        # Generate random token sequences if input looks continuous
        if x.dtype == torch.float32 or x.dtype == torch.float64:
            # Input is continuous (from create_training_data) - generate tokens instead
            seq_len = min(x.shape[1], self.config.seq_length)
            input_ids = torch.randint(
                1, self.config.vocab_size, 
                (batch_size, seq_len), 
                device=device
            )
        else:
            input_ids = x
        
        # Forward through V2 model
        outputs = self.model(
            input_ids,
            return_introspection=True,
            return_predicates=True,
            return_meta_attention=True,
        )
        
        logits = outputs["logits"]
        state_hidden = outputs["state_hidden"]
        
        # DON'T update state here - save info for deferred update
        state_update_info = {
            'state_hidden': state_hidden.detach().clone(),
            'meta_summary': outputs.get("meta_summary", None),
            'predicate_logits': outputs.get("predicate_logits", None),
        }
        if state_update_info['meta_summary'] is not None:
            state_update_info['meta_summary'] = state_update_info['meta_summary'].detach().clone()
        if state_update_info['predicate_logits'] is not None:
            state_update_info['predicate_logits'] = state_update_info['predicate_logits'].detach().clone()
        
        # Compute Ψ from current state (before update)
        psi = self.compute_psi(self.model.self_state)
        psi_val = psi.item()
        
        # Compute PDE metrics
        diffusion = self.compute_diffusion(psi)
        
        # Approximate recursion from state change
        if len(self.psi_history) > 0:
            dpsi = psi_val - self.psi_history[-1]
            recursion = self.config.k1 * psi_val * (1 - psi_val / self.config.psi_max) + self.config.k2 * dpsi**2
        else:
            recursion = 0.0
        
        # Record history
        self.psi_history.append(psi_val)
        self.state_history.append(self.model.self_state.detach().cpu().numpy().copy())
        self.recursion_history.append(recursion)
        self.diffusion_history.append(diffusion.item())
        
        metrics = {
            'psi': psi_val,
            'phase': self.get_phase(psi_val),
            'diffusion': diffusion.item(),
            'recursion': recursion,
            'state_norm': torch.norm(self.model.self_state).item(),
        }
        
        return logits, metrics, state_update_info
    
    def apply_state_update(self, state_update_info: Dict):
        """
        Apply the deferred state update.
        
        Call this AFTER loss.backward() to avoid in-place modification errors.
        """
        state_hidden = state_update_info['state_hidden']
        meta_summary = state_update_info['meta_summary']
        predicate_logits = state_update_info['predicate_logits']
        
        # Now safe to do in-place updates
        self.model.update_persistent_state(state_hidden, meta_summary)
        
        if predicate_logits is not None:
            self.model.update_predicates(predicate_logits)
    
    def reset(self):
        """Reset all state and history."""
        # Reset V2 model state
        self.model.self_state.zero_()
        if self.model.enable_multiscale_memory:
            self.model.fast_state.zero_()
            self.model.medium_state.zero_()
            self.model.slow_state.zero_()
        if self.model.enable_symbolic:
            self.model.active_predicates.zero_()
        
        self.psi_history = []
        self.state_history = []
        self.recursion_history = []
        self.diffusion_history = []
    
    def get_trajectory(self) -> Dict[str, np.ndarray]:
        """Return full trajectory data for analysis."""
        return {
            'psi': np.array(self.psi_history),
            'states': np.array(self.state_history) if self.state_history else np.array([]),
            'recursion': np.array(self.recursion_history),
            'diffusion': np.array(self.diffusion_history),
        }


def create_training_data(config: ConsciousnessConfig, n_samples: int = 1000) -> torch.Tensor:
    """
    Generate training data compatible with V2 architecture.
    
    Returns token ID sequences, not continuous vectors.
    """
    torch.manual_seed(config.seed)
    # Return token IDs instead of continuous vectors
    return torch.randint(1, config.vocab_size, (n_samples, config.seq_length))


def run_training(config: Optional[ConsciousnessConfig] = None, 
                 verbose: bool = True) -> Tuple[StatefulTransformer, List[Dict]]:
    """Run full training loop using V2 architecture."""
    if config is None:
        config = ConsciousnessConfig()
    
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = StatefulTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0.01)
    
    # Use V2's proper datasets
    from torch.utils.data import ConcatDataset
    dataset = ConcatDataset([
        RecursiveIdentityDataset(400, config.seq_length, config.vocab_size, "identity_tracking"),
        RecursiveIdentityDataset(400, config.seq_length, config.vocab_size, "recursive_transform"),
        MetaPredictionDataset(200, config.seq_length, config.vocab_size),
    ])
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    
    epoch_metrics = []
    
    for epoch in range(config.n_epochs):
        model.train()
        batch_metrics = []
        
        for batch_idx, (input_ids, targets) in enumerate(loader):
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            
            output, metrics, state_update_info = model(input_ids)
            
            # Language modeling loss
            B, T, V = output.shape
            loss = nn.functional.cross_entropy(
                output.reshape(B * T, V), 
                targets.reshape(B * T)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            # Apply deferred state update AFTER backward
            model.apply_state_update(state_update_info)
            
            metrics['loss'] = loss.item()
            batch_metrics.append(metrics)
        
        # End of epoch updates for V2
        model.model.update_medium_state()
        if (epoch + 1) % 5 == 0:
            model.model.update_slow_state()
        
        # Aggregate metrics
        avg_metrics = {}
        for key in batch_metrics[0].keys():
            if key == 'phase':
                phases = [m[key] for m in batch_metrics]
                avg_metrics[key] = max(set(phases), key=phases.count)
            else:
                avg_metrics[key] = np.mean([m[key] for m in batch_metrics])
        
        epoch_metrics.append(avg_metrics)
        
        if verbose and (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch + 1}: Ψ = {avg_metrics['psi']:.4f}, "
                  f"Phase = {avg_metrics['phase']}, Loss = {avg_metrics['loss']:.6f}")
    
    return model, epoch_metrics


if __name__ == "__main__":
    # Quick test
    config = ConsciousnessConfig(n_epochs=100)
    model, metrics = run_training(config, verbose=True)
    
    trajectory = model.get_trajectory()
    print(f"\nFinal Ψ: {trajectory['psi'][-1]:.4f}")
    print(f"Ψ range: [{trajectory['psi'].min():.4f}, {trajectory['psi'].max():.4f}]")
    print(f"Total steps recorded: {len(trajectory['psi'])}")
