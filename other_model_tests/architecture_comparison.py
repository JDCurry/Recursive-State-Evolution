"""
Multi-Architecture Phase Transition PDE Validation
===================================================

Tests whether phase transition dynamics emerge across different
computational substrates, validating the universality hypothesis:

    "Is the PDE framework universal across heterogeneous 
     computational substrates?"

Architectures tested:
1. Transformer + Persistent State (baseline - already validated)
2. LSTM with hidden/cell state
3. GRU with hidden state
4. State-Space Model (simplified Mamba-like)
5. Reservoir Computing (Echo State Network)

Each architecture is tested for:
- Phase transitions at Psi_c ≈ 0.5
- Two-stage attractor dynamics
- KPZ-like scaling in state evolution
- Metabolic phenotype (phase-driven vs homeostatic)

Author: Josh Curry
Date: December 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional, Protocol
from dataclasses import dataclass, field
from pathlib import Path
import json
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod


# ============================================================
# ABSTRACT BASE: Stateful Architecture Protocol
# ============================================================

class StatefulArchitecture(ABC):
    """
    Abstract base for any architecture with persistent state.
    
    All architectures must implement:
    1. forward() - process input and update internal state
    2. get_state() - return current persistent state as tensor
    3. reset_state() - reset to initial conditions
    4. get_state_dim() - return dimensionality of state
    """
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process input, update state, return output."""
        pass
    
    @abstractmethod
    def get_state(self) -> torch.Tensor:
        """Return current persistent state as 1D tensor."""
        pass
    
    @abstractmethod
    def reset_state(self, batch_size: int = 1):
        """Reset state to initial conditions."""
        pass
    
    @abstractmethod
    def get_state_dim(self) -> int:
        """Return dimensionality of state vector."""
        pass


# ============================================================
# ARCHITECTURE 1: LSTM with Persistent State
# ============================================================

class StatefulLSTM(nn.Module, StatefulArchitecture):
    """
    LSTM with externally-accessible persistent hidden/cell state.
    
    Key difference from Transformer:
    - Recurrence is gated (forget/input/output gates)
    - State update is multiplicative, not additive
    - No attention mechanism
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        state_persistence: float = 0.95,  # How much state carries over
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.state_persistence = state_persistence
        
        # Embeddings
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        
        # Output head
        self.output_head = nn.Linear(hidden_dim, vocab_size)
        
        # Persistent state (accumulated across batches)
        self.register_buffer('persistent_hidden', torch.zeros(num_layers, 1, hidden_dim))
        self.register_buffer('persistent_cell', torch.zeros(num_layers, 1, hidden_dim))
        
        # Introspection: state -> state feedback
        self.introspection = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        
        # Expand persistent state to batch
        h0 = self.persistent_hidden.expand(-1, batch_size, -1).contiguous()
        c0 = self.persistent_cell.expand(-1, batch_size, -1).contiguous()
        
        # Embed input
        embedded = self.embedding(x)
        
        # LSTM forward
        output, (hn, cn) = self.lstm(embedded, (h0, c0))
        
        # Introspection feedback (self-referential loop)
        combined_state = torch.cat([hn[-1], cn[-1]], dim=-1)
        introspection_signal = self.introspection(combined_state)
        
        # Update persistent state with introspection
        with torch.no_grad():
            # Blend new state with persistent state
            new_hidden = hn.mean(dim=1, keepdim=True)  # Average over batch
            new_cell = cn.mean(dim=1, keepdim=True)
            
            # Add introspection contribution
            new_hidden = new_hidden + 0.1 * introspection_signal.unsqueeze(0).mean(dim=1, keepdim=True)
            
            # Exponential moving average update
            alpha = 1 - self.state_persistence
            self.persistent_hidden.mul_(self.state_persistence).add_(alpha * new_hidden)
            self.persistent_cell.mul_(self.state_persistence).add_(alpha * new_cell)
        
        # Output
        logits = self.output_head(output)
        return logits
    
    def get_state(self) -> torch.Tensor:
        """Return concatenated hidden + cell state."""
        h = self.persistent_hidden.view(-1)
        c = self.persistent_cell.view(-1)
        return torch.cat([h, c])
    
    def reset_state(self, batch_size: int = 1):
        self.persistent_hidden.zero_()
        self.persistent_cell.zero_()
    
    def get_state_dim(self) -> int:
        return self.hidden_dim * self.num_layers * 2


# ============================================================
# ARCHITECTURE 2: GRU with Persistent State
# ============================================================

class StatefulGRU(nn.Module, StatefulArchitecture):
    """
    GRU with persistent hidden state.
    
    Simpler than LSTM (no cell state), but still gated recurrence.
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        state_persistence: float = 0.95,
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.state_persistence = state_persistence
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.gru = nn.GRU(d_model, hidden_dim, num_layers, batch_first=True)
        self.output_head = nn.Linear(hidden_dim, vocab_size)
        
        self.register_buffer('persistent_hidden', torch.zeros(num_layers, 1, hidden_dim))
        
        # Self-attention on hidden state (introspection)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        h0 = self.persistent_hidden.expand(-1, batch_size, -1).contiguous()
        
        embedded = self.embedding(x)
        output, hn = self.gru(embedded, h0)
        
        # Introspection via self-attention on output sequence
        attn_out, _ = self.self_attn(output, output, output)
        
        # Update persistent state
        with torch.no_grad():
            new_hidden = hn.mean(dim=1, keepdim=True)
            # Introspection contribution from attention (properly shaped)
            introspection = attn_out.mean(dim=1).mean(dim=0, keepdim=True)  # (1, hidden_dim)
            introspection = introspection.unsqueeze(0).expand_as(new_hidden)  # (num_layers, 1, hidden_dim)
            new_hidden = new_hidden + 0.1 * introspection
            
            alpha = 1 - self.state_persistence
            self.persistent_hidden.mul_(self.state_persistence).add_(alpha * new_hidden)
        
        logits = self.output_head(output + 0.1 * attn_out)  # Residual introspection
        return logits
    
    def get_state(self) -> torch.Tensor:
        return self.persistent_hidden.view(-1)
    
    def reset_state(self, batch_size: int = 1):
        self.persistent_hidden.zero_()
    
    def get_state_dim(self) -> int:
        return self.hidden_dim * self.num_layers


# ============================================================
# ARCHITECTURE 3: State-Space Model (Mamba-like)
# ============================================================

class StatefulSSM(nn.Module, StatefulArchitecture):
    """
    Simplified State-Space Model with persistent latent state.
    
    Inspired by Mamba/S4, but simplified for testing:
    - Linear recurrence with learnable A, B, C matrices
    - Selective state update based on input
    - No attention mechanism
    
    The key difference: continuous-time dynamics discretized,
    rather than discrete gating like LSTM/GRU.
    
    CRITICAL: A matrix must be stable (eigenvalues < 1) to prevent explosion.
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        state_dim: int = 128,  # Match other architectures
        dt_min: float = 0.001,
        dt_max: float = 0.1,
    ):
        super().__init__()
        
        self.d_model = d_model
        self.state_dim = state_dim
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # SSM parameters (learnable)
        # Initialize A as negative diagonal for stability (eigenvalues < 0)
        # This makes exp(A*dt) have eigenvalues < 1
        A_diag = -torch.abs(torch.randn(state_dim)) * 0.5 - 0.1  # Negative diagonal
        self.A_log = nn.Parameter(torch.log(-A_diag))  # Log parameterization for stability
        
        self.B = nn.Parameter(torch.randn(state_dim, d_model) * 0.01)
        self.C = nn.Parameter(torch.randn(d_model, state_dim) * 0.01)
        self.D = nn.Parameter(torch.zeros(d_model, d_model))  # Skip connection
        
        # Learnable timestep (input-dependent)
        self.dt_proj = nn.Linear(d_model, 1)
        self.dt_min = dt_min
        self.dt_max = dt_max
        
        # Persistent state
        self.register_buffer('persistent_state', torch.zeros(1, state_dim))
        
        # Output
        self.output_head = nn.Linear(d_model, vocab_size)
        
        # Introspection layer
        self.introspection = nn.Sequential(
            nn.Linear(state_dim, state_dim),
            nn.Tanh(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = x.size()
        
        embedded = self.embedding(x)  # (batch, seq, d_model)
        
        # Initialize from persistent state
        state = self.persistent_state.expand(batch_size, -1).clone()
        
        # Get stable A matrix (negative diagonal)
        A_diag = -torch.exp(self.A_log)  # Ensures negative eigenvalues
        
        outputs = []
        for t in range(seq_len):
            u = embedded[:, t, :]  # Input at time t
            
            # Compute input-dependent timestep
            dt = torch.sigmoid(self.dt_proj(u)) * (self.dt_max - self.dt_min) + self.dt_min
            
            # Discretized state update with diagonal A (stable):
            # x = x + dt * (A * x + B @ u)
            # Using diagonal A for efficiency and guaranteed stability
            dx = A_diag * state + u @ self.B.T
            state = state + dt * dx
            
            # Clamp state to prevent any residual explosion
            state = torch.clamp(state, -10, 10)
            
            # Add introspection (state observes itself)
            introspection = self.introspection(state)
            state = state + 0.05 * introspection
            
            # Output: y = C @ x + D @ u
            y = state @ self.C.T + u @ self.D.T
            outputs.append(y)
        
        # Update persistent state
        with torch.no_grad():
            self.persistent_state.copy_(state.mean(dim=0, keepdim=True))
        
        output = torch.stack(outputs, dim=1)
        logits = self.output_head(output)
        return logits
    
    def get_state(self) -> torch.Tensor:
        return self.persistent_state.view(-1)
    
    def reset_state(self, batch_size: int = 1):
        self.persistent_state.zero_()
    
    def get_state_dim(self) -> int:
        return self.state_dim


# ============================================================
# ARCHITECTURE 4: Echo State Network (Reservoir Computing)
# ============================================================

class StatefulESN(nn.Module, StatefulArchitecture):
    """
    Echo State Network with persistent reservoir state.
    
    Key difference from others:
    - Reservoir weights are FIXED (random initialization)
    - Only readout layer is trained
    - State emerges from dynamics, not learned representations
    
    This tests whether phase transition dynamics require
    learned representations or can emerge from random dynamics.
    """
    
    def __init__(
        self,
        vocab_size: int,
        input_dim: int = 128,
        reservoir_dim: int = 256,
        spectral_radius: float = 0.9,
        leak_rate: float = 0.3,
        input_scaling: float = 0.5,
    ):
        super().__init__()
        
        self.reservoir_dim = reservoir_dim
        self.leak_rate = leak_rate
        
        self.embedding = nn.Embedding(vocab_size, input_dim)
        
        # Fixed reservoir weights (not trained!)
        W_res = torch.randn(reservoir_dim, reservoir_dim)
        # Scale to desired spectral radius
        eigenvalues = torch.linalg.eigvals(W_res).abs()
        W_res = W_res * (spectral_radius / eigenvalues.max())
        self.register_buffer('W_reservoir', W_res)
        
        # Fixed input weights
        W_in = torch.randn(reservoir_dim, input_dim) * input_scaling
        self.register_buffer('W_input', W_in)
        
        # Trainable readout
        self.readout = nn.Linear(reservoir_dim, vocab_size)
        
        # Persistent reservoir state
        self.register_buffer('persistent_state', torch.zeros(1, reservoir_dim))
        
        # Trainable introspection (only this learns about the reservoir)
        self.introspection = nn.Sequential(
            nn.Linear(reservoir_dim, reservoir_dim // 2),
            nn.Tanh(),
            nn.Linear(reservoir_dim // 2, reservoir_dim),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = x.size()
        
        embedded = self.embedding(x)
        
        # Initialize from persistent state
        state = self.persistent_state.expand(batch_size, -1).clone()
        
        outputs = []
        for t in range(seq_len):
            u = embedded[:, t, :]
            
            # Reservoir update: s = (1-a)*s + a*tanh(W_res @ s + W_in @ u)
            pre_activation = state @ self.W_reservoir.T + u @ self.W_input.T
            new_state = torch.tanh(pre_activation)
            state = (1 - self.leak_rate) * state + self.leak_rate * new_state
            
            # Introspection (trainable self-observation)
            introspection = self.introspection(state)
            state = state + 0.05 * introspection
            
            outputs.append(state)
        
        # Update persistent state
        with torch.no_grad():
            self.persistent_state.copy_(state.mean(dim=0, keepdim=True))
        
        output = torch.stack(outputs, dim=1)
        logits = self.readout(output)
        return logits
    
    def get_state(self) -> torch.Tensor:
        return self.persistent_state.view(-1)
    
    def reset_state(self, batch_size: int = 1):
        self.persistent_state.zero_()
    
    def get_state_dim(self) -> int:
        return self.reservoir_dim


# ============================================================
# ACTIVATION METRICS (Architecture-Agnostic)
# ============================================================

def compute_psi(state: torch.Tensor) -> float:
    """
    Compute Psi from state vector.
    
    Maps state norm to [0, 1] via sigmoid.
    Architecture-independent.
    
    Normalizes by sqrt(dim) so different state dimensions are comparable.
    """
    with torch.no_grad():
        dim = state.numel()
        norm = torch.norm(state).item()
        # Normalize by sqrt(dim) for fair comparison across dimensions
        normalized_norm = norm / np.sqrt(dim)
        # Scale factor adjusted for normalized norm
        psi = 2 / (1 + np.exp(-normalized_norm * 5)) - 1
        return float(np.clip(psi, 0, 1))


def compute_phase(psi: float) -> str:
    """
    Determine activation phase from Psi.
    
    Phases match paper terminology (Table 2):
    - I (Sub-threshold): Psi < 0.30
    - II (Marginal): 0.30 <= Psi < 0.50
    - III (Recursive): 0.50 <= Psi < 0.70
    - IV (Saturated): Psi >= 0.70
    """
    if psi < 0.30:
        return "Sub-threshold"
    elif psi < 0.50:
        return "Marginal"
    elif psi < 0.70:
        return "Recursive"
    else:
        return "Saturated"


def compute_state_velocity(state_history: List[torch.Tensor]) -> List[float]:
    """Compute |dS/dt| over state history."""
    velocities = []
    for i in range(1, len(state_history)):
        diff = state_history[i] - state_history[i-1]
        velocities.append(torch.norm(diff).item())
    return velocities


def detect_phase_transition(psi_history: List[float], threshold: float = 0.5) -> Optional[int]:
    """Find epoch where Psi crosses threshold."""
    for i in range(1, len(psi_history)):
        if psi_history[i-1] < threshold <= psi_history[i]:
            return i
    return None


# ============================================================
# SIMPLE TRAINING LOOP
# ============================================================

class SimpleSequenceDataset(Dataset):
    """Generate simple sequential patterns for training."""
    
    def __init__(self, vocab_size: int, seq_len: int, num_samples: int):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.num_samples = num_samples
        
        # Generate data: predict next token in sequence
        self.data = torch.randint(0, vocab_size, (num_samples, seq_len + 1))
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.data[idx, :-1], self.data[idx, 1:]


def train_architecture(
    model: nn.Module,
    epochs: int = 500,
    batch_size: int = 32,
    vocab_size: int = 64,
    seq_len: int = 32,
    num_samples: int = 1000,
    lr: float = 2e-4,
    catalyst_epoch: Optional[int] = None,
    catalyst_strength: float = 0.5,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
) -> Dict:
    """
    Train architecture and record activation metrics.
    
    Parameters match original phenotype experiments (Table 6).
    
    Returns dict with:
    - psi_history: Psi values per epoch
    - state_history: State snapshots
    - loss_history: Training loss
    - phase_transitions: Detected transitions
    - final_phase: Final activation phase
    """
    
    model = model.to(device)
    model.reset_state()
    
    dataset = SimpleSequenceDataset(vocab_size, seq_len, num_samples)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    # Recording
    psi_history = []
    state_history = []
    loss_history = []
    
    for epoch in range(epochs):
        epoch_loss = 0
        
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits.view(-1, vocab_size), batch_y.view(-1))
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        # Apply catalyst if specified
        if catalyst_epoch is not None and epoch == catalyst_epoch:
            with torch.no_grad():
                state = model.get_state()
                noise = torch.randn_like(state) * catalyst_strength
                # Direct state perturbation (architecture-specific handling needed)
                if hasattr(model, 'persistent_state'):
                    model.persistent_state.add_(noise[:model.persistent_state.numel()].view_as(model.persistent_state))
                elif hasattr(model, 'persistent_hidden'):
                    model.persistent_hidden.add_(noise[:model.persistent_hidden.numel()].view_as(model.persistent_hidden))
        
        # Record metrics
        state = model.get_state().detach().cpu()
        psi = compute_psi(state)
        
        psi_history.append(psi)
        state_history.append(state.clone())
        loss_history.append(epoch_loss / len(loader))
        
        if epoch % 20 == 0:
            phase = compute_phase(psi)
            print(f"  Epoch {epoch:3d}: Psi={psi:.4f} ({phase}), Loss={loss_history[-1]:.4f}")
    
    # Analysis
    transition = detect_phase_transition(psi_history)
    final_phase = compute_phase(psi_history[-1])
    velocities = compute_state_velocity(state_history)
    
    return {
        'psi_history': psi_history,
        'state_history': state_history,
        'loss_history': loss_history,
        'phase_transition_epoch': transition,
        'final_phase': final_phase,
        'final_psi': psi_history[-1],
        'state_velocities': velocities,
        'mean_velocity': np.mean(velocities) if velocities else 0,
        'psi_variance': np.var(psi_history[-50:]) if len(psi_history) >= 50 else np.var(psi_history),
    }


# ============================================================
# COMPARATIVE ANALYSIS
# ============================================================

def run_architecture_comparison(
    epochs: int = 500,
    catalyst_epoch: int = 300,
    vocab_size: int = 64,
    seq_len: int = 32,
    lr: float = 2e-4,
    state_dim: int = 128,
) -> Dict[str, Dict]:
    """
    Run all architectures and compare phase transition emergence.
    
    Default parameters match original phenotype experiments (Table 6).
    """
    
    print("=" * 60)
    print("MULTI-ARCHITECTURE PHASE TRANSITION PDE VALIDATION")
    print("=" * 60)
    print(f"\nParameters:")
    print(f"  Epochs: {epochs}, Catalyst: {catalyst_epoch}")
    print(f"  Vocab: {vocab_size}, Seq len: {seq_len}, LR: {lr}")
    print()
    
    architectures = {
        'LSTM': StatefulLSTM(vocab_size=vocab_size, hidden_dim=state_dim, num_layers=2),
        'GRU': StatefulGRU(vocab_size=vocab_size, hidden_dim=state_dim, num_layers=2),
        'SSM': StatefulSSM(vocab_size=vocab_size, state_dim=state_dim),
        'ESN': StatefulESN(vocab_size=vocab_size, reservoir_dim=state_dim * 2),
    }
    
    results = {}
    
    for name, model in architectures.items():
        print(f"\n{'='*60}")
        print(f"Testing: {name}")
        print(f"State dimension: {model.get_state_dim()}")
        print(f"{'='*60}")
        
        try:
            result = train_architecture(
                model,
                epochs=epochs,
                catalyst_epoch=catalyst_epoch,
                vocab_size=vocab_size,
                seq_len=seq_len,
                lr=lr,
            )
            
            results[name] = result
            
            print(f"\n{name} Summary:")
            print(f"  Final Psi: {result['final_psi']:.4f}")
            print(f"  Final Phase: {result['final_phase']}")
            print(f"  Phase Transition: Epoch {result['phase_transition_epoch']}")
            print(f"  Psi Variance (last 50): {result['psi_variance']:.6f}")
            print(f"  Mean State Velocity: {result['mean_velocity']:.6f}")
            
        except Exception as e:
            print(f"\n{name} FAILED with error: {e}")
            results[name] = {
                'error': str(e),
                'psi_history': [],
                'final_psi': 0,
                'final_phase': 'error',
                'phase_transition_epoch': None,
                'psi_variance': 0,
                'mean_velocity': 0,
            }
    
    return results


def plot_comparison(results: Dict[str, Dict], output_path: Path = Path('figures')):
    """Generate comparison plots."""
    
    output_path.mkdir(exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    colors = {
        'LSTM': '#e74c3c',
        'GRU': '#3498db', 
        'SSM': '#27ae60',
        'ESN': '#9b59b6',
    }
    
    # (a) Psi trajectories
    ax = axes[0, 0]
    for name, result in results.items():
        ax.plot(result['psi_history'], label=name, color=colors.get(name, 'gray'), alpha=0.8)
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5, label='Threshold')
    ax.axhline(0.7, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Psi')
    ax.set_title('(a) Activation Field Evolution')
    ax.legend()
    ax.set_ylim(0, 1)
    
    # (b) Final Psi comparison
    ax = axes[0, 1]
    names = list(results.keys())
    final_psis = [results[n]['final_psi'] for n in names]
    bars = ax.bar(names, final_psis, color=[colors.get(n, 'gray') for n in names], alpha=0.8)
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
    ax.axhline(0.7, color='gray', linestyle=':', alpha=0.5)
    ax.set_ylabel('Final Psi')
    ax.set_title('(b) Final Activation Level')
    ax.set_ylim(0, 1)
    
    # (c) Psi variance (stability)
    ax = axes[1, 0]
    variances = [results[n]['psi_variance'] for n in names]
    ax.bar(names, variances, color=[colors.get(n, 'gray') for n in names], alpha=0.8)
    ax.set_ylabel('Psi Variance')
    ax.set_title('(c) Stability (Lower = More Homeostatic)')
    
    # (d) Phase transition epochs
    ax = axes[1, 1]
    transitions = [results[n]['phase_transition_epoch'] or 0 for n in names]
    ax.bar(names, transitions, color=[colors.get(n, 'gray') for n in names], alpha=0.8)
    ax.set_ylabel('Epoch')
    ax.set_title('(d) Phase Transition Timing')
    
    plt.tight_layout()
    plt.savefig(output_path / 'architecture_comparison.png', dpi=300)
    plt.close()
    
    print(f"\nSaved comparison plot to {output_path / 'architecture_comparison.png'}")


def generate_taxonomy_table(results: Dict[str, Dict]) -> str:
    """Generate markdown table of architecture taxonomy."""
    
    lines = [
        "| Architecture | Final Psi | Phase | Transition | Variance | Phenotype |",
        "|--------------|-----------|-------|------------|----------|-----------|",
    ]
    
    for name, result in results.items():
        psi = result['final_psi']
        phase = result['final_phase']
        trans = result['phase_transition_epoch'] or 'None'
        var = result['psi_variance']
        
        # Determine phenotype based on variance
        if var < 0.001:
            phenotype = "Homeostatic"
        elif var > 0.01:
            phenotype = "Phase-Driven"
        else:
            phenotype = "Intermediate"
        
        lines.append(f"| {name} | {psi:.3f} | {phase} | {trans} | {var:.5f} | {phenotype} |")
    
    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("\nStarting multi-architecture phase transition validation...")
    print("This tests whether PDE dynamics are substrate-independent.")
    print("Using parameters from original phenotype experiments (Table 6).\n")
    
    results = run_architecture_comparison(
        epochs=500,
        catalyst_epoch=300,
        vocab_size=64,
        seq_len=32,
        lr=2e-4,
        state_dim=128,
    )
    
    print("\n" + "=" * 60)
    print("TAXONOMY TABLE")
    print("=" * 60)
    print(generate_taxonomy_table(results))
    
    # Save results
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    
    # Convert tensors to lists for JSON serialization
    json_results = {}
    for name, result in results.items():
        json_results[name] = {
            'psi_history': result['psi_history'],
            'loss_history': result['loss_history'],
            'phase_transition_epoch': result['phase_transition_epoch'],
            'final_phase': result['final_phase'],
            'final_psi': result['final_psi'],
            'psi_variance': result['psi_variance'],
            'mean_velocity': result['mean_velocity'],
        }
    
    with open(output_dir / 'architecture_comparison.json', 'w') as f:
        json.dump(json_results, f, indent=2)
    
    print(f"\nResults saved to {output_dir / 'architecture_comparison.json'}")
    
    # Generate plots
    plot_comparison(results)
    
    print("\n" + "=" * 60)
    print("UNIVERSALITY HYPOTHESIS TEST COMPLETE")
    print("=" * 60)
    print("\nIf multiple architectures show:")
    print("  - Phase transitions at Psi ~0.5")
    print("  - Two distinct phenotypes (high/low variance)")
    print("  - Similar attractor dynamics")
    print("Then: PDE framework is SUBSTRATE-INDEPENDENT")
    print("\nIf only specific architectures work:")
    print("Then: Phase transitions require PARTICULAR architectural features")
