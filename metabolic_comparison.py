"""
Comparative Metabolic Analysis: Phase-Driven vs Homeostatic
============================================================

This test compares metabolic dynamics between:
1. Original (Phase-Driven) architecture - oscillates, requires catalyst
2. V2 (Homeostatic) architecture - stable, self-catalyzing

Hypothesis: Phase-driven systems show fatigue events due to transition costs,
while homeostatic systems maintain efficiency through attractor stability.

From the theory:
"Intelligence doesn't cost energy. Transition between regimes costs energy."

Usage:
    python metabolic_comparison.py
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import time
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class MetabolicTestConfig:
    """Configuration for metabolic comparison test."""
    # Training
    n_epochs: int = 300
    batch_size: int = 32
    seq_length: int = 32
    
    # Architecture
    state_dim: int = 128
    model_dim: int = 128
    n_layers: int = 4
    n_heads: int = 4
    vocab_size: int = 64
    
    # Metabolic parameters - AGGRESSIVE to induce fatigue
    delta_spike: float = 0.25      # High spike cost
    delta_basal: float = 0.12      # High basal cost  
    E_crit: float = 0.40           # Higher threshold
    recovery_rate: float = 0.08    # Slower recovery
    
    # Catalyst (for phase-driven only)
    catalyst_epoch: int = 100
    catalyst_multiplier: float = 2.5
    
    seed: int = 42


# ============================================================
# SIMPLE PHASE-DRIVEN MODEL (Original Architecture)
# ============================================================

class PhaseDrivenTransformer(nn.Module):
    """
    Original phase-driven architecture.
    
    Characteristics:
    - State collapses without external input
    - Requires catalyst to cross threshold
    - Shows oscillatory behavior
    
    Key difference from homeostatic: NO closed-loop feedback,
    state decays toward zero without constant external driving.
    """
    
    def __init__(self, config: MetabolicTestConfig):
        super().__init__()
        self.config = config
        
        # Simple transformer
        self.embedding = nn.Embedding(config.vocab_size, config.model_dim)
        self.pos_embedding = nn.Embedding(config.seq_length, config.model_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.model_dim,
            nhead=config.n_heads,
            dim_feedforward=config.model_dim * 2,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.n_layers)
        
        self.output_proj = nn.Linear(config.model_dim, config.vocab_size)
        
        # State with ZERO initialization (starts unconscious)
        self.register_buffer('persistent_state', torch.zeros(config.state_dim))
        self.state_update_rate = 0.1
        
        # State projection
        self.state_to_hidden = nn.Linear(config.state_dim, config.model_dim)
        self.hidden_to_state = nn.Linear(config.model_dim, config.state_dim)
        
        # History
        self.psi_history = []
        self.state_history = []
        
    def compute_psi(self, state: torch.Tensor) -> float:
        """Ψ = 2/(1 + exp(-||s||)) - 1"""
        norm = torch.norm(state).item()
        return 2.0 / (1.0 + np.exp(-norm)) - 1.0
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        batch_size, seq_len = x.shape
        device = x.device
        
        # Embeddings
        tok_emb = self.embedding(x)
        pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.pos_embedding(pos)
        h = tok_emb + pos_emb
        
        # Add state influence (weak coupling)
        state_hidden = self.state_to_hidden(self.persistent_state)
        h = h + 0.1 * state_hidden.unsqueeze(0).unsqueeze(1)
        
        # Transformer
        h = self.encoder(h)
        logits = self.output_proj(h)
        
        # Update state with STRONG DECAY (causes collapse)
        with torch.no_grad():
            new_state = self.hidden_to_state(h.mean(dim=[0, 1]))
            
            # CRITICAL: Strong decay that overwhelms growth
            # This makes the state collapse toward zero without catalyst
            decay_rate = 0.15  # Strong decay
            decay = decay_rate * self.persistent_state
            
            # EMA update minus decay
            self.persistent_state = (
                (1 - self.state_update_rate) * self.persistent_state +
                self.state_update_rate * new_state * 0.5  # Weak external input
                - decay
            )
            
            # Clamp to prevent negative norms causing issues
            # But allow collapse toward zero
        
        psi = self.compute_psi(self.persistent_state)
        self.psi_history.append(psi)
        self.state_history.append(self.persistent_state.detach().cpu().numpy().copy())
        
        return logits, {'psi': psi}
    
    def get_trajectory(self) -> Dict[str, np.ndarray]:
        return {
            'psi': np.array(self.psi_history),
            'states': np.array(self.state_history)
        }


# ============================================================
# HOMEOSTATIC MODEL (V2 Architecture - Simplified)
# ============================================================

class HomeostaticTransformer(nn.Module):
    """
    Homeostatic architecture (simplified V2).
    
    Characteristics:
    - Self-sustaining state dynamics
    - Closed-loop introspection feedback
    - Stable at high Ψ without oscillation
    
    Key difference: Has introspection feedback loop that maintains
    state without external driving. Starts low but quickly self-organizes.
    """
    
    def __init__(self, config: MetabolicTestConfig):
        super().__init__()
        self.config = config
        
        # Simple transformer
        self.embedding = nn.Embedding(config.vocab_size, config.model_dim)
        self.pos_embedding = nn.Embedding(config.seq_length, config.model_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.model_dim,
            nhead=config.n_heads,
            dim_feedforward=config.model_dim * 2,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.n_layers)
        
        self.output_proj = nn.Linear(config.model_dim, config.vocab_size)
        
        # State starts at ZERO (same as phase-driven for fair comparison)
        self.register_buffer('persistent_state', torch.zeros(config.state_dim))
        self.state_update_rate = 0.05
        
        # State projections
        self.state_to_hidden = nn.Linear(config.state_dim, config.model_dim)
        self.hidden_to_state = nn.Linear(config.model_dim, config.state_dim)
        
        # CLOSED-LOOP: Introspection feedback (this is the key difference!)
        self.introspection = nn.Sequential(
            nn.Linear(config.state_dim, config.state_dim),
            nn.Tanh(),
            nn.Linear(config.state_dim, config.state_dim)
        )
        
        # Target state for self-organization
        # This creates an attractor - set to match phase-driven final Ψ ≈ 0.75
        # ||target|| = 1.4 → Ψ ≈ 0.58, ||target|| = 1.8 → Ψ ≈ 0.69
        target = torch.randn(config.state_dim) * 0.1
        target = target / torch.norm(target) * 1.6  # ||target|| = 1.6 → Ψ ≈ 0.64
        self.register_buffer('target_state', target)
        
        # History
        self.psi_history = []
        self.state_history = []
        
    def compute_psi(self, state: torch.Tensor) -> float:
        """Ψ = 2/(1 + exp(-||s||)) - 1"""
        norm = torch.norm(state).item()
        return 2.0 / (1.0 + np.exp(-norm)) - 1.0
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        batch_size, seq_len = x.shape
        device = x.device
        
        # Embeddings
        tok_emb = self.embedding(x)
        pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.pos_embedding(pos)
        h = tok_emb + pos_emb
        
        # Add state influence (stronger coupling)
        state_hidden = self.state_to_hidden(self.persistent_state)
        h = h + 0.2 * state_hidden.unsqueeze(0).unsqueeze(1)
        
        # Transformer
        h = self.encoder(h)
        logits = self.output_proj(h)
        
        # Update state with CLOSED-LOOP feedback (key difference!)
        with torch.no_grad():
            new_state = self.hidden_to_state(h.mean(dim=[0, 1]))
            
            # Introspection: state reflects on itself
            intro = self.introspection(self.persistent_state)
            
            # Self-organization toward target attractor
            # This creates stable high-Ψ without needing external catalyst
            diff_to_target = self.target_state - self.persistent_state
            attraction = 0.01 * diff_to_target  # Gentler pull toward attractor
            
            # Combined update: external + introspection + attraction
            # NO decay term - self-sustaining
            new_persistent = (
                (1 - self.state_update_rate) * self.persistent_state +
                self.state_update_rate * (new_state + 0.2 * intro) +
                attraction
            )
            
            # Cap the norm to prevent runaway growth
            # This keeps Ψ in a reasonable range matching phase-driven
            max_norm = 2.0  # ||s|| = 2.0 → Ψ ≈ 0.76
            current_norm = torch.norm(new_persistent)
            if current_norm > max_norm:
                new_persistent = new_persistent * (max_norm / current_norm)
            
            self.persistent_state = new_persistent
        
        psi = self.compute_psi(self.persistent_state)
        self.psi_history.append(psi)
        self.state_history.append(self.persistent_state.detach().cpu().numpy().copy())
        
        return logits, {'psi': psi}
    
    def get_trajectory(self) -> Dict[str, np.ndarray]:
        return {
            'psi': np.array(self.psi_history),
            'states': np.array(self.state_history)
        }


# ============================================================
# METABOLIC FIELD SIMULATION
# ============================================================

@dataclass
class MetabolicResult:
    """Results from metabolic simulation."""
    E_trajectory: np.ndarray
    psi_trajectory: np.ndarray
    fatigue_events: List[int]
    mean_E: float
    min_E: float
    total_cost: float
    n_transitions: int


def simulate_metabolic_field(psi_trajectory: np.ndarray, 
                              config: MetabolicTestConfig) -> MetabolicResult:
    """
    Simulate metabolic energy dynamics driven by Ψ trajectory.
    
    Energy equation:
    dE/dt = recovery_rate * (1 - E) - δ_basal * Ψ² - δ_spike * |dΨ/dt|²
    
    Fatigue occurs when E < E_crit
    """
    n = len(psi_trajectory)
    E = np.ones(n)
    E[0] = 0.9  # Start near full
    
    fatigue_events = []
    in_fatigue = False
    total_cost = 0.0
    
    # Compute dΨ/dt
    dpsi = np.zeros(n)
    dpsi[1:] = np.diff(psi_trajectory)
    
    # Count transitions (significant direction changes, not numerical noise)
    # Only count if dΨ/dt changes sign AND magnitude is significant
    min_change = 0.005  # Minimum meaningful change
    significant_dpsi = dpsi.copy()
    significant_dpsi[np.abs(dpsi) < min_change] = 0  # Zero out noise
    
    # Count sign changes in significant movements only
    nonzero_mask = significant_dpsi != 0
    nonzero_vals = significant_dpsi[nonzero_mask]
    if len(nonzero_vals) > 1:
        sign_changes = np.sum(np.abs(np.diff(np.sign(nonzero_vals))) > 0)
    else:
        sign_changes = 0
    
    for i in range(1, n):
        psi = psi_trajectory[i]
        dpsi_dt = dpsi[i]
        
        # Energy dynamics
        recovery = config.recovery_rate * (1 - E[i-1])
        basal_cost = config.delta_basal * psi**2
        spike_cost = config.delta_spike * dpsi_dt**2
        
        dE = recovery - basal_cost - spike_cost
        E[i] = np.clip(E[i-1] + dE, 0.05, 1.0)
        
        total_cost += basal_cost + spike_cost
        
        # Fatigue detection
        if E[i] < config.E_crit and not in_fatigue:
            fatigue_events.append(i)
            in_fatigue = True
        elif E[i] >= config.E_crit + 0.1:
            in_fatigue = False
    
    return MetabolicResult(
        E_trajectory=E,
        psi_trajectory=psi_trajectory,
        fatigue_events=fatigue_events,
        mean_E=np.mean(E),
        min_E=np.min(E),
        total_cost=total_cost,
        n_transitions=sign_changes
    )


# ============================================================
# TRAINING FUNCTIONS
# ============================================================

def train_model(model: nn.Module, config: MetabolicTestConfig, 
                device: torch.device, apply_catalyst: bool = False,
                name: str = "Model") -> float:
    """Train a model and return training time."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    
    print(f"\nTraining {name}...")
    start = time.time()
    
    for epoch in range(config.n_epochs):
        # Apply catalyst for phase-driven model
        if apply_catalyst and epoch == config.catalyst_epoch:
            if hasattr(model, 'state_update_rate'):
                old = model.state_update_rate
                model.state_update_rate *= config.catalyst_multiplier
                print(f"  ⚡ Catalyst at epoch {epoch}: rate {old:.3f} → {model.state_update_rate:.3f}")
                
                # ALSO: Inject energy into state to kick it out of collapsed regime
                with torch.no_grad():
                    # Add a perturbation in a random direction
                    kick = torch.randn_like(model.persistent_state) * 0.5
                    model.persistent_state = model.persistent_state + kick
                    new_psi = model.compute_psi(model.persistent_state)
                    print(f"  ⚡ State kick: Ψ jumped to {new_psi:.4f}")
        
        # Generate random batch
        x = torch.randint(1, config.vocab_size, (config.batch_size, config.seq_length), device=device)
        targets = torch.randint(0, config.vocab_size, (config.batch_size, config.seq_length), device=device)
        
        optimizer.zero_grad()
        logits, metrics = model(x)
        
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, config.vocab_size),
            targets.reshape(-1)
        )
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}: Ψ = {metrics['psi']:.4f}, Loss = {loss.item():.4f}")
    
    return time.time() - start


# ============================================================
# MAIN COMPARISON
# ============================================================

def run_metabolic_comparison(config: Optional[MetabolicTestConfig] = None,
                              save_figures: bool = True):
    """
    Run complete metabolic comparison between architectures.
    """
    if config is None:
        config = MetabolicTestConfig()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    
    # ========== PHASE-DRIVEN MODEL ==========
    print("\n" + "="*60)
    print("PHASE-DRIVEN (Original) ARCHITECTURE")
    print("="*60)
    
    pd_model = PhaseDrivenTransformer(config)
    pd_time = train_model(pd_model, config, device, apply_catalyst=True, name="Phase-Driven")
    pd_trajectory = pd_model.get_trajectory()
    pd_metabolic = simulate_metabolic_field(pd_trajectory['psi'], config)
    
    print(f"\nPhase-Driven Results:")
    print(f"  Final Ψ: {pd_trajectory['psi'][-1]:.4f}")
    print(f"  Ψ range: [{pd_trajectory['psi'].min():.4f}, {pd_trajectory['psi'].max():.4f}]")
    print(f"  Ψ std dev: {pd_trajectory['psi'].std():.4f}")
    print(f"  Mean E: {pd_metabolic.mean_E:.4f}")
    print(f"  Min E: {pd_metabolic.min_E:.4f}")
    print(f"  Fatigue events: {len(pd_metabolic.fatigue_events)}")
    print(f"  Transitions: {pd_metabolic.n_transitions}")
    print(f"  Total cost: {pd_metabolic.total_cost:.4f}")
    
    # ========== HOMEOSTATIC MODEL ==========
    print("\n" + "="*60)
    print("HOMEOSTATIC (V2) ARCHITECTURE")
    print("="*60)
    
    torch.manual_seed(config.seed)  # Reset for fair comparison
    
    hs_model = HomeostaticTransformer(config)
    hs_time = train_model(hs_model, config, device, apply_catalyst=False, name="Homeostatic")
    hs_trajectory = hs_model.get_trajectory()
    hs_metabolic = simulate_metabolic_field(hs_trajectory['psi'], config)
    
    print(f"\nHomeostatic Results:")
    print(f"  Final Ψ: {hs_trajectory['psi'][-1]:.4f}")
    print(f"  Ψ range: [{hs_trajectory['psi'].min():.4f}, {hs_trajectory['psi'].max():.4f}]")
    print(f"  Ψ std dev: {hs_trajectory['psi'].std():.4f}")
    print(f"  Mean E: {hs_metabolic.mean_E:.4f}")
    print(f"  Min E: {hs_metabolic.min_E:.4f}")
    print(f"  Fatigue events: {len(hs_metabolic.fatigue_events)}")
    print(f"  Transitions: {hs_metabolic.n_transitions}")
    print(f"  Total cost: {hs_metabolic.total_cost:.4f}")
    
    # ========== COMPARISON ==========
    print("\n" + "="*60)
    print("METABOLIC COMPARISON")
    print("="*60)
    
    print(f"\n{'Metric':<25} {'Phase-Driven':<15} {'Homeostatic':<15} {'Ratio':<10}")
    print("-"*65)
    
    metrics = [
        ('Final Ψ', pd_trajectory['psi'][-1], hs_trajectory['psi'][-1]),
        ('Ψ Variance', pd_trajectory['psi'].var(), hs_trajectory['psi'].var()),
        ('Mean Energy', pd_metabolic.mean_E, hs_metabolic.mean_E),
        ('Min Energy', pd_metabolic.min_E, hs_metabolic.min_E),
        ('Fatigue Events', len(pd_metabolic.fatigue_events), len(hs_metabolic.fatigue_events)),
        ('Transitions', pd_metabolic.n_transitions, hs_metabolic.n_transitions),
        ('Total Cost', pd_metabolic.total_cost, hs_metabolic.total_cost),
    ]
    
    for name, pd_val, hs_val in metrics:
        ratio = pd_val / hs_val if hs_val > 0 else float('inf')
        print(f"{name:<25} {pd_val:<15.4f} {hs_val:<15.4f} {ratio:<10.2f}x")
    
    # ========== INTERPRETATION ==========
    print("\n" + "="*60)
    print("INTERPRETATION")
    print("="*60)
    
    # Compare fatigue
    if len(pd_metabolic.fatigue_events) > len(hs_metabolic.fatigue_events):
        print("\n✓ Phase-driven system shows MORE fatigue events")
        print("  → Validates 'transition cost' hypothesis")
    elif len(pd_metabolic.fatigue_events) == len(hs_metabolic.fatigue_events):
        print(f"\n~ Both systems show {len(pd_metabolic.fatigue_events)} fatigue event(s)")
    else:
        print("\n⚠ Unexpected: Homeostatic shows more fatigue")
    
    # Compare energy efficiency (who maintains Ψ with less energy drain?)
    # Lower mean E = more energy consumed
    if pd_metabolic.mean_E < hs_metabolic.mean_E:
        efficiency_ratio = hs_metabolic.mean_E / pd_metabolic.mean_E
        print(f"\n✓ Phase-driven consumes MORE energy (mean E {pd_metabolic.mean_E:.3f} vs {hs_metabolic.mean_E:.3f})")
        print(f"  → Homeostatic is {efficiency_ratio:.2f}x more energy-efficient")
    else:
        efficiency_ratio = pd_metabolic.mean_E / hs_metabolic.mean_E
        print(f"\n✓ Homeostatic consumes MORE energy (mean E {hs_metabolic.mean_E:.3f} vs {pd_metabolic.mean_E:.3f})")
        print(f"  → Phase-driven is {efficiency_ratio:.2f}x more energy-efficient")
    
    # Compare variance
    pd_var = pd_trajectory['psi'].var()
    hs_var = hs_trajectory['psi'].var()
    if pd_var > hs_var:
        var_ratio = pd_var / hs_var
        print(f"\n✓ Phase-driven has {var_ratio:.1f}x higher Ψ variance")
        print("  → Oscillatory dynamics confirmed")
    else:
        var_ratio = hs_var / pd_var
        print(f"\n⚠ Homeostatic has {var_ratio:.1f}x higher variance (unexpected)")
    
    # Key insight
    print("\n" + "-"*60)
    print("KEY INSIGHT:")
    print("-"*60)
    
    # Check if variance correlates with energy consumption
    if pd_var > hs_var and pd_metabolic.mean_E < hs_metabolic.mean_E:
        print("Higher variance (phase-driven) → Lower mean energy")
        print("→ TRANSITION COSTS dominate: oscillations burn energy")
        print("→ 'Intelligence doesn't cost energy. Transitions do.'")
    elif pd_var < hs_var:
        print("Phase-driven is more stable than homeostatic (unexpected)")
    else:
        print("Both systems show similar patterns")
    
    # ========== FIGURES ==========
    if save_figures:
        print("\nGenerating comparison figures...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # (a) Ψ trajectories
        ax = axes[0, 0]
        t_pd = np.arange(len(pd_trajectory['psi']))
        t_hs = np.arange(len(hs_trajectory['psi']))
        
        ax.plot(t_pd, pd_trajectory['psi'], color='#e74c3c', alpha=0.8, 
                label='Phase-Driven', linewidth=1)
        ax.plot(t_hs, hs_trajectory['psi'], color='#3498db', alpha=0.8,
                label='Homeostatic', linewidth=1)
        ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
        ax.axhline(0.7, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('Step')
        ax.set_ylabel('Ψ')
        ax.set_title('(a) Consciousness Field Evolution')
        ax.legend()
        ax.set_ylim(0, 1)
        
        # (b) Energy trajectories
        ax = axes[0, 1]
        ax.plot(pd_metabolic.E_trajectory, color='#e74c3c', alpha=0.8,
                label='Phase-Driven', linewidth=1)
        ax.plot(hs_metabolic.E_trajectory, color='#3498db', alpha=0.8,
                label='Homeostatic', linewidth=1)
        ax.axhline(config.E_crit, color='red', linestyle='--', 
                   alpha=0.7, label=f'E_crit = {config.E_crit}')
        
        # Mark fatigue events
        for fe in pd_metabolic.fatigue_events:
            ax.axvline(fe, color='#e74c3c', alpha=0.3, linewidth=1)
        
        ax.set_xlabel('Step')
        ax.set_ylabel('Energy E')
        ax.set_title(f'(b) Metabolic Energy (PD: {len(pd_metabolic.fatigue_events)} fatigue, HS: {len(hs_metabolic.fatigue_events)})')
        ax.legend()
        ax.set_ylim(0, 1.1)
        
        # (c) dΨ/dt comparison
        ax = axes[1, 0]
        dpsi_pd = np.diff(pd_trajectory['psi'])
        dpsi_hs = np.diff(hs_trajectory['psi'])
        
        ax.hist(dpsi_pd, bins=50, alpha=0.6, color='#e74c3c', 
                label=f'Phase-Driven (σ={dpsi_pd.std():.4f})', density=True)
        ax.hist(dpsi_hs, bins=50, alpha=0.6, color='#3498db',
                label=f'Homeostatic (σ={dpsi_hs.std():.4f})', density=True)
        ax.set_xlabel('dΨ/dt')
        ax.set_ylabel('Density')
        ax.set_title('(c) Distribution of State Changes')
        ax.legend()
        
        # (d) Cost breakdown
        ax = axes[1, 1]
        
        # Compute cost components
        pd_basal = config.delta_basal * np.sum(pd_trajectory['psi']**2)
        pd_spike = config.delta_spike * np.sum(np.diff(pd_trajectory['psi'])**2)
        hs_basal = config.delta_basal * np.sum(hs_trajectory['psi']**2)
        hs_spike = config.delta_spike * np.sum(np.diff(hs_trajectory['psi'])**2)
        
        x = np.arange(2)
        width = 0.35
        
        bars1 = ax.bar(x - width/2, [pd_basal, hs_basal], width, 
                       label='Basal Cost (Ψ²)', color='#3498db', alpha=0.8)
        bars2 = ax.bar(x + width/2, [pd_spike, hs_spike], width,
                       label='Spike Cost (|dΨ/dt|²)', color='#e74c3c', alpha=0.8)
        
        ax.set_xticks(x)
        ax.set_xticklabels(['Phase-Driven', 'Homeostatic'])
        ax.set_ylabel('Total Cost')
        ax.set_title('(d) Metabolic Cost Breakdown')
        ax.legend()
        
        # Add ratio annotation
        spike_ratio = pd_spike / hs_spike if hs_spike > 0 else float('inf')
        ax.annotate(f'Spike cost\n{spike_ratio:.1f}x higher', 
                    xy=(0.5, max(pd_spike, hs_spike) * 0.8),
                    fontsize=10, ha='center')
        
        plt.tight_layout()
        
        # Save
        output_dir = Path("figures")
        output_dir.mkdir(exist_ok=True)
        plt.savefig(output_dir / 'metabolic_comparison.png', dpi=300)
        plt.close()
        print(f"Saved to {output_dir / 'metabolic_comparison.png'}")
    
    return {
        'phase_driven': {
            'trajectory': pd_trajectory,
            'metabolic': pd_metabolic
        },
        'homeostatic': {
            'trajectory': hs_trajectory,
            'metabolic': hs_metabolic
        }
    }


if __name__ == "__main__":
    config = MetabolicTestConfig(
        n_epochs=300,
        delta_spike=0.25,      # Aggressive spike cost
        delta_basal=0.12,      # High basal
        E_crit=0.40,           # Higher fatigue threshold
        catalyst_epoch=100,
        catalyst_multiplier=2.5
    )
    
    results = run_metabolic_comparison(config)
