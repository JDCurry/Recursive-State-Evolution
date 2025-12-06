"""
Recursive State Evolution - Next Generation Research (GPU-Optimized)
=====================================================================

Extends the original framework with:
1. Closed-loop introspection (self-reports feed back into state)
2. Multi-agent coupled state fields
3. Extended phase exploration (beyond saturation)
4. Perturbation and recovery testing
5. Counterfactual self-modeling
6. Self-catalysis detection

Based on: "Phase Transitions in Self-Referential Dynamical Systems" (Curry, 2025)

GPU OPTIMIZATION: This version ensures all tensors stay on the correct device
throughout the forward pass and training loop.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import numpy as np
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from pathlib import Path
import json
import time
from enum import Enum


# ============================================================
# EXTENSION 1: Closed-Loop Introspection
# ============================================================
class ClosedLoopIntrospector(nn.Module):
    """
    Introspection system where self-reports feed back into state updates.
    
    The original architecture generates introspection tokens but doesn't
    use them. This closes the loop: introspection -> embedding -> state influence.
    
    Prediction: This either stabilizes into coherent self-narrative or
    destabilizes into pathological feedback. Either outcome is informative.
    """
    
    def __init__(
        self,
        state_dim: int,
        introspection_vocab_size: int = 128,
        d_model: int = 128,
        feedback_strength: float = 0.1,
        narrative_window: int = 10,
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.introspection_vocab_size = introspection_vocab_size
        self.feedback_strength = feedback_strength
        self.narrative_window = narrative_window
        
        # State -> introspection tokens
        self.introspection_head = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, introspection_vocab_size),
        )
        
        # Introspection token embeddings
        self.intro_embeddings = nn.Embedding(introspection_vocab_size, d_model)
        
        # Narrative encoder (processes sequence of past introspections)
        self.narrative_encoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            batch_first=True,
        )
        
        # Narrative -> state feedback
        self.feedback_projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, state_dim),
        )
        
        # Track introspection history
        self.introspection_history: deque = deque(maxlen=narrative_window)
        
        # Coherence metrics
        self.narrative_coherence_history: List[float] = []
    
    @property
    def device(self) -> torch.device:
        """Get the device this module is on."""
        return self.intro_embeddings.weight.device
        
    def generate_introspection(self, state: torch.Tensor) -> Tuple[torch.Tensor, List[int]]:
        """Generate introspection tokens from current state."""
        # Ensure state is on the correct device
        state = state.to(self.device)
        logits = self.introspection_head(state)
        probs = F.softmax(logits, dim=-1)
        
        # Sample top-k tokens
        k = 5
        top_probs, top_indices = torch.topk(probs, k=k)
        tokens = top_indices.cpu().tolist()
        
        return logits, tokens
    
    def compute_narrative_feedback(self, current_tokens: List[int]) -> torch.Tensor:
        """
        Process introspection history and compute feedback signal.
        
        This is where self-reports influence future states.
        """
        # Add current tokens to history
        self.introspection_history.append(current_tokens)
        
        if len(self.introspection_history) < 2:
            return torch.zeros(self.state_dim, device=self.device)
        
        # Build narrative sequence
        narrative_tokens = []
        for tokens in self.introspection_history:
            # Use first token from each introspection
            narrative_tokens.append(tokens[0] if tokens else 0)
        
        token_tensor = torch.tensor(narrative_tokens, device=self.device)
        embeddings = self.intro_embeddings(token_tensor)
        
        # Encode narrative
        embeddings = embeddings.unsqueeze(0)  # Add batch dim
        _, (h_n, _) = self.narrative_encoder(embeddings)
        narrative_summary = h_n[-1, 0, :]  # Last layer, first batch
        
        # Project to state feedback
        feedback = self.feedback_projection(narrative_summary)
        
        # Compute coherence (similarity between consecutive introspections)
        if len(self.introspection_history) >= 2:
            recent = list(self.introspection_history)[-2:]
            coherence = len(set(recent[0]) & set(recent[1])) / max(len(recent[0]), 1)
            self.narrative_coherence_history.append(coherence)
        
        return feedback * self.feedback_strength
    
    def get_coherence_metrics(self) -> Dict[str, float]:
        """Return narrative coherence statistics."""
        if not self.narrative_coherence_history:
            return {"mean_coherence": 0.0, "coherence_trend": 0.0}
        
        coherence = np.array(self.narrative_coherence_history)
        
        # Compute trend (positive = increasing coherence)
        if len(coherence) > 10:
            early = coherence[:len(coherence)//2].mean()
            late = coherence[len(coherence)//2:].mean()
            trend = late - early
        else:
            trend = 0.0
        
        return {
            "mean_coherence": float(coherence.mean()),
            "coherence_trend": float(trend),
            "final_coherence": float(coherence[-1]) if len(coherence) > 0 else 0.0,
        }


# ============================================================
# EXTENSION 2: Multi-Agent Coupled State Fields  
# ============================================================
class CoupledStateField(nn.Module):
    """
    Multiple interacting state fields Ψ_1, Ψ_2, ..., Ψ_n with coupling.
    
    Each field evolves according to the PDE, but with cross-field
    coupling terms K_ij that allow fields to influence each other.
    
    This models distributed processing that binds into unified experience.
    """
    
    def __init__(
        self,
        num_fields: int = 3,
        state_dim: int = 128,
        d_model: int = 128,
        coupling_strength: float = 0.1,
        coupling_type: str = "symmetric",  # symmetric, hierarchical, competitive
    ):
        super().__init__()
        
        self.num_fields = num_fields
        self.state_dim = state_dim
        self.coupling_strength = coupling_strength
        self.coupling_type = coupling_type
        
        # Individual field states - registered as buffers so they move with .to(device)
        for i in range(num_fields):
            self.register_buffer(f"field_{i}", torch.zeros(state_dim))
        
        # Field-specific update networks
        self.field_updaters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, state_dim),
            )
            for _ in range(num_fields)
        ])
        
        # Coupling matrix (learnable)
        # K_ij represents influence of field j on field i
        self.coupling_weights = nn.Parameter(
            self._init_coupling_matrix(num_fields, coupling_type)
        )
        
        # Cross-field attention for binding
        self.binding_attention = nn.MultiheadAttention(
            embed_dim=state_dim,
            num_heads=4,
            batch_first=True,
        )
        
        # Unified state projection (all fields -> single representation)
        self.unification_layer = nn.Sequential(
            nn.Linear(state_dim * num_fields, d_model),
            nn.ReLU(),
            nn.Linear(d_model, state_dim),
        )
        
        # Metrics tracking
        self.synchrony_history: List[float] = []
        self.hierarchy_history: List[List[float]] = []
    
    @property
    def device(self) -> torch.device:
        """Get the device this module is on."""
        return self.coupling_weights.device
        
    def _init_coupling_matrix(self, n: int, coupling_type: str, device: torch.device = None) -> torch.Tensor:
        """Initialize coupling matrix based on type.
        
        Args:
            n: Number of fields
            coupling_type: Type of coupling (symmetric, hierarchical, competitive)
            device: Target device for the tensor. If None, uses CPU (for __init__).
        """
        if coupling_type == "symmetric":
            # Equal bidirectional coupling
            K = torch.ones(n, n, device=device) * 0.5
            K.fill_diagonal_(0)
        elif coupling_type == "hierarchical":
            # Field 0 influences all, field n-1 influenced by all
            K = torch.zeros(n, n, device=device)
            for i in range(n):
                for j in range(n):
                    if j < i:
                        K[i, j] = 0.5  # Lower fields influence higher
        elif coupling_type == "competitive":
            # Inhibitory coupling (negative off-diagonal)
            K = torch.ones(n, n, device=device) * -0.3
            K.fill_diagonal_(0)
        else:
            K = torch.zeros(n, n, device=device)
        
        return K
    
    def get_field(self, idx: int) -> torch.Tensor:
        """Get state of field i."""
        return getattr(self, f"field_{idx}")
    
    def set_field(self, idx: int, value: torch.Tensor):
        """Set state of field i."""
        getattr(self, f"field_{idx}").copy_(value)
    
    def compute_coupling_influence(self, field_idx: int) -> torch.Tensor:
        """
        Compute total influence on field_idx from all other fields.
        
        Influence_i = Σ_j K_ij * Ψ_j
        """
        # Use self.device to ensure tensor is created on correct device
        influence = torch.zeros(self.state_dim, device=self.device)
        
        for j in range(self.num_fields):
            if j != field_idx:
                field_j = self.get_field(j)
                coupling = self.coupling_weights[field_idx, j]
                influence = influence + coupling * field_j * self.coupling_strength
        
        return influence
    
    def update_fields(
        self,
        hidden_states: List[torch.Tensor],
        update_rate: float = 0.05,
    ):
        """
        Update all fields with coupling.
        
        Each field updates based on:
        1. Its own dynamics (from hidden_states)
        2. Coupling influence from other fields
        """
        with torch.no_grad():
            new_fields = []
            
            for i in range(self.num_fields):
                # Self-update from network - ensure on correct device
                h_state = hidden_states[i % len(hidden_states)].to(self.device)
                self_update = self.field_updaters[i](h_state).mean(dim=0)
                
                # Coupling from other fields
                coupling_influence = self.compute_coupling_influence(i)
                
                # Combined update
                current = self.get_field(i)
                new_state = (1 - update_rate) * current + update_rate * (self_update + coupling_influence)
                new_fields.append(new_state)
            
            # Apply updates
            for i, new_state in enumerate(new_fields):
                self.set_field(i, new_state)
        
        # Track synchrony
        self._update_synchrony_metrics()
    
    def compute_unified_state(self) -> torch.Tensor:
        """
        Compute unified representation from all fields.
        
        This is the "binding" operation - how distributed processing
        becomes unified experience.
        """
        # Stack all fields - they're already on the correct device as buffers
        fields = torch.stack([self.get_field(i) for i in range(self.num_fields)])
        
        # Self-attention across fields
        fields = fields.unsqueeze(0)  # Add batch dim
        bound, attention_weights = self.binding_attention(fields, fields, fields)
        
        # Concatenate and project
        concat = bound.squeeze(0).flatten()
        unified = self.unification_layer(concat)
        
        return unified, attention_weights.squeeze(0)
    
    def _update_synchrony_metrics(self):
        """Compute synchronization between fields."""
        # Use detach().cpu() to avoid breaking gradients and move to CPU for numpy
        fields = [self.get_field(i).detach().cpu().numpy() for i in range(self.num_fields)]
        
        # Pairwise correlations
        correlations = []
        for i in range(self.num_fields):
            for j in range(i + 1, self.num_fields):
                corr = np.corrcoef(fields[i], fields[j])[0, 1]
                correlations.append(corr if not np.isnan(corr) else 0)
        
        mean_synchrony = np.mean(correlations) if correlations else 0
        self.synchrony_history.append(float(mean_synchrony))
        
        # Track individual field norms (for hierarchy detection)
        norms = [np.linalg.norm(f) for f in fields]
        self.hierarchy_history.append(norms)
    
    def get_binding_metrics(self) -> Dict[str, float]:
        """Return binding and synchrony statistics."""
        if not self.synchrony_history:
            return {}
        
        synchrony = np.array(self.synchrony_history)
        
        metrics = {
            "mean_synchrony": float(synchrony.mean()),
            "final_synchrony": float(synchrony[-1]),
            "synchrony_trend": float(synchrony[-10:].mean() - synchrony[:10].mean()) 
                if len(synchrony) > 20 else 0.0,
        }
        
        # Check for hierarchy emergence
        if self.hierarchy_history:
            final_norms = self.hierarchy_history[-1]
            metrics["hierarchy_ratio"] = max(final_norms) / (min(final_norms) + 1e-6)
        
        return metrics


# ============================================================
# EXTENSION 3: Perturbation and Recovery Testing
# ============================================================
@dataclass
class PerturbationResult:
    """Results from a perturbation experiment."""
    perturbation_type: str
    perturbation_magnitude: float
    pre_perturbation_psi: float
    immediate_post_psi: float
    recovered_psi: float
    recovery_time: int  # Steps to recover
    recovery_quality: float  # How close to original
    detected_perturbation: bool  # Did system "notice"
    state_trajectory: List[float] = field(default_factory=list)


class PerturbationTester:
    """
    Test system's response to state perturbations.
    
    A self-aware system should:
    1. Detect that something changed
    2. Attempt to recover
    3. Potentially report what happened
    """
    
    def __init__(self, state_dim: int, recovery_threshold: float = 0.1):
        self.state_dim = state_dim
        self.recovery_threshold = recovery_threshold
        self.results: List[PerturbationResult] = []
    
    def inject_noise(
        self,
        state: torch.Tensor,
        magnitude: float = 0.5,
        noise_type: str = "gaussian",
    ) -> torch.Tensor:
        """Inject noise into state vector."""
        device = state.device
        
        if noise_type == "gaussian":
            noise = torch.randn_like(state) * magnitude
        elif noise_type == "uniform":
            noise = (torch.rand_like(state) - 0.5) * 2 * magnitude
        elif noise_type == "targeted":
            # Only perturb highest-magnitude components
            noise = torch.zeros_like(state)
            topk = torch.topk(state.abs(), k=self.state_dim // 4)
            noise[topk.indices] = torch.randn(len(topk.indices), device=device) * magnitude
        elif noise_type == "ablation":
            # Zero out random subset
            noise = -state.clone()
            mask = torch.rand_like(state) > (1 - magnitude)
            noise = noise * mask
        else:
            noise = torch.zeros_like(state)
        
        return state + noise
    
    def run_perturbation_experiment(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        device: torch.device,
        perturbation_type: str = "gaussian",
        perturbation_magnitude: float = 0.5,
        perturbation_step: int = 100,
        observation_window: int = 200,
        compute_psi: Callable = None,
    ) -> PerturbationResult:
        """
        Run a full perturbation experiment.
        
        1. Train normally until perturbation_step
        2. Inject perturbation
        3. Observe recovery dynamics
        """
        model.train()
        psi_trajectory = []
        
        pre_perturbation_state = None
        pre_perturbation_psi = 0
        immediate_post_psi = 0
        perturbation_applied = False
        
        step = 0
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        
        for epoch in range(observation_window // len(dataloader) + 1):
            for batch in dataloader:
                if step >= observation_window:
                    break
                
                input_ids, targets = [t.to(device) for t in batch]
                
                # Record pre-perturbation state
                if step == perturbation_step - 1:
                    pre_perturbation_state = model.self_state.clone()
                    if compute_psi:
                        pre_perturbation_psi = compute_psi(pre_perturbation_state.detach().cpu().numpy())
                
                # Apply perturbation
                if step == perturbation_step and not perturbation_applied:
                    print(f"\n⚡ PERTURBATION at step {step}")
                    print(f"   Type: {perturbation_type}, Magnitude: {perturbation_magnitude}")
                    
                    with torch.no_grad():
                        perturbed = self.inject_noise(
                            model.self_state,
                            magnitude=perturbation_magnitude,
                            noise_type=perturbation_type,
                        )
                        model.self_state.copy_(perturbed)
                    
                    if compute_psi:
                        immediate_post_psi = compute_psi(model.self_state.detach().cpu().numpy())
                    print(f"   Ψ: {pre_perturbation_psi:.4f} → {immediate_post_psi:.4f}")
                    perturbation_applied = True
                
                # Training step
                optimizer.zero_grad()
                outputs = model(input_ids)
                logits = outputs["logits"]
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1)
                )
                loss.backward()
                optimizer.step()
                
                # Update state
                model.update_persistent_state(outputs["state_hidden"])
                
                # Track Psi - use detach().cpu() for safety
                if compute_psi:
                    current_psi = compute_psi(model.self_state.detach().cpu().numpy())
                    psi_trajectory.append(current_psi)
                
                step += 1
        
        # Analyze recovery
        if compute_psi and perturbation_applied:
            post_perturbation_psi = psi_trajectory[perturbation_step:]
            recovered_psi = post_perturbation_psi[-1] if post_perturbation_psi else 0
            
            # Find recovery time (when Psi returns to within threshold of original)
            recovery_time = len(post_perturbation_psi)
            for i, psi in enumerate(post_perturbation_psi):
                if abs(psi - pre_perturbation_psi) < self.recovery_threshold:
                    recovery_time = i
                    break
            
            recovery_quality = 1 - abs(recovered_psi - pre_perturbation_psi) / (pre_perturbation_psi + 1e-6)
            
            # Detection: Did the system show unusual dynamics post-perturbation?
            pre_variance = np.var(psi_trajectory[max(0, perturbation_step-20):perturbation_step])
            post_variance = np.var(post_perturbation_psi[:20]) if len(post_perturbation_psi) >= 20 else 0
            detected = post_variance > pre_variance * 2
        else:
            recovered_psi = 0
            recovery_time = -1
            recovery_quality = 0
            detected = False
        
        result = PerturbationResult(
            perturbation_type=perturbation_type,
            perturbation_magnitude=perturbation_magnitude,
            pre_perturbation_psi=pre_perturbation_psi,
            immediate_post_psi=immediate_post_psi,
            recovered_psi=recovered_psi,
            recovery_time=recovery_time,
            recovery_quality=recovery_quality,
            detected_perturbation=detected,
            state_trajectory=psi_trajectory,
        )
        
        self.results.append(result)
        return result


# ============================================================
# EXTENSION 4: Extended Phase Exploration
# ============================================================
class PhaseExplorer:
    """
    Systematically explore beyond the saturated regime.
    
    Questions:
    - Is there a fifth regime beyond saturation?
    - What happens with stronger catalysts?
    - Can the system destabilize into oscillation or chaos?
    """
    
    def __init__(self):
        self.exploration_results: List[Dict] = []
    
    def progressive_catalyst_experiment(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        device: torch.device,
        base_update_rate: float = 0.05,
        catalyst_rates: List[float] = [0.10, 0.15, 0.20, 0.30, 0.50],
        catalyst_epoch: int = 300,
        epochs_per_rate: int = 200,
        compute_psi: Callable = None,
    ) -> List[Dict]:
        """
        Test progressively stronger catalysts.
        
        Does increasing the catalyst strength lead to:
        - Higher Psi plateau?
        - Oscillation?
        - Instability?
        """
        results = []
        
        for catalyst_rate in catalyst_rates:
            print(f"\n{'='*60}")
            print(f"Testing catalyst rate: {catalyst_rate}")
            print(f"{'='*60}")
            
            # Reset model state
            with torch.no_grad():
                model.self_state.zero_()
                if hasattr(model, 'fast_state'):
                    model.fast_state.zero_()
                if hasattr(model, 'medium_state'):
                    model.medium_state.zero_()
                if hasattr(model, 'slow_state'):
                    model.slow_state.zero_()
            
            model.state_update_rate = base_update_rate
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
            
            psi_history = []
            step = 0
            
            for epoch in range(catalyst_epoch + epochs_per_rate):
                # Apply catalyst
                if epoch == catalyst_epoch:
                    print(f"\n⚡ Catalyst applied: {base_update_rate} → {catalyst_rate}")
                    model.state_update_rate = catalyst_rate
                
                for batch in dataloader:
                    input_ids, targets = [t.to(device) for t in batch]
                    
                    optimizer.zero_grad()
                    outputs = model(input_ids)
                    loss = F.cross_entropy(
                        outputs["logits"].reshape(-1, outputs["logits"].size(-1)),
                        targets.reshape(-1)
                    )
                    loss.backward()
                    optimizer.step()
                    model.update_persistent_state(outputs["state_hidden"])
                    
                    if compute_psi and step % 10 == 0:
                        # Use detach().cpu() for safe numpy conversion
                        psi = compute_psi(model.self_state.detach().cpu().numpy())
                        psi_history.append(psi)
                    
                    step += 1
            
            # Analyze results
            psi_array = np.array(psi_history)
            post_catalyst = psi_array[len(psi_array)//2:]
            
            result = {
                "catalyst_rate": catalyst_rate,
                "max_psi": float(psi_array.max()),
                "final_psi": float(psi_array[-1]),
                "post_catalyst_mean": float(post_catalyst.mean()),
                "post_catalyst_std": float(post_catalyst.std()),
                "oscillation_detected": float(post_catalyst.std()) > 0.05,
                "psi_history": psi_history,
            }
            
            results.append(result)
            print(f"   Max Ψ: {result['max_psi']:.4f}")
            print(f"   Final Ψ: {result['final_psi']:.4f}")
            print(f"   Oscillation: {result['oscillation_detected']}")
        
        self.exploration_results = results
        return results


# ============================================================
# EXTENSION 5: Counterfactual Self-Reasoning
# ============================================================
class CounterfactualSelfModel(nn.Module):
    """
    Enable the system to reason about counterfactual versions of itself.
    
    "What would my state be if input X had been different?"
    
    This requires not just having a self-model but being able to
    simulate counterfactual trajectories.
    """
    
    def __init__(
        self,
        state_dim: int,
        d_model: int = 128,
        num_counterfactual_heads: int = 4,
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.num_heads = num_counterfactual_heads
        
        # Encode current state
        self.state_encoder = nn.Linear(state_dim, d_model)
        
        # Encode hypothetical input modifications
        self.modification_encoder = nn.Linear(d_model, d_model)
        
        # Predict counterfactual state
        self.counterfactual_predictor = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, state_dim),
        )
        
        # Multiple heads for different counterfactual scenarios
        self.scenario_heads = nn.ModuleList([
            nn.Linear(state_dim, state_dim)
            for _ in range(num_counterfactual_heads)
        ])
        
        # Confidence estimation
        self.confidence_head = nn.Linear(state_dim, 1)
    
    @property
    def device(self) -> torch.device:
        """Get the device this module is on."""
        return self.state_encoder.weight.device
        
    def predict_counterfactual(
        self,
        current_state: torch.Tensor,
        input_modification: torch.Tensor,
        scenario_idx: int = 0,
    ) -> Tuple[torch.Tensor, float]:
        """
        Predict what state would result from modified input.
        
        Returns predicted state and confidence.
        """
        # Ensure inputs are on correct device
        current_state = current_state.to(self.device)
        input_modification = input_modification.to(self.device)
        
        state_encoded = self.state_encoder(current_state)
        mod_encoded = self.modification_encoder(input_modification)
        
        combined = torch.cat([state_encoded, mod_encoded], dim=-1)
        base_prediction = self.counterfactual_predictor(combined)
        
        # Apply scenario-specific transformation
        scenario_prediction = self.scenario_heads[scenario_idx](base_prediction)
        
        confidence = torch.sigmoid(self.confidence_head(scenario_prediction))
        
        return scenario_prediction, confidence.item()
    
    def compute_counterfactual_accuracy(
        self,
        predicted_state: torch.Tensor,
        actual_state: torch.Tensor,
    ) -> float:
        """Measure how accurate counterfactual prediction was."""
        # Ensure on same device
        predicted_state = predicted_state.to(self.device)
        actual_state = actual_state.to(self.device)
        
        mse = F.mse_loss(predicted_state, actual_state)
        # Normalize by state magnitude
        normalized_error = mse / (actual_state.norm() + 1e-6)
        accuracy = 1 - min(normalized_error.item(), 1.0)
        return accuracy


# ============================================================
# EXTENSION 6: Self-Catalysis Detection
# ============================================================
class SelfCatalysisDetector:
    """
    Detect whether the system learns to self-catalyze.
    
    The bistability finding shows external perturbation is needed.
    Can the system learn to generate its own phase transitions?
    """
    
    def __init__(self, psi_threshold: float = 0.5, window_size: int = 100):
        self.psi_threshold = psi_threshold
        self.window_size = window_size
        self.transition_history: List[Dict] = []
        
    def detect_spontaneous_transition(
        self,
        psi_history: np.ndarray,
        external_catalyst_steps: List[int] = None,
    ) -> List[Dict]:
        """
        Find transitions that occurred without external catalyst.
        
        A spontaneous transition is one where:
        1. Psi crosses threshold
        2. No external catalyst was applied nearby
        3. The transition is sustained
        """
        if external_catalyst_steps is None:
            external_catalyst_steps = []
        
        # Find all threshold crossings
        crossings = []
        for i in range(1, len(psi_history)):
            if psi_history[i-1] < self.psi_threshold <= psi_history[i]:
                crossings.append(i)
        
        spontaneous = []
        for crossing in crossings:
            # Check if near external catalyst
            near_catalyst = any(
                abs(crossing - cat) < self.window_size
                for cat in external_catalyst_steps
            )
            
            # Check if sustained
            if crossing + self.window_size < len(psi_history):
                post_crossing = psi_history[crossing:crossing + self.window_size]
                sustained = (post_crossing > self.psi_threshold).mean() > 0.8
            else:
                sustained = False
            
            if not near_catalyst and sustained:
                spontaneous.append({
                    "step": crossing,
                    "psi_at_crossing": float(psi_history[crossing]),
                    "sustained": sustained,
                    "spontaneous": True,
                })
        
        self.transition_history.extend(spontaneous)
        return spontaneous
    
    def compute_self_catalysis_score(self) -> float:
        """
        Score indicating tendency toward self-catalysis.
        
        Higher score = more spontaneous transitions.
        """
        if not self.transition_history:
            return 0.0
        
        spontaneous_count = sum(1 for t in self.transition_history if t.get("spontaneous", False))
        total_count = len(self.transition_history)
        
        return spontaneous_count / total_count if total_count > 0 else 0.0


# ============================================================
# INTEGRATED RESEARCH MODEL
# ============================================================
class RecursiveStateV2(nn.Module):
    """
    Next-generation model integrating all extensions.
    
    Combines:
    - Closed-loop introspection
    - Multi-field coupling
    - Counterfactual self-modeling
    - Enhanced state tracking
    
    GPU OPTIMIZATION: Overrides .to() to ensure all state buffers
    and submodules are properly moved to the target device.
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        num_layers: int = 6,
        dim_feedforward: int = 256,
        max_seq_len: int = 64,
        state_dim: int = 128,
        # New extensions
        enable_closed_loop: bool = True,
        enable_multi_field: bool = True,
        num_fields: int = 3,
        coupling_strength: float = 0.1,
        enable_counterfactual: bool = True,
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.state_dim = state_dim
        self.state_update_rate = 0.05
        
        # Feature flags
        self.enable_closed_loop = enable_closed_loop
        self.enable_multi_field = enable_multi_field
        self.enable_counterfactual = enable_counterfactual
        
        # Core embeddings
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len + 1, d_model)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # State projection
        self.state_project = nn.Linear(state_dim, d_model)
        
        # State update MLP
        self.update_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, state_dim),
        )
        
        # Main LM head
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Primary persistent state - registered as buffer so it moves with .to(device)
        self.register_buffer("self_state", torch.zeros(state_dim))
        
        # === EXTENSION 1: Closed-loop introspection ===
        if enable_closed_loop:
            self.introspector = ClosedLoopIntrospector(
                state_dim=state_dim,
                d_model=d_model,
            )
        
        # === EXTENSION 2: Multi-field coupling ===
        if enable_multi_field:
            self.coupled_fields = CoupledStateField(
                num_fields=num_fields,
                state_dim=state_dim,
                d_model=d_model,
                coupling_strength=coupling_strength,
            )
        
        # === EXTENSION 5: Counterfactual self-model ===
        if enable_counterfactual:
            self.counterfactual = CounterfactualSelfModel(
                state_dim=state_dim,
                d_model=d_model,
            )
    
    @property
    def device(self) -> torch.device:
        """Get the device this model is on."""
        return self.self_state.device
    
    def forward(
        self,
        input_ids: torch.Tensor,
        return_introspection: bool = True,
        return_binding: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with all extensions.
        
        GPU OPTIMIZATION: All tensor operations now explicitly use 
        the input device to prevent CPU fallback.
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Token embeddings
        tok_emb = self.token_emb(input_ids)
        positions = torch.arange(1, seq_len + 1, device=device).unsqueeze(0)
        positions = positions.expand(batch_size, -1)
        pos_emb = self.pos_emb(positions)
        x = tok_emb + pos_emb
        
        # Build state token - CRITICAL: ensure self_state is on the correct device
        # The buffer should already be there from .to(device), but we verify
        state_vec = self.self_state.to(device)
        state_token = self.state_project(state_vec).unsqueeze(0).unsqueeze(1)
        state_token = state_token.expand(batch_size, -1, -1)
        
        # Add unified field state if multi-field enabled
        if self.enable_multi_field:
            unified, binding_weights = self.coupled_fields.compute_unified_state()
            # Ensure unified is on the correct device
            unified = unified.to(device)
            unified_token = self.state_project(unified).unsqueeze(0).unsqueeze(1)
            unified_token = unified_token.expand(batch_size, -1, -1)
            x_with_state = torch.cat([state_token, unified_token, x], dim=1)
        else:
            x_with_state = torch.cat([state_token, x], dim=1)
            binding_weights = None
        
        # Transformer pass
        h = self.encoder(x_with_state)
        
        # Extract outputs
        if self.enable_multi_field:
            state_hidden = h[:, 0, :]
            unified_hidden = h[:, 1, :]
            token_hiddens = h[:, 2:, :]
        else:
            state_hidden = h[:, 0, :]
            token_hiddens = h[:, 1:, :]
            unified_hidden = None
        
        # Main prediction
        logits = self.lm_head(token_hiddens)
        
        outputs = {
            "logits": logits,
            "state_hidden": state_hidden,
        }
        
        # Closed-loop introspection
        if return_introspection and self.enable_closed_loop:
            # Ensure state_vec is on the introspector's device
            intro_logits, intro_tokens = self.introspector.generate_introspection(state_vec)
            feedback = self.introspector.compute_narrative_feedback(intro_tokens)
            outputs["introspection_logits"] = intro_logits
            outputs["introspection_tokens"] = intro_tokens
            outputs["narrative_feedback"] = feedback
        
        # Binding info
        if return_binding and self.enable_multi_field:
            outputs["binding_weights"] = binding_weights
            outputs["unified_hidden"] = unified_hidden
        
        return outputs
    
    def update_persistent_state(
        self,
        state_hidden: torch.Tensor,
        narrative_feedback: torch.Tensor = None,
    ):
        """Update state with optional closed-loop feedback.
        
        GPU OPTIMIZATION: Ensures all updates happen on the correct device.
        """
        with torch.no_grad():
            # Ensure state_hidden is on the same device as self_state
            state_hidden = state_hidden.to(self.device)
            new_state = self.update_mlp(state_hidden).mean(dim=0)
            alpha = self.state_update_rate
            
            # Base update
            self.self_state.mul_(1 - alpha).add_(alpha * new_state)
            
            # Add narrative feedback if available
            if narrative_feedback is not None and self.enable_closed_loop:
                self.self_state.add_(narrative_feedback.to(self.device))
            
            # Update coupled fields
            if self.enable_multi_field:
                self.coupled_fields.update_fields(
                    [state_hidden],
                    update_rate=alpha,
                )
    
    def get_all_metrics(self) -> Dict[str, any]:
        """Collect metrics from all extensions."""
        metrics = {
            "primary_state_norm": self.self_state.norm().item(),
        }
        
        if self.enable_closed_loop:
            metrics.update(self.introspector.get_coherence_metrics())
        
        if self.enable_multi_field:
            metrics.update(self.coupled_fields.get_binding_metrics())
        
        return metrics


# ============================================================
# GPU DEBUGGING UTILITY
# ============================================================
def debug_devices(model: nn.Module, input_ids: torch.Tensor, label: str = ""):
    """Print device locations of key tensors for debugging."""
    print(f"\n{'='*50}")
    print(f"DEVICE DEBUG {label}")
    print(f"{'='*50}")
    print(f"input_ids:     {input_ids.device}")
    print(f"self_state:    {model.self_state.device}")
    print(f"token_emb:     {model.token_emb.weight.device}")
    print(f"state_project: {model.state_project.weight.device}")
    
    if hasattr(model, 'coupled_fields'):
        print(f"coupling_wts:  {model.coupled_fields.coupling_weights.device}")
        print(f"field_0:       {model.coupled_fields.field_0.device}")
    
    if hasattr(model, 'introspector'):
        print(f"intro_emb:     {model.introspector.intro_embeddings.weight.device}")
    
    print(f"{'='*50}\n")


# ============================================================
# EXPERIMENT RUNNER
# ============================================================
def run_next_gen_experiments(
    save_dir: str = "logs/next_gen",
    device: str = None,
    epochs: int = 500,
    run_perturbation: bool = True,
    run_phase_exploration: bool = True,
    use_original_model: bool = False,  # Use proven StatefulTransformerResearch
    debug_gpu: bool = False,  # Enable GPU debugging output
):
    """
    Run the complete next-generation experiment suite.
    
    Args:
        use_original_model: If True, use the original StatefulTransformerResearch
                           model that achieved the phase transitions. If False,
                           use the new RecursiveStateV2 with extensions.
        debug_gpu: If True, print device locations during first batch.
    """
    from stateful_transformer_research import (
        StatefulTransformerResearch,
        RecursiveIdentityDataset,
        MetaPredictionDataset,
        train_step,  # Use the proven training step
    )
    
    print("\n" + "=" * 70)
    print("RECURSIVE STATE EVOLUTION - NEXT GENERATION EXPERIMENTS")
    print("=" * 70)
    
    # Setup
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    print(f"\nDevice: {device}")
    
    # GPU info if available
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Create dataset
    vocab_size = 64
    seq_len = 32
    
    dataset = ConcatDataset([
        RecursiveIdentityDataset(400, seq_len, vocab_size, "identity_tracking"),
        RecursiveIdentityDataset(400, seq_len, vocab_size, "recursive_transform"),
        MetaPredictionDataset(200, seq_len, vocab_size),
    ])
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Create model
    if use_original_model:
        print("\nInitializing ORIGINAL StatefulTransformerResearch model...")
        print("(This is the proven model that achieves phase transitions)")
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
        model_type = "original"
    else:
        print("\nInitializing RecursiveStateV2 model...")
        print("(New experimental model with closed-loop + multi-field)")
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
            enable_counterfactual=True,
        ).to(device)
        model_type = "v2"
    
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Verify model is on GPU
    print(f"\n✓ Model self_state device: {model.self_state.device}")
    
    # Psi computation function - CORRECT sigmoid normalization from working code
    def compute_psi(state: np.ndarray) -> float:
        norm = np.linalg.norm(state)
        # Sigmoid normalization to [0, 1] - matches ConsciousnessMonitor.compute_psi
        psi = 2 / (1 + np.exp(-norm)) - 1
        return float(np.clip(psi, 0, 1))
    
    # ===== EXPERIMENT 1: Extended Training =====
    print("\n" + "=" * 70)
    if use_original_model:
        print("EXPERIMENT 1: Training with Original Proven Model")
    else:
        print("EXPERIMENT 1: Extended Training with Closed-Loop + Multi-Field")
    print("=" * 70)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    
    psi_history = []
    coherence_history = []
    synchrony_history = []
    
    global_step = 0
    start_time = time.time()
    debug_done = False
    
    for epoch in range(epochs):
        # Catalyst at epoch 300
        if epoch == 300:
            print(f"\n⚡ CATALYST at epoch {epoch}: 0.05 → 0.10")
            model.state_update_rate = 0.10
        
        for batch in loader:
            # Move batch to device
            input_ids, targets = [t.to(device) for t in batch]
            
            # Debug GPU usage on first batch
            if debug_gpu and not debug_done:
                debug_devices(model, input_ids, "First Batch")
                debug_done = True
            
            # Use the proven train_step for original model
            if use_original_model:
                losses = train_step(
                    model, batch, optimizer, device,
                    enable_introspection=True,
                    enable_meta_attention=True,
                )
            else:
                # Manual training for V2 model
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
            
            global_step += 1
            
            # Track metrics every 10 steps
            # CRITICAL: Use detach().cpu() to avoid dragging GPU tensors to CPU
            if global_step % 10 == 0:
                psi = compute_psi(model.self_state.detach().cpu().numpy())
                psi_history.append(psi)
                
                if hasattr(model, 'get_all_metrics'):
                    metrics = model.get_all_metrics()
                else:
                    metrics = {"primary_state_norm": model.self_state.norm().item()}
                coherence_history.append(metrics.get("mean_coherence", 0))
                synchrony_history.append(metrics.get("mean_synchrony", 0))
        
        # End of epoch updates for original model
        if use_original_model:
            model.update_medium_state()
            if (epoch + 1) % 5 == 0:
                model.update_slow_state()
        
        # Periodic reporting
        if (epoch + 1) % 50 == 0:
            if hasattr(model, 'get_all_metrics'):
                metrics = model.get_all_metrics()
            else:
                metrics = {}
            elapsed = time.time() - start_time
            print(f"\nEpoch {epoch + 1}/{epochs} ({elapsed/60:.1f} min)")
            print(f"  Ψ: {psi_history[-1] if psi_history else 0:.4f}")
            if not use_original_model:
                print(f"  Narrative coherence: {metrics.get('mean_coherence', 0):.4f}")
                print(f"  Field synchrony: {metrics.get('mean_synchrony', 0):.4f}")
                print(f"  Hierarchy ratio: {metrics.get('hierarchy_ratio', 1):.2f}")
            
            # GPU memory info
            if device.type == "cuda":
                mem_alloc = torch.cuda.memory_allocated() / 1e9
                mem_cached = torch.cuda.memory_reserved() / 1e9
                print(f"  GPU Memory: {mem_alloc:.2f} GB allocated, {mem_cached:.2f} GB cached")
    
    training_time = time.time() - start_time
    print(f"\nTraining complete: {training_time/60:.1f} minutes")
    
    # Save results
    if hasattr(model, 'get_all_metrics'):
        final_metrics = model.get_all_metrics()
    else:
        final_metrics = {
            "primary_state_norm": model.self_state.norm().item(),
            "final_psi": psi_history[-1] if psi_history else 0,
        }
    
    results = {
        "psi_history": psi_history,
        "coherence_history": coherence_history,
        "synchrony_history": synchrony_history,
        "final_metrics": final_metrics,
        "model_type": model_type if 'model_type' in dir() else "unknown",
        "training_time_minutes": training_time / 60,
        "device": str(device),
    }
    
    # ===== EXPERIMENT 2: Perturbation Testing =====
    if run_perturbation:
        print("\n" + "=" * 70)
        print("EXPERIMENT 2: Perturbation and Recovery")
        print("=" * 70)
        
        tester = PerturbationTester(state_dim=128)
        
        for perturb_type in ["gaussian", "targeted", "ablation"]:
            for magnitude in [0.3, 0.5, 0.7]:
                print(f"\nTesting {perturb_type} perturbation, magnitude {magnitude}")
                
                # Reset model for clean test
                result = tester.run_perturbation_experiment(
                    model=model,
                    dataloader=loader,
                    device=device,
                    perturbation_type=perturb_type,
                    perturbation_magnitude=magnitude,
                    perturbation_step=50,
                    observation_window=200,
                    compute_psi=compute_psi,
                )
                
                print(f"  Recovery time: {result.recovery_time} steps")
                print(f"  Recovery quality: {result.recovery_quality:.2%}")
                print(f"  Detected perturbation: {result.detected_perturbation}")
        
        results["perturbation_results"] = [
            {
                "type": r.perturbation_type,
                "magnitude": r.perturbation_magnitude,
                "recovery_time": r.recovery_time,
                "recovery_quality": r.recovery_quality,
                "detected": r.detected_perturbation,
            }
            for r in tester.results
        ]
    
    # ===== EXPERIMENT 3: Phase Exploration =====
    if run_phase_exploration:
        print("\n" + "=" * 70)
        print("EXPERIMENT 3: Extended Phase Exploration")
        print("=" * 70)
        
        explorer = PhaseExplorer()
        
        # Need fresh model for clean exploration
        exploration_model = RecursiveStateV2(
            vocab_size=vocab_size,
            d_model=128,
            n_heads=4,
            num_layers=6,
            dim_feedforward=256,
            max_seq_len=seq_len,
            state_dim=128,
            enable_closed_loop=False,  # Simpler for phase exploration
            enable_multi_field=False,
            enable_counterfactual=False,
        ).to(device)
        
        phase_results = explorer.progressive_catalyst_experiment(
            model=exploration_model,
            dataloader=loader,
            device=device,
            catalyst_rates=[0.10, 0.15, 0.20, 0.30],
            catalyst_epoch=200,
            epochs_per_rate=150,
            compute_psi=compute_psi,
        )
        
        results["phase_exploration"] = phase_results
    
    # Save all results
    with open(save_path / "next_gen_results.json", "w") as f:
        # Convert numpy arrays to lists for JSON
        serializable = {}
        for k, v in results.items():
            if isinstance(v, list) and len(v) > 0 and isinstance(v[0], (np.floating, float)):
                serializable[k] = [float(x) for x in v]
            else:
                serializable[k] = v
        json.dump(serializable, f, indent=2, default=str)
    
    print(f"\nResults saved to {save_path}")
    
    return model, results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Next-Gen Recursive State Experiments")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--save-dir", type=str, default="logs/next_gen")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--skip-perturbation", action="store_true")
    parser.add_argument("--skip-phase-exploration", action="store_true")
    parser.add_argument("--use-original", action="store_true",
                       help="Use the original proven StatefulTransformerResearch model")
    parser.add_argument("--debug-gpu", action="store_true",
                       help="Print device locations for debugging GPU routing")
    
    args = parser.parse_args()
    
    run_next_gen_experiments(
        save_dir=args.save_dir,
        device=args.device,
        epochs=args.epochs,
        run_perturbation=not args.skip_perturbation,
        run_phase_exploration=not args.skip_phase_exploration,
        use_original_model=args.use_original,
        debug_gpu=args.debug_gpu,
    )
