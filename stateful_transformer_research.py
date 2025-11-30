"""
Stateful Transformer Research Framework
========================================

A modular architecture for studying persistent self-state, introspection,
and recursive self-reference in neural networks.

Phases:
1. State logging and observation
2. Introspection head for self-reporting
3. Symbolic predicate overlay
4. Recursive task testing
5. Meta-attention and multi-timescale memory
6. Full research model scaling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Optional
import json
from pathlib import Path


# ============================================================
# CORE: Enhanced Stateful Transformer
# ============================================================
class StatefulTransformerResearch(nn.Module):
    """
    Enhanced transformer with:
    - Persistent self-state
    - Introspection head
    - Symbolic predicate layer
    - Meta-attention
    - Multi-timescale memory
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        max_seq_len: int = 64,
        state_dim: int = 64,
        state_update_rate: float = 0.05,
        # Introspection settings
        enable_introspection: bool = True,
        introspection_vocab_size: int = 128,
        # Symbolic settings
        enable_symbolic: bool = True,
        num_predicates: int = 16,
        # Meta-attention settings
        enable_meta_attention: bool = True,
        # Multi-timescale settings
        enable_multiscale_memory: bool = True,
        fast_state_dim: int = 32,
        medium_state_dim: int = 64,
        slow_state_dim: int = 32,
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.state_dim = state_dim
        self.state_update_rate = state_update_rate
        
        # Feature flags
        self.enable_introspection = enable_introspection
        self.enable_symbolic = enable_symbolic
        self.enable_meta_attention = enable_meta_attention
        self.enable_multiscale_memory = enable_multiscale_memory
        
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
        
        # Primary persistent state
        self.register_buffer("self_state", torch.zeros(state_dim))
        
        # === PHASE 2: Introspection Head ===
        if enable_introspection:
            self.introspection_head = nn.Sequential(
                nn.Linear(state_dim, d_model),
                nn.ReLU(),
                nn.Linear(d_model, introspection_vocab_size),
            )
            self.introspection_vocab_size = introspection_vocab_size
        
        # === PHASE 3: Symbolic Predicate Layer ===
        if enable_symbolic:
            self.num_predicates = num_predicates
            # Map state → predicate logits
            self.predicate_extractor = nn.Linear(state_dim, num_predicates)
            # Predicate embeddings to feed back
            self.predicate_emb = nn.Embedding(num_predicates, d_model)
            # Store active predicates
            self.register_buffer("active_predicates", torch.zeros(num_predicates))
        
        # === PHASE 5: Meta-Attention ===
        if enable_meta_attention:
            # Attention pattern self-monitoring
            self.meta_attention = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=2,
                batch_first=True,
            )
            self.meta_mlp = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Linear(d_model // 2, state_dim),
            )
        
        # === PHASE 5: Multi-timescale Memory ===
        if enable_multiscale_memory:
            self.fast_state_dim = fast_state_dim
            self.medium_state_dim = medium_state_dim
            self.slow_state_dim = slow_state_dim
            
            # Fast state (per batch)
            self.register_buffer("fast_state", torch.zeros(fast_state_dim))
            self.fast_update = nn.Linear(d_model, fast_state_dim)
            self.fast_project = nn.Linear(fast_state_dim, d_model)
            
            # Medium state (per epoch)
            self.register_buffer("medium_state", torch.zeros(medium_state_dim))
            self.medium_update = nn.Linear(d_model, medium_state_dim)
            self.medium_project = nn.Linear(medium_state_dim, d_model)
            
            # Slow state (milestone checkpoints)
            self.register_buffer("slow_state", torch.zeros(slow_state_dim))
            self.slow_update = nn.Linear(state_dim, slow_state_dim)
            self.slow_project = nn.Linear(slow_state_dim, d_model)
            
            self.fast_update_rate = 0.3
            self.medium_update_rate = 0.1
            self.slow_update_rate = 0.01
    
    def forward(
        self,
        input_ids: torch.Tensor,
        return_introspection: bool = False,
        return_predicates: bool = False,
        return_meta_attention: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with optional auxiliary outputs.
        
        Returns:
            Dict containing:
            - logits: next token predictions
            - state_hidden: state slot hidden vector
            - introspection_logits (optional)
            - predicate_logits (optional)
            - meta_attn_weights (optional)
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Token embeddings
        tok_emb = self.token_emb(input_ids)
        
        # Positional embeddings
        positions = torch.arange(1, seq_len + 1, device=device).unsqueeze(0)
        positions = positions.expand(batch_size, -1)
        pos_emb = self.pos_emb(positions)
        
        x = tok_emb + pos_emb
        
        # Build state token from persistent vector
        state_vec = self.self_state
        state_token = self.state_project(state_vec).unsqueeze(0).unsqueeze(1)
        state_token = state_token.expand(batch_size, -1, -1)
        
        # Add multi-timescale memory if enabled
        if self.enable_multiscale_memory:
            fast_contribution = self.fast_project(self.fast_state)
            medium_contribution = self.medium_project(self.medium_state)
            slow_contribution = self.slow_project(self.slow_state)
            
            # Add to state token
            state_token = state_token + fast_contribution.unsqueeze(0).unsqueeze(1)
            state_token = state_token + medium_contribution.unsqueeze(0).unsqueeze(1)
            state_token = state_token + slow_contribution.unsqueeze(0).unsqueeze(1)
        
        # Add symbolic predicates if enabled
        if self.enable_symbolic:
            # Get top active predicates
            top_k = 3
            _, top_pred_idx = torch.topk(self.active_predicates, k=top_k)
            pred_embs = self.predicate_emb(top_pred_idx)
            pred_token = pred_embs.mean(dim=0).unsqueeze(0).unsqueeze(1)
            pred_token = pred_token.expand(batch_size, -1, -1)
            
            # Concatenate: [state, predicates, tokens]
            x_with_state = torch.cat([state_token, pred_token, x], dim=1)
        else:
            # Just prepend state token
            x_with_state = torch.cat([state_token, x], dim=1)
        
        # Transformer pass
        h = self.encoder(x_with_state)
        
        # Extract outputs
        if self.enable_symbolic:
            state_hidden = h[:, 0, :]
            pred_hidden = h[:, 1, :]
            token_hiddens = h[:, 2:, :]
        else:
            state_hidden = h[:, 0, :]
            token_hiddens = h[:, 1:, :]
        
        # Main next-token prediction
        logits = self.lm_head(token_hiddens)
        
        # Prepare output dictionary
        outputs = {
            "logits": logits,
            "state_hidden": state_hidden,
        }
        
        # === PHASE 2: Introspection ===
        if return_introspection and self.enable_introspection:
            introspection_logits = self.introspection_head(state_vec)
            outputs["introspection_logits"] = introspection_logits
        
        # === PHASE 3: Predicates ===
        if return_predicates and self.enable_symbolic:
            predicate_logits = self.predicate_extractor(state_vec)
            outputs["predicate_logits"] = predicate_logits
        
        # === PHASE 5: Meta-Attention ===
        if return_meta_attention and self.enable_meta_attention:
            # Self-attention on hidden states
            meta_out, meta_weights = self.meta_attention(
                token_hiddens, token_hiddens, token_hiddens
            )
            meta_summary = self.meta_mlp(meta_out.mean(dim=1))
            outputs["meta_summary"] = meta_summary
            outputs["meta_attn_weights"] = meta_weights
        
        return outputs
    
    def update_persistent_state(
        self,
        state_hidden: torch.Tensor,
        meta_summary: Optional[torch.Tensor] = None,
    ):
        """Update all persistent memory systems."""
        with torch.no_grad():
            # Primary state update
            new_state = self.update_mlp(state_hidden).mean(dim=0)
            alpha = self.state_update_rate
            self.self_state.mul_(1 - alpha).add_(alpha * new_state)
            
            # Multi-timescale updates
            if self.enable_multiscale_memory:
                # Fast state (every batch)
                fast_new = self.fast_update(state_hidden).mean(dim=0)
                self.fast_state.mul_(1 - self.fast_update_rate).add_(
                    self.fast_update_rate * fast_new
                )
            
            # Meta-attention contribution
            if meta_summary is not None and self.enable_meta_attention:
                meta_contribution = meta_summary.mean(dim=0)
                self.self_state.mul_(0.95).add_(0.05 * meta_contribution)
    
    def update_medium_state(self):
        """Update medium-timescale memory (call per epoch)."""
        if self.enable_multiscale_memory:
            with torch.no_grad():
                # Summarize primary state → medium state
                medium_new = self.medium_update(
                    self.state_project(self.self_state)
                )
                self.medium_state.mul_(1 - self.medium_update_rate).add_(
                    self.medium_update_rate * medium_new
                )
    
    def update_slow_state(self):
        """Update slow-timescale memory (call at milestones)."""
        if self.enable_multiscale_memory:
            with torch.no_grad():
                slow_new = self.slow_update(self.self_state)
                self.slow_state.mul_(1 - self.slow_update_rate).add_(
                    self.slow_update_rate * slow_new
                )
    
    def update_predicates(self, predicate_logits: torch.Tensor):
        """Update symbolic predicate activations."""
        if self.enable_symbolic:
            with torch.no_grad():
                # Soft update of predicate strengths
                new_preds = torch.sigmoid(predicate_logits.mean(dim=0))
                self.active_predicates.mul_(0.9).add_(0.1 * new_preds)


# ============================================================
# PHASE 1: State Logging System
# ============================================================
class StateLogger:
    """Tracks and logs model internal states over training."""
    
    def __init__(self, log_dir: Path = Path("logs")):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True, parents=True)
        
        self.state_history = []
        self.fast_state_history = []
        self.medium_state_history = []
        self.slow_state_history = []
        self.predicate_history = []
        self.loss_history = []
        self.introspection_history = []
        
        self.epoch_metadata = []
    
    def log_state(
        self,
        epoch: int,
        step: int,
        model: StatefulTransformerResearch,
        loss: float,
        introspection_tokens: Optional[List[int]] = None,
    ):
        """Log current model state."""
        self.state_history.append({
            'epoch': epoch,
            'step': step,
            'state': model.self_state.cpu().clone().numpy(),
        })
        
        if model.enable_multiscale_memory:
            self.fast_state_history.append(model.fast_state.cpu().clone().numpy())
            self.medium_state_history.append(model.medium_state.cpu().clone().numpy())
            self.slow_state_history.append(model.slow_state.cpu().clone().numpy())
        
        if model.enable_symbolic:
            self.predicate_history.append(model.active_predicates.cpu().clone().numpy())
        
        self.loss_history.append(loss)
        
        if introspection_tokens is not None:
            self.introspection_history.append({
                'epoch': epoch,
                'step': step,
                'tokens': introspection_tokens,
            })
    
    def log_epoch_end(
        self,
        epoch: int,
        avg_loss: float,
        state_norm: float,
        additional_metrics: Optional[Dict] = None,
    ):
        """Log epoch-level summary."""
        metadata = {
            'epoch': epoch,
            'avg_loss': avg_loss,
            'state_norm': state_norm,
        }
        if additional_metrics:
            metadata.update(additional_metrics)
        
        self.epoch_metadata.append(metadata)
    
    def save(self, filename: str = "state_log.npz"):
        """Save all logged data."""
        save_path = self.log_dir / filename
        
        np.savez(
            save_path,
            state_history=np.array([s['state'] for s in self.state_history]),
            loss_history=np.array(self.loss_history),
            epoch_metadata=self.epoch_metadata,
            fast_state_history=np.array(self.fast_state_history) if self.fast_state_history else None,
            medium_state_history=np.array(self.medium_state_history) if self.medium_state_history else None,
            slow_state_history=np.array(self.slow_state_history) if self.slow_state_history else None,
            predicate_history=np.array(self.predicate_history) if self.predicate_history else None,
        )
        
        # Save introspection as JSON
        if self.introspection_history:
            intro_path = self.log_dir / "introspection_log.json"
            with open(intro_path, 'w') as f:
                json.dump(self.introspection_history, f, indent=2)
        
        print(f"Saved state logs to {save_path}")
    
    def get_state_trajectory(self) -> np.ndarray:
        """Get full state trajectory as numpy array."""
        return np.array([s['state'] for s in self.state_history])


# ============================================================
# PHASE 4: Recursive Task Datasets
# ============================================================
class RecursiveIdentityDataset(Dataset):
    """
    Dataset that tests identity persistence and recursion.
    
    Tasks:
    - Remember a symbol introduced earlier
    - Track recursive transformations (A→AB, B→BA)
    - Predict self-state consistency
    """
    
    def __init__(
        self,
        num_sequences: int = 1000,
        seq_len: int = 32,
        vocab_size: int = 64,
        task_type: str = "identity_tracking",
    ):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.task_type = task_type
        
        self.data = []
        
        for _ in range(num_sequences):
            if task_type == "identity_tracking":
                seq = self._generate_identity_tracking()
            elif task_type == "recursive_transform":
                seq = self._generate_recursive_transform()
            elif task_type == "symbol_consistency":
                seq = self._generate_symbol_consistency()
            else:
                # Default random
                seq = torch.randint(1, vocab_size, (seq_len + 1,))
            
            # VALIDATION: Ensure correct length
            if seq.shape[0] != seq_len + 1:
                raise ValueError(
                    f"Generated sequence has wrong length! "
                    f"Expected {seq_len + 1}, got {seq.shape[0]} "
                    f"(task_type={task_type})"
                )
            
            self.data.append(seq)
    
    def _generate_identity_tracking(self) -> torch.Tensor:
        """Generate sequence where a 'key' symbol must be remembered."""
        seq = torch.zeros(self.seq_len + 1, dtype=torch.long)
        
        # Special tokens
        KEY_TOKEN = 1
        RECALL_TOKEN = 2
        SEPARATOR = 3
        
        # Plant key symbol early
        key_pos = np.random.randint(2, 8)
        key_value = np.random.randint(10, 30)
        
        seq[key_pos] = KEY_TOKEN
        seq[key_pos + 1] = key_value
        seq[key_pos + 2] = SEPARATOR
        
        # Fill middle with noise
        noise_start = key_pos + 3
        noise_end = self.seq_len - 5
        seq[noise_start:noise_end] = torch.randint(
            4, self.vocab_size, (noise_end - noise_start,)
        )
        
        # Ask for recall
        recall_pos = self.seq_len - 3
        seq[recall_pos] = RECALL_TOKEN
        seq[recall_pos + 1] = SEPARATOR
        seq[recall_pos + 2] = key_value  # Target
        
        return seq
    
    def _generate_recursive_transform(self) -> torch.Tensor:
        """Generate L-system style recursive sequences."""
        seq = torch.zeros(self.seq_len + 1, dtype=torch.long)
        
        # Rules: A(10) → AB(10,11), B(11) → BA(11,10)
        A_TOKEN = 10
        B_TOKEN = 11
        
        current = [A_TOKEN]
        for _ in range(4):  # Apply rules recursively
            next_seq = []
            for token in current:
                if token == A_TOKEN:
                    next_seq.extend([A_TOKEN, B_TOKEN])
                elif token == B_TOKEN:
                    next_seq.extend([B_TOKEN, A_TOKEN])
                else:
                    next_seq.append(token)
            current = next_seq
            if len(current) >= self.seq_len + 1:
                break
        
        # Fill sequence - ensure we fill exactly seq_len + 1 positions
        fill_length = min(len(current), self.seq_len + 1)
        seq[:fill_length] = torch.tensor(
            current[:fill_length], dtype=torch.long
        )
        
        # If sequence is too short, pad with the pattern
        if fill_length < self.seq_len + 1:
            # Repeat the pattern to fill
            pattern = current if current else [A_TOKEN, B_TOKEN]
            pos = fill_length
            while pos < self.seq_len + 1:
                for token in pattern:
                    if pos >= self.seq_len + 1:
                        break
                    seq[pos] = token
                    pos += 1
        
        return seq
    
    def _generate_symbol_consistency(self) -> torch.Tensor:
        """Generate sequences testing consistency of symbolic mapping."""
        seq = torch.zeros(self.seq_len + 1, dtype=torch.long)
        
        # Pick a "theme" symbol
        theme = np.random.randint(20, 40)
        
        # Repeat theme with variations
        for i in range(0, self.seq_len, 4):
            if i + 3 < self.seq_len:
                seq[i] = theme
                seq[i + 1] = theme + 1
                seq[i + 2] = np.random.randint(5, 15)  # Noise
                seq[i + 3] = theme  # Consistency check
        
        return seq
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        seq = self.data[idx]
        x = seq[:-1]
        y = seq[1:]
        return x, y


class MetaPredictionDataset(Dataset):
    """Dataset for predicting model's own future state."""
    
    def __init__(
        self,
        num_sequences: int = 500,
        seq_len: int = 32,
        vocab_size: int = 64,
    ):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        
        # Generate sequences with clear patterns
        self.data = []
        for _ in range(num_sequences):
            # Pattern: repeating motifs with slight drift
            motif_len = 4
            motif = torch.randint(1, vocab_size // 2, (motif_len,))
            
            seq = []
            # Generate enough iterations to ensure we have seq_len + 1 elements
            num_iterations = (seq_len + 1 + motif_len - 1) // motif_len  # Ceiling division
            for i in range(num_iterations):
                # Add drift
                drift = torch.randint(-2, 3, (motif_len,))
                drifted = torch.clamp(motif + drift, 1, vocab_size - 1)
                seq.extend(drifted.tolist())
            
            # Ensure exactly seq_len + 1 elements
            seq = torch.tensor(seq[:seq_len + 1], dtype=torch.long)
            
            # Validation
            if seq.shape[0] != seq_len + 1:
                raise ValueError(
                    f"MetaPredictionDataset generated wrong length! "
                    f"Expected {seq_len + 1}, got {seq.shape[0]}"
                )
            
            self.data.append(seq)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        seq = self.data[idx]
        x = seq[:-1]
        y = seq[1:]
        return x, y


# ============================================================
# Training Functions
# ============================================================
def train_step(
    model: StatefulTransformerResearch,
    batch: Tuple[torch.Tensor, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    enable_introspection: bool = False,
    enable_meta_attention: bool = False,
) -> Dict[str, float]:
    """
    Single training step with optional auxiliary losses.
    
    Returns:
        Dict of losses
    """
    model.train()
    input_ids, targets = [t.to(device) for t in batch]
    
    optimizer.zero_grad()
    
    # Forward pass
    outputs = model(
        input_ids,
        return_introspection=enable_introspection,
        return_predicates=model.enable_symbolic,
        return_meta_attention=enable_meta_attention,
    )
    
    logits = outputs["logits"]
    state_hidden = outputs["state_hidden"]
    
    # Main language modeling loss
    B, T, V = logits.shape
    loss_fn = nn.CrossEntropyLoss()
    lm_loss = loss_fn(logits.reshape(B * T, V), targets.reshape(B * T))
    
    total_loss = lm_loss
    losses = {"lm_loss": lm_loss.item()}
    
    # Optional: Introspection regularization
    # (Encourage diverse introspection tokens)
    if enable_introspection and "introspection_logits" in outputs:
        intro_logits = outputs["introspection_logits"]
        # Entropy regularization (encourage exploration)
        intro_probs = F.softmax(intro_logits, dim=-1)
        intro_entropy = -(intro_probs * torch.log(intro_probs + 1e-9)).sum(dim=-1).mean()
        intro_loss = -0.01 * intro_entropy  # Negative because we want high entropy
        total_loss = total_loss + intro_loss
        losses["intro_loss"] = intro_loss.item()
    
    # Backprop
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    
    # Update persistent states (after optimizer step)
    meta_summary = outputs.get("meta_summary", None)
    model.update_persistent_state(state_hidden, meta_summary)
    
    # Update predicates if available
    if "predicate_logits" in outputs:
        model.update_predicates(outputs["predicate_logits"])
    
    losses["total_loss"] = total_loss.item()
    return losses


def evaluate_introspection(
    model: StatefulTransformerResearch,
    num_samples: int = 5,
) -> List[int]:
    """Generate introspection tokens from current state."""
    if not model.enable_introspection:
        return []
    
    model.eval()
    with torch.no_grad():
        intro_logits = model.introspection_head(model.self_state)
        # Sample top-k tokens
        k = min(num_samples, model.introspection_vocab_size)
        top_tokens = torch.topk(intro_logits, k=k).indices.cpu().tolist()
    
    return top_tokens


# ============================================================
# Main Training Loop
# ============================================================
def run_research_training(
    model: StatefulTransformerResearch,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int = 10,
    logger: Optional[StateLogger] = None,
    log_every: int = 50,
    enable_introspection_loss: bool = True,
    enable_meta_attention_loss: bool = True,
):
    """Main training loop with comprehensive logging."""
    
    if logger is None:
        logger = StateLogger()
    
    global_step = 0
    
    for epoch in range(num_epochs):
        epoch_losses = defaultdict(list)
        
        for batch_idx, batch in enumerate(train_loader):
            losses = train_step(
                model,
                batch,
                optimizer,
                device,
                enable_introspection=enable_introspection_loss,
                enable_meta_attention=enable_meta_attention_loss,
            )
            
            for k, v in losses.items():
                epoch_losses[k].append(v)
            
            # Periodic logging
            if global_step % log_every == 0:
                introspection_tokens = evaluate_introspection(model)
                logger.log_state(
                    epoch=epoch,
                    step=global_step,
                    model=model,
                    loss=losses["total_loss"],
                    introspection_tokens=introspection_tokens,
                )
            
            global_step += 1
        
        # End of epoch updates
        model.update_medium_state()
        
        # Milestone slow state update (every 5 epochs)
        if (epoch + 1) % 5 == 0:
            model.update_slow_state()
        
        # Compute epoch metrics
        avg_loss = np.mean(epoch_losses["total_loss"])
        state_norm = model.self_state.norm().item()
        
        additional_metrics = {}
        if model.enable_multiscale_memory:
            additional_metrics["fast_state_norm"] = model.fast_state.norm().item()
            additional_metrics["medium_state_norm"] = model.medium_state.norm().item()
            additional_metrics["slow_state_norm"] = model.slow_state.norm().item()
        
        if model.enable_symbolic:
            additional_metrics["active_predicates_mean"] = model.active_predicates.mean().item()
            additional_metrics["active_predicates_max"] = model.active_predicates.max().item()
        
        logger.log_epoch_end(epoch, avg_loss, state_norm, additional_metrics)
        
        # Print progress
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print(f"  Loss: {avg_loss:.4f}")
        print(f"  State norm: {state_norm:.4f}")
        if model.enable_multiscale_memory:
            print(f"  Fast state norm: {additional_metrics['fast_state_norm']:.4f}")
            print(f"  Medium state norm: {additional_metrics['medium_state_norm']:.4f}")
            print(f"  Slow state norm: {additional_metrics['slow_state_norm']:.4f}")
        if model.enable_symbolic:
            print(f"  Active predicates (mean): {additional_metrics['active_predicates_mean']:.4f}")
        
        # Show introspection
        if model.enable_introspection and (epoch + 1) % 5 == 0:
            intro_tokens = evaluate_introspection(model, num_samples=10)
            print(f"  Introspection tokens: {intro_tokens}")
    
    return logger


if __name__ == "__main__":
    print("Stateful Transformer Research Framework")
    print("=" * 60)
    print("\nThis module provides the core architecture.")
    print("See demo_training.py for usage examples.")
