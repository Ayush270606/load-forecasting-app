import torch
import torch.nn as nn
 
 
class Attention(nn.Module):
    """
    Additive (Bahdanau-style) attention over LSTM hidden states.
 
    Slides "Attention Mechanism" slide:
        e_i  = vᵀ tanh(W_h h_i + b_h)      -- score
        α_i  = softmax(e_i)                 -- weights (sum to 1)
        c    = Σ α_i h_i                    -- context vector
 
    The context vector c has shape [B, hidden_dim] — the same as a
    single hidden state, so the downstream Dense layer is unchanged.
    """
 
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim)   # W_h in slides
        self.v = nn.Linear(hidden_dim, 1, bias=False) # v in slides
 
    def forward(self, H: torch.Tensor):
        """
        Parameters
        ----------
        H : [B, seq_len, hidden_dim]  — all LSTM hidden states
 
        Returns
        -------
        context : [B, hidden_dim]
        weights : [B, seq_len, 1]    — softmax attention weights
        """
        # Score: e_i = v tanh(W h_i)  → [B, seq_len, 1]
        score = self.v(torch.tanh(self.W(H)))
 
        # Softmax over the sequence dimension (dim=1)
        weights = torch.softmax(score, dim=1)          # [B, seq_len, 1]
 
        # Weighted sum: c = Σ α_i h_i  → [B, hidden_dim]
        context = torch.sum(weights * H, dim=1)        # [B, hidden_dim]
 
        return context, weights
 
 
class LSTMAttention(nn.Module):
    """
    LSTM + Attention probabilistic forecaster.
 
    Pipeline (slides "System Architecture"):
        Input [B, seq_len, input_dim]
        → LSTM   → H [B, seq_len, hidden_dim]
        → Attention → context [B, hidden_dim]
        → Dense  → [μ, log σ²] each shape [B]
 
    FIX CE1 / D2:
    - input_dim is now a constructor argument so it matches the
      actual number of features in the dataset (load + weather +
      calendar), not a hard-coded constant.
    - mu and log_var are explicitly shape [B] (squeezed from [B,1])
      so downstream loss / metrics see consistent 1-D tensors.
    """
 
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
 
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,   # expects [B, seq_len, input_dim]
        )
        self.attn = Attention(hidden_dim)
 
        # Two separate heads are cleaner than slicing a [B,2] tensor;
        # identical in practice but avoids the [:, 0] / [:, 1] pattern
        # that becomes confusing when output_dim grows.
        self.fc_mu      = nn.Linear(hidden_dim, 1)
        self.fc_log_var = nn.Linear(hidden_dim, 1)
 
    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x : [B, seq_len, input_dim]
 
        Returns
        -------
        mu          : [B]          predicted mean load
        log_var     : [B]          predicted log-variance
        attn_weights: [B, seq_len, 1]
        """
        # LSTM over the full sequence
        H, _ = self.lstm(x)                       # [B, seq_len, hidden_dim]
 
        # Attention-weighted context
        context, attn_weights = self.attn(H)      # [B, hidden_dim], [B, T, 1]
 
        # Probabilistic output heads
        mu      = self.fc_mu(context).squeeze(-1)       # [B]
        log_var = self.fc_log_var(context).squeeze(-1)  # [B]
 
        return mu, log_var, attn_weights