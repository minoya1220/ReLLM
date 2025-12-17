
import torch
import torch.nn as nn
from einops import rearrange

class ReLinear(nn.Module):
  def __init__(self, d_in, d_out, bias: bool = False):
    super().__init__()
    self.d_in = d_in
    self.d_out = d_out
    std = (2/(self.d_in+self.d_out)) ** 0.5

    self.weight = nn.Parameter(torch.nn.init.trunc_normal_(torch.empty(d_in, d_out), std, -3 * std, 3 * std))
    self.bias = nn.Parameter(torch.zeros(d_out)) if bias else None


  def forward(self, x):
    out = x @ self.weight
    if self.bias is not None:
      out += self.bias
    return out



def resoftmax(x: torch.Tensor, dim: int):
  max = x.amax(dim, keepdim=True)
  output = torch.exp(x - max) / torch.sum(torch.exp(x - max), dim, keepdim=True)
  return output


def rescaled_dot_prod_attn(Q, K, V, mask=None):
  d_k = Q.shape[-1]
  O = torch.einsum('... seq_Q dim, ... seq_K dim -> ... seq_Q seq_K', Q, K) # Q @ K.T 
  O /= d_k ** 0.5

  if mask is not None:
    O.masked_fill_(mask, float('-inf'))
  O = resoftmax(O, -1)

  return O @ V



class ReMHA(nn.Module):
  def __init__(self, d_model, num_heads, rope):
    super().__init__()
    assert d_model % num_heads == 0
    self.num_heads = num_heads
    self.rope = rope

    self.q = ReLinear(d_model, d_model)
    self.k = ReLinear(d_model, d_model)
    self.v = ReLinear(d_model, d_model)
    self.o = ReLinear(d_model, d_model)

  def forward(self, x, token_positions=None, attn_mask=None):
    Q = self.q(x)
    K = self.k(x)
    V = self.v(x)

    # Q, K, V are all batch, seq, d_model
    Q = rearrange(Q, "... s (h d) -> ... h s d", h=self.num_heads)
    K = K.view(Q.shape)
    V = V.view(Q.shape)

    Q = self.rope(Q, token_positions)
    K = self.rope(K, token_positions)

    out = rescaled_dot_prod_attn(Q,K,V, mask=attn_mask)
    
    out = rearrange(out, "... h s d -> ... s (h d)")
    return self.o(out)


# class ReMLA(nn.Module):
#     def __init__(self, d_model, num_heads, d_hidden, rope):
#       super().__init__()
#       self.num_heads = num_heads
#       self.rope = rope
      
#       # mla d_hidden should be around 1/10 d_model, can set it to more if less compression is ok
#       self.q = ReLinear(d_model, d_model)
#       self.kv = ReLinear(d_model, d_hidden) 
#       self.uk = ReLinear(d_hidden, d_model)
#       self.uv = ReLinear(d_hidden, d_model)
#       self.o = ReLinear(d_model, d_model)

#     def forward(self, x, token_positions=None, attn_mask=None):
#       c = self.kv(x) # cache this during prefill

#       Q = self.q(x)      
#       K = self.uk(c)
#       V = self.uv(c)

      


      




class ReRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float=1e-5, weights: bool=True):
      super().__init__()
      self.eps = eps

      # some modern architectures use weightless RMSNorm
      self.w = nn.Parameter(torch.ones(d_model)) if weights else None
    
    def forward(self, x):
      rms = x / (x.square().mean(-1, keepdim=True) + self.eps).sqrt() # x / RMS(x)
      return rms * self.w if self.w else rms




def resilu(x):
  return x * x.sigmoid()


def rerelu(x):
  return x.clamp(min=0)



class ReFFN(nn.Module):
  def __init__(self, d_model: int, d_hidden: int):
    super().__init__()

    self.w_1 = ReLinear(d_model, d_hidden)
    self.w_2 = ReLinear(d_model, d_hidden)
    self.w_3 = ReLinear(d_hidden, d_model)
  
  def forward(self, x):
    return self.w_3(resilu(self.w_1(x)) * self.w_2(x))



class ReRoPE(nn.Module):
  def __init__(self, d_k, theta, max_seq_len):
    super().__init__()
    self.theta = theta
    self.d_k = d_k
    self.max_seq_len = max_seq_len

    angles = 1.0 / theta ** (torch.arange(0,d_k,2) / d_k)
    angles = torch.arange(0, max_seq_len) [:,None] * angles[None, :]
    freqs_cis = torch.polar(torch.ones_like(angles), angles)
    self.register_buffer('freqs_cis', freqs_cis)
  
  def forward(self, x, token_positions):
    if token_positions is None:
      token_positions = torch.arange(x.shape[-2], device=self.freqs_cis.device)

    x_complex = torch.view_as_complex(rearrange(x, "... (d 2) -> ... d 2").contiguous())
    freqs = self.freqs_cis[token_positions, :].unsqueeze(-3) # b 1 s d/2, unsqueeze for head dim broadcasting
    out =  torch.view_as_real(x_complex * freqs).flatten(-2)
    return out



class ReEmbedding(nn.Module):
  def __init__(self, num_embeddings: int, embedding_dim: int):
    super().__init__()
    self.embeddings = nn.Parameter(torch.randn(num_embeddings, embedding_dim))
  
  def forward(self, tokens):
    return self.embeddings[tokens]



class ReRouter(nn.Module):
  def __init__(self, dim: int, n_routed_experts: int, topk: int, bias: bool = False):
    super().__init__()
    self.topk = topk
    self.weights = ReLinear(dim, n_routed_experts, bias=bias)

  def forward(self, x):
    scores = self.weights(x)

    # a scaled impl would handle experts in groups for load balancing
    scores, indices = scores.topk(self.topk, dim=-1)
    scores = resoftmax(scores, -1)
    return (scores, indices)



class ReMoE(nn.Module):
  def __init__(self, d_model: int, d_hidden, n_experts: int, n_shared: int, topk: int):
    super().__init__()
    self.topk = topk
    self.n_shared = n_shared
    self.n_routed = n_experts - n_shared
    self.router = ReRouter(d_model, self.n_routed, topk)
    self.routed_experts = nn.ModuleList([ReFFN(d_model, d_hidden) for i in range(0, self.n_routed)])
    self.shared_experts = nn.ModuleList([ReFFN(d_model, d_hidden) for i in range(0, self.n_shared)])

  def forward(self, x):
    shared_out = torch.stack([expert(x) for expert in self.shared_experts])

    out_shape = x.shape
    x = x.flatten(end_dim=-2)
    scores, indices = self.router(x)
    out = torch.zeros_like(x)
    freqs = torch.bincount(indices.flatten(), minlength=self.n_routed)

    for i in range(0, self.n_routed): # only compute the output on routed experts
      if freqs[i] == 0:
        continue
      token_idx, topk_idx = torch.where(indices == i)
      out[token_idx] += self.routed_experts[i](x[token_idx]) * scores[token_idx, topk_idx, None]
    out = out.view(out_shape)
    out += shared_out.sum(0)
    return out



class ReBlock(nn.Module):
  def __init__(self, d_model, d_hidden, n_heads, n_experts, n_shared, topk, rope):
    super().__init__()
    self.attn = ReMHA(d_model, n_heads, rope)
    self.attn_norm = ReRMSNorm(d_model)
    self.moe = ReMoE(d_model, d_hidden, n_experts, n_shared, topk)
    self.moe_norm = ReRMSNorm(d_model)
  
  def forward(self, x, token_positions=None, attn_mask=None):
    attn_out = x + self.attn(self.attn_norm(x), token_positions=token_positions, attn_mask)
    moe_out = attn_out + self.moe(self.moe_norm(attn_out))
    return moe_out



class ReTransformer(nn.Module):
  def __init__(self, d_model, d_hidden, n_heads, n_experts, n_shared, topk, n_layers, vocab_size, rope_theta, max_seq_len):
    super().__init__()
    rope = ReRoPE(d_model // n_heads , rope_theta, max_seq_len)
    self.embedding = ReEmbedding(vocab_size, d_model)
    self.layers = nn.ModuleList([ReBlock(d_model, d_hidden, n_heads, n_experts, n_shared, topk, rope) for i in range(0, n_layers)])
    self.norm = ReRMSNorm(d_model)
    self.logits = ReLinear(d_model, vocab_size)
  
  def forward(self, x, token_positions=None, attn_mask=None):
    out = self.embedding(x)
    for block in self.layers:
      out = block(out, token_positions=token_positions, attn_mask)
    out = self.norm(out)
    out = self.logits(out)
    return out


