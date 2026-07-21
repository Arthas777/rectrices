"""
Train tail sidecar on any EAGLE3 model + any dataset.

Usage:
  python train_tail.py --model llama --data medqa
  python train_tail.py --model qwen3 --data chinese
  python train_tail.py --model qwen3 --data medqa --tail-type plain --rank 64 --epochs 10
"""
import os
import sys
import json
import math
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

BASE_DIR = os.environ.get('RECTRICES_BASE', os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, 'EAGLE'))
sys.path.insert(0, os.path.join(BASE_DIR, 'EAGLE', 'eagle', 'traineagle3'))
sys.path.insert(0, BASE_DIR)

# ============================================================
# Patch cnets at module level for Qwen3 head_dim compatibility
# Must happen BEFORE any cnets classes are instantiated
# ============================================================
import cnets as _cnets

_orig_LlamaAttention_init = _cnets.LlamaAttention.__init__

def _patched_LlamaAttention_init(self, config):
    nn.Module.__init__(self)
    self.config = config
    self.hidden_size = config.hidden_size
    self.num_heads = config.num_attention_heads
    self.num_key_value_heads = config.num_key_value_heads
    if hasattr(config, 'head_dim') and config.head_dim and config.head_dim != config.hidden_size // config.num_attention_heads:
        self.head_dim = config.head_dim
    else:
        self.head_dim = self.hidden_size // self.num_heads
    self.num_key_value_groups = self.num_heads // self.num_key_value_heads
    self.max_position_embeddings = config.max_position_embeddings
    self.q_proj = nn.Linear(self.hidden_size * 2, self.num_heads * self.head_dim, bias=False)
    self.k_proj = nn.Linear(self.hidden_size * 2, self.num_key_value_heads * self.head_dim, bias=False)
    self.v_proj = nn.Linear(self.hidden_size * 2, self.num_key_value_heads * self.head_dim, bias=False)
    self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
    self._init_rope()

def _patched_LlamaAttention_forward(self, hidden_states, cache_hidden=None, attention_mask=None, position_ids=None,
                                     past_key_value=None, output_attentions=False, use_cache=False):
    bsz, q_len, _ = hidden_states.size()
    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)
    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    kv_seq_len = key_states.shape[-2]
    if past_key_value is not None:
        kv_seq_len += past_key_value[0].shape[-2]
    cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
    query_states, key_states = _cnets.apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
    if past_key_value is not None:
        key_states = torch.cat([past_key_value[0], key_states], dim=2)
        value_states = torch.cat([past_key_value[1], value_states], dim=2)
    past_key_value = [key_states, value_states] if use_cache else None
    key_states = _cnets.repeat_kv(key_states, self.num_key_value_groups)
    value_states = _cnets.repeat_kv(value_states, self.num_key_value_groups)
    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)
    attn_output = self.o_proj(attn_output)
    # traineagle3/cnets expects (attn_output, past_key_value) — 2 values
    return attn_output, past_key_value

_cnets.LlamaAttention.__init__ = _patched_LlamaAttention_init
_cnets.LlamaAttention.forward = _patched_LlamaAttention_forward
# ============================================================

from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset
from specforge.utils import padding

# ============================================================
# Model / Dataset Registry (paths relative to BASE_DIR)
# ============================================================
def _p(rel):
    return os.path.join(BASE_DIR, rel)

MODELS = {
    'llama': {
        'base': _p('models/Llama-3.1-8B-Instruct'),
        'eagle3': _p('models/EAGLE3-LLaMA3.1-Instruct-8B'),
        'hidden_size': 4096,
        'vocab_size': 128256,
        'num_layers': 32,
        'head_dim': 128,
        'chat_template_kwargs': {},
    },
    'qwen3': {
        'base': _p('models/Qwen3-4B'),
        'eagle3': _p('models/Qwen3-4B_eagle3'),
        'hidden_size': 2560,
        'vocab_size': 151936,
        'num_layers': 36,
        'head_dim': 128,
        'chat_template_kwargs': {'enable_thinking': False},
    },
}

DATASETS = {
    'medqa': {
        'train': _p('datasets/medqa/medqa_train_1000.jsonl'),
        'format': 'conversations',
    },
    'chinese': {
        'train': _p('datasets/chinese/chinese_train_1000.jsonl'),
        'format': 'conversations',
    },
    'spanish': {
        'train': _p('datasets/spanish/spanish_train_1000.jsonl'),
        'format': 'conversations',
    },
    'korean': {
        'train': _p('datasets/korean/korean_train_1000.jsonl'),
        'format': 'conversations',
    },
}


# ============================================================
# Tail Architectures
# ============================================================
class PlainTail(nn.Module):
    def __init__(self, hidden_size, n_vmiss, rank):
        super().__init__()
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, n_vmiss, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, h):
        return self.up(self.down(h))


class TuckerTail(nn.Module):
    def __init__(self, hidden_size, n_vmiss, v1, v2, r1, r2):
        super().__init__()
        self.n_vmiss = n_vmiss
        self.v1, self.v2 = v1, v2
        self.v_pad = v1 * v2
        self.r1, self.r2 = r1, r2
        self.core = nn.Linear(hidden_size, r1 * r2, bias=False)
        self.U1 = nn.Parameter(torch.empty(v1, r1))
        self.U2 = nn.Parameter(torch.empty(v2, r2))
        nn.init.orthogonal_(self.U1)
        nn.init.orthogonal_(self.U2)
        nn.init.normal_(self.core.weight, std=0.001)

    def forward(self, h):
        B, S, _ = h.shape
        c = self.core(h).view(B, S, self.r1, self.r2)
        temp = torch.einsum('vr,bsrd->bsvd', self.U1, c)
        z = torch.einsum('bsvr,wr->bsvw', temp, self.U2)
        return z.reshape(B, S, self.v_pad)[:, :, :self.n_vmiss]


def _factor_rank(rank):
    """Factor rank into (r1, r2) with r1*r2 == rank exactly (powers of 2)."""
    if rank == 64:
        return 8, 8
    elif rank == 128:
        return 8, 16
    elif rank == 256:
        return 16, 16
    elif rank == 512:
        return 16, 32
    else:
        r1 = int(math.ceil(math.sqrt(rank)))
        while rank % r1 != 0 and r1 > 1:
            r1 -= 1
        return r1, rank // r1 if rank % r1 == 0 else (r1, int(math.ceil(rank / r1)))


def _factor_vmiss(n_vmiss):
    """Factor V_miss ≈ v1 × v2, minimize padding, prefer balance."""
    # Try exact factors near sqrt
    target = int(math.ceil(math.sqrt(n_vmiss)))
    for v1 in range(target, target + 50):
        if n_vmiss % v1 == 0:
            return v1, n_vmiss // v1
    # No exact factor found, use ceil approach (pad at most ~sqrt(n) tokens)
    v1 = target
    v2 = int(math.ceil(n_vmiss / v1))
    return v1, v2


class TTTail(nn.Module):
    """TT-matrix decomposition of the output projection.

    Factorizes the expensive (rank × V_miss) up-projection as:
      V_miss ≈ v1 × v2,  rank_padded = r1 × r2
      G1 ∈ R^{v1 × r1 × α},  G2 ∈ R^{α × v2 × r2}

    Forward: h → down(h) → reshape(r1,r2) → einsum(G1,G2) → (v1,v2) → truncate
    """
    def __init__(self, hidden_size, n_vmiss, rank, tt_rank):
        super().__init__()
        self.n_vmiss = n_vmiss
        self.tt_rank = tt_rank

        # Factor V_miss and rank
        self.v1, self.v2 = _factor_vmiss(n_vmiss)
        self.v_pad = self.v1 * self.v2
        self.r1, self.r2 = _factor_rank(rank)
        self.rank_padded = self.r1 * self.r2

        # Down projection
        self.down = nn.Linear(hidden_size, self.rank_padded, bias=False)

        # TT-cores
        self.G1 = nn.Parameter(torch.empty(self.v1, self.r1, tt_rank))
        self.G2 = nn.Parameter(torch.empty(tt_rank, self.v2, self.r2))

        # Init: kaiming for down, scaled normal for G1, zero for G2 (zero output at init)
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.normal_(self.G1, std=(2.0 / (self.r1 * tt_rank)) ** 0.5)
        nn.init.zeros_(self.G2)

    def forward(self, h):
        B, S, _ = h.shape
        x = self.down(h).view(B, S, self.r1, self.r2)
        # Step 1: contract x with G2 over r2
        temp = torch.einsum('bsij,avj->bsiav', x, self.G2)
        # Step 2: contract with G1 over (r1, alpha)
        y = torch.einsum('bsiav,wia->bswv', temp, self.G1)
        return y.reshape(B, S, self.v_pad)[:, :, :self.n_vmiss]


# ============================================================
# Dataset
# ============================================================
class ConversationDataset(Dataset):
    def __init__(self, path, tokenizer, max_len, chat_template_kwargs):
        self.samples = []
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                convs = d['conversations']
                messages = [{"role": "system", "content": "You are a helpful assistant."}]
                roles_map = {"human": "user", "gpt": "assistant"}
                for msg in convs:
                    role = roles_map.get(msg.get("from", msg.get("role", "")), msg.get("role", ""))
                    content = msg.get("value", msg.get("content", ""))
                    messages.append({"role": role, "content": content})
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False,
                    **chat_template_kwargs
                )
                ids = tokenizer(text, return_tensors="pt", add_special_tokens=False,
                                truncation=True, max_length=max_len).input_ids[0]
                if len(ids) < 10:
                    continue
                self.samples.append(ids)
        print(f"  Loaded {len(self.samples)} samples from {path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch):
    max_len = max(len(x) for x in batch)
    input_ids = torch.zeros(len(batch), max_len, dtype=torch.long)
    attention_mask = torch.zeros(len(batch), max_len, dtype=torch.long)
    for i, ids in enumerate(batch):
        input_ids[i, :len(ids)] = ids
        attention_mask[i, :len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask, "loss_mask": attention_mask.clone()}


def _make_causal_mask(input_ids_shape, dtype, device, past_key_values_length=0):
    bsz, tgt_len = input_ids_shape
    mask = torch.full((tgt_len, tgt_len), torch.finfo(dtype).min, device=device)
    mask_cond = torch.arange(mask.size(-1), device=device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
    mask = mask.to(dtype)
    if past_key_values_length > 0:
        mask = torch.cat([torch.zeros(tgt_len, past_key_values_length, dtype=dtype, device=device), mask], dim=-1)
    return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)


def _expand_mask(mask, dtype, tgt_len=None):
    bsz, src_len = mask.size()
    tgt_len = tgt_len if tgt_len is not None else src_len
    expanded_mask = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(dtype)
    inverted_mask = 1.0 - expanded_mask
    return inverted_mask.masked_fill(inverted_mask.to(torch.bool), torch.finfo(dtype).min)


def prepare_mask(attention_mask, hidden_states, bs, seq_len):
    combined = _make_causal_mask((bs, seq_len), hidden_states.dtype, hidden_states.device)
    if attention_mask is not None:
        expanded = _expand_mask(attention_mask, hidden_states.dtype, seq_len).to(hidden_states.device)
        combined = expanded + combined
    return combined


# ============================================================
# Frozen Drafter (forward only, extracts hidden states)
# ============================================================
class FrozenDrafter(nn.Module):
    def __init__(self, hidden_size, draft_vocab_size, drafter_state, target_model, model_cfg):
        super().__init__()
        from configs import EConfig

        config = EConfig.from_pretrained(os.path.join(model_cfg['eagle3'], "config.json"))

        from cnets import LlamaDecoderLayeremb, LlamaRMSNorm
        self.midlayer = LlamaDecoderLayeremb(config)
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.fc = nn.Linear(config.hidden_size * 3, config.hidden_size, bias=False)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.lm_head = nn.Linear(config.hidden_size, draft_vocab_size, bias=False)

        # Load weights
        cleaned = {k.replace("model.", "") if k.startswith("model.") else k: v for k, v in drafter_state.items()}
        state_dict = {k: v for k, v in cleaned.items()
                      if k.startswith("midlayer.") or k == "norm.weight" or k.startswith("fc.") or k.startswith("lm_head.")}
        self.load_state_dict(state_dict, strict=False)
        self.embed_tokens.weight.data.copy_(target_model.model.embed_tokens.weight.data)



# ============================================================
# Training
# ============================================================
def train_tail(args, model_cfg, dataset_cfg):
    device = torch.device(f"cuda:{args.gpu}")
    hidden_size = model_cfg['hidden_size']
    vocab_size = model_cfg['vocab_size']

    if args.tail_type == 'tt':
        output_dir = os.path.join(args.output, f"{args.model}_{args.data}_{args.tail_type}_r{args.rank}_a{args.tt_rank}")
    else:
        output_dir = os.path.join(args.output, f"{args.model}_{args.data}_{args.tail_type}_r{args.rank}")
    os.makedirs(output_dir, exist_ok=True)

    # Load target model
    print(f"\n  Loading target model: {model_cfg['base']}")
    target_model = AutoModelForCausalLM.from_pretrained(
        model_cfg['base'], torch_dtype=torch.bfloat16, device_map={"": device}, output_hidden_states=True
    )
    target_model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_cfg['base'])

    # Load drafter state and get V_miss info
    drafter_state = load_file(os.path.join(model_cfg['eagle3'], "model.safetensors"))
    t2d_mask = drafter_state["t2d"].bool()
    vmiss_indices = torch.nonzero(~t2d_mask, as_tuple=False).squeeze(-1).to(device)
    freq_indices = torch.nonzero(t2d_mask, as_tuple=False).squeeze(-1).to(device)
    n_vmiss = vmiss_indices.shape[0]
    draft_vocab_size = t2d_mask.sum().item()
    print(f"  V_freq: {draft_vocab_size}, V_miss: {n_vmiss}")

    # Build frozen drafter
    print("  Building frozen drafter...")
    drafter = FrozenDrafter(hidden_size, draft_vocab_size, drafter_state, target_model, model_cfg)
    drafter = drafter.to(torch.bfloat16).to(device)
    drafter.eval()
    for p in drafter.parameters():
        p.requires_grad = False

    # Build tail
    if args.tail_type == 'plain':
        tail = PlainTail(hidden_size, n_vmiss, args.rank)
    elif args.tail_type == 'tt':
        tail = TTTail(hidden_size, n_vmiss, args.rank, args.tt_rank)
    else:
        tv1 = int(math.ceil(math.sqrt(n_vmiss)))
        tv2 = int(math.ceil(n_vmiss / tv1))
        while tv1 * tv2 < n_vmiss:
            tv2 += 1
        r_tucker = int(math.ceil(math.sqrt(args.rank * hidden_size / (tv1 + tv2))))
        tail = TuckerTail(hidden_size, n_vmiss, tv1, tv2, r_tucker, r_tucker)

    tail = tail.to(torch.bfloat16).to(device)
    n_params = sum(p.numel() for p in tail.parameters())
    print(f"  Tail [{args.tail_type}]: {n_params:,} params")

    # Dataset
    dataset = ConversationDataset(
        dataset_cfg['train'], tokenizer, args.max_len, model_cfg['chat_template_kwargs']
    )
    if args.train_samples > 0 and args.train_samples < len(dataset):
        dataset.samples = dataset.samples[:args.train_samples]
        print(f"  Using first {args.train_samples} samples")
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=2)

    # Optimizer
    optimizer = torch.optim.AdamW(tail.parameters(), lr=args.lr, weight_decay=0.0)

    # Training loop
    print(f"\n  Training: {args.epochs} epochs, LR={args.lr}, batch={args.batch_size}")
    for epoch in range(args.epochs):
        tail.train()
        epoch_loss = 0.0
        epoch_acc = 0.0
        n_steps = 0

        for batch in tqdm(dataloader, desc=f"  Epoch {epoch+1}/{args.epochs}"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            loss_mask = batch["loss_mask"].to(device)

            with torch.no_grad():
                outs = target_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
                num_layers_actual = len(outs.hidden_states) - 1
                hidden_states = torch.cat((
                    outs.hidden_states[2],
                    outs.hidden_states[num_layers_actual // 2],
                    outs.hidden_states[num_layers_actual - 3]
                ), dim=-1)
                target_logits = outs.logits
                del outs

                target_logits = padding(target_logits, left=False)
                shifted_ids = padding(input_ids, left=False)
                shifted_loss_mask = padding(loss_mask, left=False)
                target_p = F.softmax(target_logits.float(), dim=-1).detach()

                # Frozen drafter forward (matches Round 11 exactly)
                projected = drafter.fc(hidden_states)
                inputs_embeds = drafter.embed_tokens(shifted_ids).to(projected.dtype)
                bs, seq_len = shifted_ids.shape
                pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
                attn_mask = prepare_mask(attention_mask, projected, bs, seq_len)

                layer_out, _ = drafter.midlayer(
                    input_emb=inputs_embeds, hidden_states=projected,
                    cache_hidden=[[], []],
                    attention_mask=attn_mask, position_ids=pos_ids,
                )
                hidden_out = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                normed = drafter.norm(hidden_out)
                main_logits = drafter.lm_head(normed)

            # Tail forward (trainable)
            tail_logits = tail(normed)

            # Combine into full vocab
            full_logits = torch.full((bs, seq_len, vocab_size), -1e9, device=device, dtype=torch.float32)
            full_logits[:, :, freq_indices] = main_logits.float()
            full_logits[:, :, vmiss_indices] = tail_logits.float()

            # KL loss against target
            out_logp = F.log_softmax(full_logits, dim=-1)
            position_mask = shifted_loss_mask.unsqueeze(-1).float()
            loss = -torch.sum(position_mask * target_p * out_logp, dim=-1).mean()

            with torch.no_grad():
                acc = ((full_logits.argmax(-1) == target_p.argmax(-1)) * shifted_loss_mask).sum() / shifted_loss_mask.sum().clamp_min(1)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tail.parameters(), 0.5)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_acc += acc.item()
            n_steps += 1

        avg_loss = epoch_loss / max(n_steps, 1)
        avg_acc = epoch_acc / max(n_steps, 1)
        print(f"  Epoch {epoch+1}: loss={avg_loss:.4f}, acc={avg_acc:.4f}")

    # Save
    save_path = os.path.join(output_dir, f"tail_epoch_{args.epochs}.pt")
    torch.save(tail.state_dict(), save_path)

    # Save config
    cfg = {
        'model': args.model, 'data': args.data,
        'tail_type': args.tail_type, 'rank': args.rank,
        'hidden_size': hidden_size, 'n_vmiss': n_vmiss,
        'n_params': n_params, 'epochs': args.epochs,
        'lr': args.lr, 'batch_size': args.batch_size,
    }
    if args.tail_type == 'tucker':
        cfg['tucker_v1'] = tail.v1
        cfg['tucker_v2'] = tail.v2
        cfg['tucker_r1'] = tail.r1
        cfg['tucker_r2'] = tail.r2
    elif args.tail_type == 'tt':
        cfg['tt_rank'] = tail.tt_rank
        cfg['tt_v1'] = tail.v1
        cfg['tt_v2'] = tail.v2
        cfg['tt_r1'] = tail.r1
        cfg['tt_r2'] = tail.r2
    with open(os.path.join(output_dir, "config.json"), 'w') as f:
        json.dump(cfg, f, indent=2)

    print(f"\n  Saved to: {output_dir}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Train tail sidecar (Component B)")
    parser.add_argument('--model', type=str, required=True, choices=list(MODELS.keys()))
    parser.add_argument('--data', type=str, required=True, choices=list(DATASETS.keys()))
    parser.add_argument('--tail-type', type=str, default='plain', choices=['plain', 'tucker', 'tt'])
    parser.add_argument('--rank', type=int, default=64)
    parser.add_argument('--tt-rank', type=int, default=128, help="TT bond dimension (alpha)")
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=4e-4)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--max-len', type=int, default=2048)
    parser.add_argument('--train-samples', type=int, default=1000, help="Max training samples (0=all)")
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--output', type=str,
                        default=os.path.join(BASE_DIR, 'checkpoints'))
    args = parser.parse_args()

    model_cfg = MODELS[args.model]
    dataset_cfg = DATASETS[args.data]

    print("=" * 60)
    print(f"  Component B: Train Tail Sidecar")
    print(f"  Model: {args.model} | Data: {args.data}")
    print(f"  Tail: {args.tail_type} (rank={args.rank})")
    print("=" * 60)

    train_tail(args, model_cfg, dataset_cfg)


if __name__ == '__main__':
    main()
