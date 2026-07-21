"""
Evaluate tail sidecar on any EAGLE3 model + any dataset.
Uses eagenerate trace for step-level V_miss and τ measurement.

Usage:
  python eval_tail.py --model llama --data medqa --tail-dir checkpoints/llama_medqa_plain_r64
  python eval_tail.py --model qwen3 --data chinese --tail-dir checkpoints/qwen3_chinese_plain_r64
  python eval_tail.py --model llama --data medqa  (baseline only, no tail)
"""
import os
import sys
import json
import math
import time
import argparse
import torch
import torch.nn as nn

BASE_DIR = os.environ.get('RECTRICES_BASE', os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, 'EAGLE'))
sys.path.insert(0, os.path.join(BASE_DIR, 'EAGLE', 'eagle', 'traineagle3'))
sys.path.insert(0, BASE_DIR)

# ============================================================
# Monkey-patch cnets for Qwen3 head_dim compatibility
# ============================================================
import eagle.model.cnets as cnets

_orig_attn_init = cnets.LlamaAttention.__init__

def _patched_attention_init(self, config):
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

def _patched_attention_forward(self, hidden_states, attention_mask=None, position_ids=None,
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
    query_states, key_states = cnets.apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
    if past_key_value is not None:
        key_states = torch.cat([past_key_value[0], key_states], dim=2)
        value_states = torch.cat([past_key_value[1], value_states], dim=2)
    past_key_value = (key_states, value_states) if use_cache else None
    key_states = cnets.repeat_kv(key_states, self.num_key_value_groups)
    value_states = cnets.repeat_kv(value_states, self.num_key_value_groups)
    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)
    attn_output = self.o_proj(attn_output)
    return attn_output, None, past_key_value

cnets.LlamaAttention.__init__ = _patched_attention_init
cnets.LlamaAttention.forward = _patched_attention_forward

from eagle.model.ea_model import EaModel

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
        'is_llama': True,
        'chat_template_kwargs': {},
    },
    'qwen3': {
        'base': _p('models/Qwen3-4B'),
        'eagle3': _p('models/Qwen3-4B_eagle3'),
        'hidden_size': 2560,
        'vocab_size': 151936,
        'is_llama': False,
        'chat_template_kwargs': {'enable_thinking': False},
    },
}

DATASETS = {
    'medqa': _p('datasets/medqa/medqa_test_200.jsonl'),
    'mt_bench': _p('datasets/mt_bench/question.jsonl'),
    'chinese': _p('datasets/chinese/chinese_test_200.jsonl'),
    'spanish': _p('datasets/spanish/spanish_test_200.jsonl'),
    'korean': _p('datasets/korean/korean_test_200.jsonl'),
}


# ============================================================
# Tail Architectures (same as train_tail.py)
# ============================================================
class PlainTail(nn.Module):
    def __init__(self, hidden_size, n_vmiss, rank):
        super().__init__()
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, n_vmiss, bias=False)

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

    def forward(self, h):
        B, S, _ = h.shape
        c = self.core(h).view(B, S, self.r1, self.r2)
        temp = torch.einsum('vr,bsrd->bsvd', self.U1, c)
        z = torch.einsum('bsvr,wr->bsvw', temp, self.U2)
        return z.reshape(B, S, self.v_pad)[:, :, :self.n_vmiss]


class TTTail(nn.Module):
    """TT-matrix decomposition of the output projection."""
    def __init__(self, hidden_size, n_vmiss, rank, tt_rank, v1, v2, r1, r2):
        super().__init__()
        self.n_vmiss = n_vmiss
        self.tt_rank = tt_rank
        self.v1, self.v2 = v1, v2
        self.v_pad = v1 * v2
        self.r1, self.r2 = r1, r2
        self.rank_padded = r1 * r2
        self.down = nn.Linear(hidden_size, self.rank_padded, bias=False)
        self.G1 = nn.Parameter(torch.empty(v1, r1, tt_rank))
        self.G2 = nn.Parameter(torch.empty(tt_rank, v2, r2))

    def forward(self, h):
        B, S, _ = h.shape
        x = self.down(h).view(B, S, self.r1, self.r2)
        temp = torch.einsum('bsij,avj->bsiav', x, self.G2)
        y = torch.einsum('bsiav,wia->bswv', temp, self.G1)
        return y.reshape(B, S, self.v_pad)[:, :, :self.n_vmiss]


class CombinedHead(nn.Module):
    """Wraps official lm_head + tail into a single module."""
    def __init__(self, original_lm_head, tail, t2d_mask, vmiss_indices, vocab_size):
        super().__init__()
        self.original_lm_head = original_lm_head
        self.tail = tail
        self.register_buffer("vmiss_indices", vmiss_indices)
        self.freq_indices = torch.nonzero(t2d_mask, as_tuple=False).squeeze(-1)
        self.vocab_size = vocab_size

    def forward(self, h):
        squeeze = h.dim() == 2
        if squeeze:
            h = h.unsqueeze(0)
        B, S, _ = h.shape
        main_logits = self.original_lm_head(h)
        full = torch.full((B, S, self.vocab_size), -1e9, device=h.device, dtype=h.dtype)
        full[:, :, self.freq_indices] = main_logits
        full[:, :, self.vmiss_indices] = self.tail(h)
        if squeeze:
            full = full.squeeze(0)
        return full

    @property
    def weight(self):
        return self.original_lm_head.weight


# ============================================================
# Evaluation
# ============================================================
def load_questions(path, max_n):
    questions = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if 'turns' not in d:
                convs = d.get('conversations', [])
                first = next((c['value'] for c in convs if c.get('from') in ('human', 'user')), None)
                if first:
                    d = {'turns': [first]}
                else:
                    continue
            questions.append(d)
            if len(questions) >= max_n:
                break
    return questions


def eval_on_questions(model, tokenizer, questions, model_cfg, tag, device="cuda:0"):
    all_accepts = []
    total_tokens = 0
    total_time = 0.0
    vmiss_steps = 0
    total_steps = 0

    is_llama = model_cfg['is_llama']
    chat_kwargs = model_cfg['chat_template_kwargs']

    # Warmup
    msg = [{"role": "user", "content": questions[0]["turns"][0]}]
    if is_llama:
        msg = [{"role": "system", "content": "You are a helpful assistant."}] + msg
    prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, **chat_kwargs)
    input_ids = tokenizer([prompt], add_special_tokens=False).input_ids
    for _ in range(2):
        try:
            model.eagenerate(torch.as_tensor(input_ids).to(device), temperature=0.0, log=True,
                             is_llama3=True, max_new_tokens=32)
        except:
            pass

    for i, q in enumerate(questions):
        messages = [{"role": "user", "content": q["turns"][0]}]
        if is_llama:
            messages = [{"role": "system", "content": "You are a helpful assistant."}] + messages
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **chat_kwargs)
        input_ids = tokenizer([prompt], add_special_tokens=False).input_ids

        try:
            torch.cuda.synchronize()
            t0 = time.time()
            _, new_token, idx, trace = model.eagenerate(
                torch.as_tensor(input_ids).to(device), temperature=0.0, log=True,
                is_llama3=True, max_new_tokens=256, return_trace=True)
            torch.cuda.synchronize()
            total_tokens += int(new_token)
            total_time += time.time() - t0
        except Exception as e:
            if i < 3:
                print(f"    Q{i}: error - {e}")
            continue

        for step in trace:
            total_steps += 1
            all_accepts.append(step['accept_length'])
            if step.get('verifier_target_reachable') == False:
                vmiss_steps += 1

    tau = (sum(all_accepts) + len(all_accepts)) / len(all_accepts) if all_accepts else 0
    tps = total_tokens / total_time if total_time > 0 else 0
    vmiss_ratio = vmiss_steps / total_steps if total_steps > 0 else 0
    print(f"  [{tag}] τ={tau:.3f}, tok/s={tps:.1f}, V_miss={vmiss_ratio*100:.1f}% (n={len(questions)})")
    return {'tau': tau, 'tps': tps, 'vmiss_ratio': vmiss_ratio, 'total_steps': total_steps, 'vmiss_steps': vmiss_steps}


def main():
    parser = argparse.ArgumentParser(description="Evaluate Component B (tail sidecar)")
    parser.add_argument('--model', type=str, required=True, choices=list(MODELS.keys()))
    parser.add_argument('--data', type=str, required=True, nargs='+', choices=list(DATASETS.keys()),
                        help="One or more datasets to evaluate on")
    parser.add_argument('--tail-dir', type=str, default=None, help="Path to tail checkpoint dir (None=baseline only)")
    parser.add_argument('--max-questions', type=int, default=50)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    model_cfg = MODELS[args.model]
    device = f"cuda:{args.gpu}"
    dtype = torch.bfloat16
    vocab_size = model_cfg['vocab_size']

    print("=" * 60)
    print(f"  Component B Evaluation")
    print(f"  Model: {args.model} | Data: {args.data}")
    print(f"  Tail: {args.tail_dir or 'NONE (baseline)'}")
    print("=" * 60)

    # Load EAGLE model
    print(f"\n  Loading {args.model} + EAGLE3...")
    model = EaModel.from_pretrained(
        base_model_path=model_cfg['base'],
        ea_model_path=model_cfg['eagle3'],
        total_token=60, depth=7, top_k=10,
        torch_dtype=dtype, low_cpu_mem_usage=True,
        device_map=device, use_eagle3=True,
    )
    model.eval()
    tokenizer = model.get_tokenizer()
    ea = model.ea_layer

    t2d_mask = ea.t2d.bool()
    n_freq = t2d_mask.sum().item()
    n_vmiss = (~t2d_mask).sum().item()
    print(f"  Vocab: {t2d_mask.shape[0]}, Freq: {n_freq}, V_miss: {n_vmiss}")

    # If tail provided, load and attach
    if args.tail_dir:
        tail_cfg_path = os.path.join(args.tail_dir, "config.json")
        with open(tail_cfg_path) as f:
            tail_cfg = json.load(f)

        hidden_size = tail_cfg['hidden_size']
        vmiss_indices = torch.nonzero(~t2d_mask, as_tuple=False).squeeze(-1).to(device)

        # Find latest checkpoint
        tail_files = [f for f in os.listdir(args.tail_dir) if f.startswith("tail_epoch") and f.endswith(".pt")]
        tail_file = sorted(tail_files)[-1]
        tail_state = torch.load(os.path.join(args.tail_dir, tail_file), map_location='cpu')

        if tail_cfg['tail_type'] == 'plain':
            tail = PlainTail(hidden_size, tail_cfg['n_vmiss'], tail_cfg['rank'])
        elif tail_cfg['tail_type'] == 'tt':
            tail = TTTail(hidden_size, tail_cfg['n_vmiss'], tail_cfg['rank'],
                          tail_cfg['tt_rank'], tail_cfg['tt_v1'], tail_cfg['tt_v2'],
                          tail_cfg['tt_r1'], tail_cfg['tt_r2'])
        else:
            tail = TuckerTail(hidden_size, tail_cfg['n_vmiss'],
                              tail_cfg['tucker_v1'], tail_cfg['tucker_v2'],
                              tail_cfg['tucker_r1'], tail_cfg['tucker_r2'])

        tail.load_state_dict(tail_state, strict=False)
        tail = tail.to(dtype).to(device)
        print(f"  Loaded tail: {tail_file} ({tail_cfg['tail_type']}, rank={tail_cfg['rank']})")

        # Replace lm_head with combined head
        combined = CombinedHead(ea.lm_head, tail, t2d_mask.to(device), vmiss_indices, vocab_size)
        combined = combined.to(dtype).to(device)
        ea.lm_head = combined

        # Update vocab mapping to full (identity)
        ea.config.draft_vocab_size = vocab_size
        ea.d2t = torch.arange(vocab_size, dtype=torch.long, device=device)
        ea.t2d = torch.ones(vocab_size, dtype=torch.bool, device=device)

    ea.init_tree()

    # Evaluate on each dataset
    results = {}
    for data_name in args.data:
        data_path = DATASETS[data_name]
        print(f"\n  --- {data_name} ---")
        questions = load_questions(data_path, args.max_questions)
        tag = f"{args.model}/{'tail' if args.tail_dir else 'baseline'}/{data_name}"
        r = eval_on_questions(model, tokenizer, questions, model_cfg, tag, device=device)
        results[data_name] = r

    # Summary
    print(f"\n{'='*60}")
    print(f"  SUMMARY: {args.model} {'+ tail' if args.tail_dir else '(baseline)'}")
    print(f"{'='*60}")
    print(f"{'Dataset':<15} {'τ':>7} {'tok/s':>8} {'V_miss%':>9}")
    print("-" * 42)
    for name, r in results.items():
        print(f"{name:<15} {r['tau']:>7.3f} {r['tps']:>8.1f} {r['vmiss_ratio']*100:>8.1f}%")

    # Save
    out_name = f"eval_{args.model}_{'tail' if args.tail_dir else 'baseline'}_{'_'.join(args.data)}.json"
    out_path = os.path.join(args.tail_dir or '.', out_name)
    save_data = {'model': args.model, 'tail_dir': args.tail_dir, 'results': results}
    with open(out_path, 'w') as f:
        json.dump(save_data, f, indent=2)
    print(f"\n  Saved to: {out_path}")


if __name__ == '__main__':
    main()
