"""
Analysis and visualization of attention patterns.
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import argparse
from tqdm import tqdm

from model import Seq2SeqTransformer
from dataset import create_dataloaders, get_vocab_size
from attention import create_causal_mask
import matplotlib

def extract_attention_weights(model, dataloader, device, num_samples=100):
    model.eval()
    model.to(device)

    encoder_attn_modules = []   # [(layer_idx, module)]
    decoder_self_modules = []   # [(layer_idx, module)]
    decoder_cross_modules = []  # [(layer_idx, module)]

    # encoder
    if hasattr(model, 'encoder_layers'):
        for i, layer in enumerate(model.encoder_layers):
            for name in ['self_attn', 'selfattn', 'mha', 'attn']:
                if hasattr(layer, name):
                    encoder_attn_modules.append((i, getattr(layer, name)))
                    break
    # decoder
    if hasattr(model, 'decoder_layers'):
        for i, layer in enumerate(model.decoder_layers):
            # self
            for name in ['self_attn', 'selfattn', 'mha', 'attn']:
                if hasattr(layer, name):
                    decoder_self_modules.append((i, getattr(layer, name)))
                    break
            # cross
            for name in ['cross_attn', 'crossattn', 'multihead_attn', 'enc_dec_attn', 'src_attn']:
                if hasattr(layer, name):
                    decoder_cross_modules.append((i, getattr(layer, name)))
                    break

    tmp_storage = {}

    def make_hook(key):
        def hook(_, __, output):
            if isinstance(output, (tuple, list)) and len(output) >= 2:
                attn_w = output[1]
            else:
                return
            if attn_w.dim() == 3:  # [B*H, Tq, Tk]
                BxH, Tq, Tk = attn_w.shape
                attn_w = attn_w.unsqueeze(0)  # [1, BxH, Tq, Tk]
            elif attn_w.dim() == 4:  # [B, H, Tq, Tk]
                pass
            else:
                return
            tmp_storage[key] = attn_w.detach().cpu()
        return hook

    hooks = []
    for li, m in encoder_attn_modules:
        hooks.append(m.register_forward_hook(make_hook(('enc', li))))
    for li, m in decoder_self_modules:
        hooks.append(m.register_forward_hook(make_hook(('dec_self', li))))
    for li, m in decoder_cross_modules:
        hooks.append(m.register_forward_hook(make_hook(('dec_cross', li))))

    all_encoder_attentions = []        # per sample: list over enc layers -> [H, L, L]
    all_decoder_self_attentions = []   # per sample: list over dec layers -> [H, Lout, Lout]
    all_decoder_cross_attentions = []  # per sample: list over dec layers -> [H, Lout, Lin]
    all_inputs, all_targets = [], []

    samples_collected = 0

    with torch.no_grad():
        for batch in dataloader:
            if samples_collected >= num_samples:
                break

            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            B = inputs.size(0)
            take = min(B, num_samples - samples_collected)

            tmp_storage.clear()
            try:
                _ = model(inputs, tgt=targets)
            except TypeError:
                _ = model(inputs)

            # 将模块 -> 权重 映射按样本拆开并按层排序
            def collect_block(keys, expect_square=False):
                out = []
                for key in sorted(keys, key=lambda x: x[1]):
                    T = tmp_storage.get(key, None)
                    if T is None:
                        out.append(None)
                        continue

                    if T.dim() == 4 and T.shape[0] >= take:    # [B, H, Tq, Tk]
                        out.append(T[:take])                    # [take, H, Tq, Tk]
                    elif T.dim() == 4 and T.shape[0] == 1:
                        out.append(T)
                    else:
                        out.append(None)
                return out

            enc_layers_batch = collect_block([('enc', li) for li, _ in encoder_attn_modules])
            dec_self_layers_batch = collect_block([('dec_self', li) for li, _ in decoder_self_modules])
            dec_cross_layers_batch = collect_block([('dec_cross', li) for li, _ in decoder_cross_modules])

            # 逐样本打包
            for si in range(take):
                enc_per_sample = []
                for T in enc_layers_batch:
                    if T is None:
                        continue
                    if T.shape[0] == 1:   # [1, BxH, Tq, Tk]
                        Hx, Tq, Tk = T.shape[1], T.shape[2], T.shape[3]
                        enc_per_sample.append(T[0].reshape(Hx, Tq, Tk))
                    else:                 # [take, H, Tq, Tk]
                        enc_per_sample.append(T[si])
                all_encoder_attentions.append(enc_per_sample)

                dec_self_per_sample = []
                for T in dec_self_layers_batch:
                    if T is None:
                        continue
                    if T.shape[0] == 1:
                        Hx, Tq, Tk = T.shape[1], T.shape[2], T.shape[3]
                        dec_self_per_sample.append(T[0].reshape(Hx, Tq, Tk))
                    else:
                        dec_self_per_sample.append(T[si])
                all_decoder_self_attentions.append(dec_self_per_sample)

                dec_cross_per_sample = []
                for T in dec_cross_layers_batch:
                    if T is None:
                        continue
                    if T.shape[0] == 1:
                        Hx, Tq, Tk = T.shape[1], T.shape[2], T.shape[3]
                        dec_cross_per_sample.append(T[0].reshape(Hx, Tq, Tk))
                    else:
                        dec_cross_per_sample.append(T[si])
                all_decoder_cross_attentions.append(dec_cross_per_sample)

            all_inputs.extend(inputs[:take].detach().cpu().numpy())
            all_targets.extend(targets[:take].detach().cpu().numpy())
            samples_collected += take

    for h in hooks:
        h.remove()

    return {
        'encoder_attention': all_encoder_attentions,
        'decoder_self_attention': all_decoder_self_attentions,
        'decoder_cross_attention': all_decoder_cross_attentions,
        'inputs': all_inputs,
        'targets': all_targets
    }


def visualize_attention_pattern(attention_weights, input_tokens, output_tokens,
                               title="Attention Pattern", save_path=None):
    """
    Visualize attention weights as heatmap.

    Args:
        attention_weights: Attention weights [num_heads, out_len, in_len]
        input_tokens: Input token labels
        output_tokens: Output token labels
        title: Plot title
        save_path: Path to save figure
    """
    num_heads = attention_weights.shape[0]

    # Create figure with subplots for each head
    fig, axes = plt.subplots(
        2, (num_heads + 1) // 2,
        figsize=(5 * ((num_heads + 1) // 2), 8)
    )
    axes = axes.flatten()

    for head_idx in range(num_heads):
        ax = axes[head_idx]

        # Plot heatmap
        sns.heatmap(
            attention_weights[head_idx],
            ax=ax,
            cmap='Blues',
            cbar=True,
            square=True,
            xticklabels=input_tokens,
            yticklabels=output_tokens,
            vmin=0,
            vmax=1
        )

        ax.set_title(f'Head {head_idx + 1}')
        ax.set_xlabel('Input Position')
        ax.set_ylabel('Output Position')

    # Hide unused subplots
    for idx in range(num_heads, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def analyze_head_specialization(attention_data, output_dir, operator_positions_per_sample=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def _gather(stacks):
        mats = []
        for sample in stacks:
            for layerA in sample:
                if layerA is None:
                    continue
                if hasattr(layerA, 'detach'):
                    layerA = layerA.detach().cpu().numpy()
                mats.append(np.asarray(layerA))  # [H, Tq, Tk]
        if len(mats) == 0:
            return None
        return np.stack(mats, axis=0)  # [N, H, Tq, Tk]

    blocks = {
        'encoder': _gather(attention_data.get('encoder_attention', [])),
        'decoder_self': _gather(attention_data.get('decoder_self_attention', [])),
        'decoder_cross': _gather(attention_data.get('decoder_cross_attention', [])),
    }

    def _entropy(P, axis=-1, eps=1e-12):
        P = np.clip(P, eps, 1.0)
        return -(P * np.log(P)).sum(axis=axis)

    head_stats = {}
    for block_name, A in blocks.items():
        if A is None:
            head_stats[block_name] = {}
            continue

        N, H, Tq, Tk = A.shape
        P = A / (A.sum(axis=-1, keepdims=True) + 1e-12)

        # 预计算掩码
        diag = np.zeros((Tq, Tk), dtype=bool)
        subdiag = np.zeros((Tq, Tk), dtype=bool)
        left = np.zeros((Tq, Tk), dtype=bool)
        D = np.zeros((Tq, Tk), dtype=float)
        for i in range(Tq):
            for j in range(Tk):
                D[i, j] = abs(i - j)
                if i == j:
                    diag[i, j] = True
                if i - j == 1:
                    subdiag[i, j] = True
                if j <= i:
                    left[i, j] = True

        stats = {}
        for h in range(H):
            Ph = P[:, h]  # [N, Tq, Tk]

            diag_mean = Ph[..., diag].reshape(N, -1).mean()
            subdiag_mean = Ph[..., subdiag].reshape(N, -1).mean()
            left_mass = (Ph[..., left].reshape(N, -1).sum(axis=1) / Tq).mean()

            ent = _entropy(Ph, axis=-1)  # [N, Tq]
            entropy_mean = ent.mean()
            entropy_mean_norm = (ent / (math.log(Tk) + 1e-12)).mean()

            exp_dist = (Ph * D).sum(axis=(1,2)) / Tq  # [N]
            exp_dist_mean = exp_dist.mean()

            entry = {
                'diag_mean': float(diag_mean),
                'subdiag_mean': float(subdiag_mean),
                'left_mass': float(left_mass),
                'entropy_mean': float(entropy_mean),
                'entropy_mean_normalized': float(entropy_mean_norm),
                'expected_abs_distance': float(exp_dist_mean),
            }

            if operator_positions_per_sample is not None and block_name != 'decoder_self':
                vals = []
                for n in range(min(N, len(operator_positions_per_sample))):
                    ops = operator_positions_per_sample[n]
                    if not ops:
                        continue
                    mask = np.zeros((Tk,), dtype=bool)
                    mask[ops] = True
                    vals.append(Ph[n, :, mask].sum() / Tq)
                if vals:
                    entry['operator_attention_mean'] = float(np.mean(vals))

            stats[str(h)] = entry

        head_stats[block_name] = stats

    with open(output_dir / 'head_analysis.json', 'w') as f:
        json.dump(head_stats, f, indent=2)

    return head_stats

def evaluate_model(model, dataloader, device, bos_id=0, out_len=4):
    model.eval()
    total_acc, total_samples = 0.0, 0
    with torch.no_grad():
        for batch in dataloader:
            src = batch['input'].to(device)
            tgt = batch['target'].to(device)

            gen = model.generate(src, max_len=out_len, start_token=bos_id)
            gen_out = gen[:, 1:]
            tgt_out = tgt[:, 1:]

            seq_ok = (gen_out == tgt_out).all(dim=1)
            total_acc += seq_ok.float().sum().item()
            total_samples += seq_ok.size(0)

    return total_acc / total_samples


def _zero_out_head_in_output_projection(mha_module, head_index):
    Wo = mha_module.W_o.weight  # nn.Parameter [d_model, d_model]
    d_k = mha_module.d_k
    start, end = head_index * d_k, (head_index + 1) * d_k
    with torch.no_grad():
        backup = Wo[:, start:end].detach().clone()
        Wo[:, start:end].zero_()
    return backup

def _restore_head_in_output_projection(mha_module, head_index, backup):
    Wo = mha_module.W_o.weight
    d_k = mha_module.d_k
    start, end = head_index * d_k, (head_index + 1) * d_k
    with torch.no_grad():
        Wo[:, start:end].copy_(backup)



def ablation_study(model, dataloader, device, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Running head ablation study...")
    baseline_acc = evaluate_model(model, dataloader, device)
    print(f"Baseline accuracy: {baseline_acc:.2%}")

    ablation_results = {'baseline': baseline_acc}

    def eval_layer_heads(layer_obj, attr_name, tag_prefix):
        mha = getattr(layer_obj, attr_name)
        H = mha.num_heads
        for h in range(H):
            backup = _zero_out_head_in_output_projection(mha, h)
            acc = evaluate_model(model, dataloader, device)
            _restore_head_in_output_projection(mha, h, backup)
            ablation_results[f'{tag_prefix}_h{h}'] = acc

    # Encoder self
    for li, layer in enumerate(model.encoder_layers):
        eval_layer_heads(layer, 'self_attn', f'enc_L{li}')

    # Decoder self
    for li, layer in enumerate(model.decoder_layers):
        eval_layer_heads(layer, 'self_attn', f'decself_L{li}')

    # Decoder cross
    for li, layer in enumerate(model.decoder_layers):
        eval_layer_heads(layer, 'cross_attn', f'deccross_L{li}')

    with open(output_dir / 'ablation_results.json', 'w') as f:
        json.dump(ablation_results, f, indent=2)

    plot_head_importance(ablation_results, output_dir / 'head_importance.png')
    baseline = ablation_results['baseline']
    ranking = sorted(
        [(k, baseline - v) for k, v in ablation_results.items() if k != 'baseline'],
        key=lambda x: x[1], reverse=True
    )
    with open(output_dir / 'head_importance_rankings.json', 'w') as f:
        json.dump([{'head': k, 'acc_drop': float(drop)} for k, drop in ranking], f, indent=2)

    threshold = 0.005
    prunable = sum(1 for _, drop in ranking if drop <= threshold)
    total_heads = len(ranking)
    summary = {
        'baseline': baseline,
        'threshold': threshold,
        'prunable_heads': prunable,
        'total_heads': total_heads,
        'prunable_percentage': prunable / max(total_heads, 1)
    }
    with open(output_dir / 'pruning_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"Head pruning (drop ≤ {threshold:.3f}): {prunable}/{total_heads} "
          f"({summary['prunable_percentage']:.1%})")

    return ablation_results


def plot_head_importance(ablation_results, save_path):
    baseline = ablation_results['baseline']
    items = [(k, v) for k, v in ablation_results.items() if k != 'baseline']
    items.sort(key=lambda kv: kv[0])
    labels = [k for k, _ in items]
    drops = [baseline - v for _, v in items]

    plt.figure(figsize=(max(12, 0.28 * len(labels)), 6))
    plt.bar(range(len(labels)), drops)
    plt.xlabel('Head (layer & type)')
    plt.ylabel('Accuracy Drop (baseline - ablated)')
    plt.title('Head Importance (Accuracy Drop When Removed)')
    plt.xticks(range(len(labels)), labels, rotation=90)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def _capture_decoder_self_layer_attn(model, inputs, targets, device, layer_index=0):
    container = {'attn': None}
    def hook(module, inp, out):
        container['attn'] = out[1].detach().cpu()  # [B,H,Lq,Lk]
    handle = model.decoder_layers[layer_index].self_attn.register_forward_hook(hook)
    try:
        model.eval()
        with torch.no_grad():
            dec_in = targets[:, :-1]
            tgt_mask = create_causal_mask(dec_in.size(1), device=device)
            _ = model(inputs, dec_in, tgt_mask=tgt_mask)
        if container['attn'] is None:
            return None
        return container['attn'][0].numpy()  # 取 batch 首样本 -> [H,Lq,Lk]
    finally:
        handle.remove()


def _save_heatmaps_for_heads(attn_heads, save_prefix):
    H = attn_heads.shape[0]
    for h in range(H):
        plt.figure(figsize=(4.5, 4))
        plt.imshow(attn_heads[h], aspect='auto', interpolation='nearest', vmin=0, vmax=1)
        plt.colorbar()
        plt.title(f'Head {h} Attention')
        plt.xlabel('Input (K)')
        plt.ylabel('Output (Q)')
        path = f"{save_prefix}_head{h}.png"
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()



def visualize_example_predictions(model, dataloader, device, output_dir, num_examples=5):
    output_dir = Path(output_dir)
    attn_dir = output_dir / 'attention_patterns'
    attn_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    shown = 0
    with torch.no_grad():
        for batch in dataloader:
            if shown >= num_examples:
                break
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)

            for b in range(inputs.size(0)):
                if shown >= num_examples:
                    break

                inp = inputs[b:b+1]
                tgt = targets[b:b+1]

                start_token = int(tgt[0, 0].item())
                pred = model.generate(
                    inp, max_len=tgt.size(1), start_token=start_token
                )[0].cpu().numpy()

                input_str  = ' '.join(map(str, inp[0].cpu().numpy().tolist()))
                target_str = ''.join(map(str, tgt[0].cpu().numpy().tolist()))
                pred_str   = ''.join(map(str, pred.tolist()))
                is_correct = (target_str == pred_str)

                print(f"\nExample {shown + 1}:")
                print(f"  Input:  {input_str}")
                print(f"  Target: {target_str}")
                print(f"  Pred:   {pred_str}")
                print(f"  Correct: {is_correct}")

                # attn = _capture_decoder_self_layer_attn(
                #     model, inp, tgt, device, layer_index=0
                # )
                # if attn is not None:
                #     if isinstance(attn, torch.Tensor):
                #         attn = attn.detach().cpu().numpy()
                #     assert attn.ndim == 3, f"attn shape should be [H, T, T], got {attn.shape}"
                #     num_heads, T, T2 = attn.shape
                #     assert T == T2, f"attn must be square on last two dims, got {attn.shape}"
                #
                #     idx = np.arange(T)
                #     save_prefix = str(attn_dir / f'example{shown+1}_dec_self_L0')
                #
                #     for h in range(num_heads):
                #         plt.figure(figsize=(6, 5))
                #         plt.imshow(attn[h], cmap='viridis', origin='lower', aspect='equal')
                #         plt.title(f'Decoder Self-Attn (Layer 0) — Head {h}')
                #         plt.xlabel('Key index (j)')
                #         plt.ylabel('Query index (i)')
                #
                #         plt.xticks(idx, idx, fontsize=8)
                #         plt.yticks(idx, idx, fontsize=8)
                #
                #         ax = plt.gca()
                #         ax.set_xticks(idx - 0.5, minor=True)
                #         ax.set_yticks(idx - 0.5, minor=True)
                #         ax.grid(which='minor', linewidth=0.3, alpha=0.3)
                #
                #         plt.colorbar(label='Attention weight')
                #         plt.tight_layout()
                #         plt.savefig(f"{save_prefix}_head{h}.png", dpi=150, bbox_inches='tight')
                #         plt.close()

                with open(attn_dir / f'example{shown+1}_prediction.txt', 'w') as f:
                    f.write(f"Input:  {input_str}\n")
                    f.write(f"Target: {target_str}\n")
                    f.write(f"Pred:   {pred_str}\n")
                    f.write(f"Correct: {is_correct}\n")

                shown += 1




def analyze_head_specialization(attention_data, output_dir):
    def _entropy(p, eps=1e-12):
        p = np.clip(p, eps, 1.0)
        return -(p * np.log(p)).sum(axis=-1)

    def _mean_diag(attn):
        N, Lq, Lk = attn.shape
        if Lq != Lk:
            return None
        return float(np.mean([np.mean(np.diag(attn[i])) for i in range(N)]))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    head_stats = {'encoder': [], 'decoder_self': [], 'decoder_cross': []}

    def analyze_block(name, blocks):
        if not blocks:
            return
        L = len(blocks[0])
        for li in range(L):
            per_sample = [sample[li] for sample in blocks]  # [H,Lq,Lk]
            H = per_sample[0].shape[0]
            stack = np.stack(per_sample, axis=0)  # [N,H,Lq,Lk]
            N, _, Lq, Lk = stack.shape
            layer_list = []
            for h in range(H):
                attn = stack[:, h, :, :]  # [N,Lq,Lk]
                layer_list.append({
                    'entropy': float(_entropy(attn).mean()),
                    'diag_attn': _mean_diag(attn),
                    'row_max_mean': float(attn.max(axis=-1).mean()),
                    'concentration': float((attn**2).sum(axis=-1).mean()),
                    'Lq': int(Lq), 'Lk': int(Lk), 'num_samples': int(N)
                })
            head_stats[name].append(layer_list)

    analyze_block('encoder', attention_data.get('encoder_attention', []))
    analyze_block('decoder_self', attention_data.get('decoder_self_attention', []))
    analyze_block('decoder_cross', attention_data.get('decoder_cross_attention', []))

    with open(out_dir / 'head_analysis.json', 'w') as f:
        json.dump(head_stats, f, indent=2)

    return head_stats


# -------------------- main --------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description='Analyze attention patterns')
    parser.add_argument('--model-path', default='results/best_model.pth', help='Path to trained model (.pth)')
    parser.add_argument('--data-dir', default='data', help='Data directory')
    parser.add_argument('--output-dir', default='results', help='Output directory')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--num-samples', type=int, default=100, help='Number of samples to analyze')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)

    out_root = Path(args.output_dir)
    (out_root / 'attention_patterns').mkdir(parents=True, exist_ok=True)
    (out_root / 'head_analysis').mkdir(parents=True, exist_ok=True)

    vocab_size = get_vocab_size()
    model = Seq2SeqTransformer(
        vocab_size=vocab_size,
        d_model=128, num_heads=4,
        num_encoder_layers=2, num_decoder_layers=2,
        d_ff=512
    ).to(device)
    state = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state)
    print(f"Loaded model from {args.model_path}")

    _, _, test_loader = create_dataloaders(args.data_dir, args.batch_size)

    print("Extracting attention weights...")
    attn_data = extract_attention_weights(model, test_loader, device, args.num_samples)
    sample_idx = 0
    block = attn_data['decoder_self_attention'][sample_idx]
    title_prefix = 'Decoder Self'
    if not block:
        block = attn_data['decoder_cross_attention'][sample_idx];
        title_prefix = 'Decoder Cross'
    if not block:
        block = attn_data['encoder_attention'][sample_idx];
        title_prefix = 'Encoder'

    layer_attn = None
    for L in block:
        if L is not None:
            layer_attn = L  # [num_heads, out_len (Tq), in_len (Tk)]
            break

    H, out_len, in_len = layer_attn.shape
    input_tokens = [str(i) for i in range(in_len)]
    output_tokens = [str(i) for i in range(out_len)]


    visualize_attention_pattern(
        attention_weights=layer_attn,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        title=f"{title_prefix} – all heads",
        save_path=f"{title_prefix.lower().replace(' ', '_')}_all_heads.png"
    )


    print("Analyzing head specialization...")
    stats = analyze_head_specialization(attn_data, output_dir='attn_analysis',)
    print('Saved head_analysis.json to attn_analysis/')


    _ = ablation_study(model, test_loader, device, out_root / 'head_analysis')

    visualize_example_predictions(model, test_loader, device, out_root, num_examples=5)

    print(f"\nAnalysis complete! Results saved to {out_root}")


if __name__ == '__main__':
    main()
