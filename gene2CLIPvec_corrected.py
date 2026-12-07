"""Leakage-controlled CLIP text embeddings for gene-pair prediction.

Run from a project directory containing predictionData/train_text.txt etc.
The encoder receives gene-name strings, NOT biological descriptions or images.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer


def read_pairs(path):
    pairs = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"{path}:{n}: expected two gene names")
        pairs.append(tuple(fields))
    return pairs


def read_labeled(pairs_path, labels_path):
    pairs = read_pairs(pairs_path)
    labels = Path(labels_path).read_text().splitlines()
    if len(pairs) != len(labels):
        raise ValueError(f"Pair/label count mismatch: {pairs_path}")
    if any(x.strip() not in {'0', '1'} for x in labels):
        raise ValueError(f"Labels must be 0 or 1: {labels_path}")
    return pairs, [int(x) for x in labels]


def canonical(pair):
    return tuple(sorted(pair))


class PositivePairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = list(pairs)
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, i):
        return self.pairs[i]


def multi_positive_loss(a, b, positive_edges, temperature):
    """Multi-positive symmetric InfoNCE; unknown pairs are NOT assumed known negatives.

    For each row, every known positive in the opposite batch is a positive.
    Same-gene pairs are excluded from denominator unless also a true positive.
    """
    sim = a @ b.T / temperature
    mask = torch.tensor([[canonical((x, y)) in positive_edges for y in b.genes]
                         for x in a.genes], device=sim.device, dtype=torch.bool)
    same = torch.tensor([[x == y for y in b.genes] for x in a.genes],
                        device=sim.device, dtype=torch.bool)
    allowed = (~same) | mask
    def directional(logits, positives, candidates):
        valid = positives.any(dim=1)
        if not valid.any():
            return logits.sum() * 0
        log_den = torch.logsumexp(logits.masked_fill(~candidates, -torch.inf), dim=1)
        log_num = torch.logsumexp(logits.masked_fill(~positives, -torch.inf), dim=1)
        return (log_den[valid] - log_num[valid]).mean()
    return (directional(sim, mask, allowed) + directional(sim.T, mask.T, allowed.T)) / 2


def encode(text_encoder, projection, tokenizer, genes, device):
    tok = tokenizer([f"Gene {g}" for g in genes], padding=True, truncation=True,
                    max_length=77, return_tensors='pt').to(device)
    # CLIP uses EOS pooling (rather than averaging padded tokens).
    outputs = text_encoder(**tok)
    eos_id = tokenizer.eos_token_id
    eos_positions = (tok['input_ids'] == eos_id).int().argmax(dim=1)
    pooled = outputs.last_hidden_state[torch.arange(len(genes), device=device), eos_positions]
    return F.normalize(projection(pooled), dim=-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True, help='Directory containing train_text.txt etc.')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--model-name', default='openai/clip-vit-base-patch32')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--temperature', type=float, default=0.07)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    if args.temperature <= 0:
        raise ValueError('temperature must be positive')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    data_dir = Path(args.data_dir); out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    for name in ('train', 'valid', 'test'):
        splits[name] = read_labeled(data_dir / f'{name}_text.txt', data_dir / f'{name}_label.txt')
    train_pairs, train_labels = splits['train']
    labels_by_pair = defaultdict(set)
    for pair, label in zip(train_pairs, train_labels):
        labels_by_pair[canonical(pair)].add(label)
    conflicts = {pair for pair, labs in labels_by_pair.items() if len(labs) > 1}
    positive_edges = {canonical(pair) for pair, label in zip(train_pairs, train_labels)
                      if label == 1 and canonical(pair) not in conflicts and pair[0] != pair[1]}
    if not positive_edges:
        raise ValueError('No unambiguous training positives')
    # Explicit audit: no held-out positive is allowed as a training edge.
    held_out = {canonical(pair) for split in ('valid', 'test')
                for pair in splits[split][0]}
    overlap = positive_edges & held_out
    if overlap:
        raise ValueError(f'{len(overlap)} training edges overlap held-out pairs; revise splits')
    all_genes = sorted({gene for pairs, _ in splits.values() for pair in pairs for gene in pair})
    clean_pairs = sorted(positive_edges)
    (out_dir / 'train_positive_pairs_only.txt').write_text(''.join(f'{a} {b}\n' for a, b in clean_pairs))
    audit = {'train_positive_edges_after_conflict_removal': len(clean_pairs),
             'conflicting_train_pairs_excluded': len(conflicts),
             'held_out_edge_overlap': len(overlap), 'all_genes': len(all_genes),
             'train_graph_genes': len({g for pair in clean_pairs for g in pair}),
             'seed': args.seed}
    (out_dir / 'audit.json').write_text(json.dumps(audit, indent=2))
    print('Audit:', audit)
    tokenizer = CLIPTokenizer.from_pretrained(args.model_name)
    text_encoder = CLIPTextModel.from_pretrained(args.model_name).to(device)
    projection = nn.Linear(text_encoder.config.hidden_size, 200, bias=False).to(device)
    optimizer = torch.optim.AdamW([
        {'params': text_encoder.parameters(), 'lr': args.lr},
        {'params': projection.parameters(), 'lr': args.lr * 5}], weight_decay=0.01)
    loader = DataLoader(PositivePairDataset(clean_pairs), batch_size=args.batch_size,
                        shuffle=True, num_workers=0)
    history = []
    for epoch in range(args.epochs):
        text_encoder.train(); projection.train(); total = 0.
        for ga, gb in tqdm(loader, desc=f'Epoch {epoch+1}/{args.epochs}'):
            ga, gb = list(ga), list(gb)
            za = encode(text_encoder, projection, tokenizer, ga, device)
            zb = encode(text_encoder, projection, tokenizer, gb, device)
            # Attach gene identities for constructing the multi-positive mask.
            za.genes = ga; zb.genes = gb
            loss = multi_positive_loss(za, zb, positive_edges, args.temperature)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item()
        avg = total / len(loader); history.append(avg)
        print(f'Epoch {epoch+1}: loss={avg:.5f}')
    model_dir = out_dir / 'VLM_model'; emb_dir = out_dir / 'embeddings'
    model_dir.mkdir(exist_ok=True); emb_dir.mkdir(exist_ok=True)
    text_encoder.save_pretrained(model_dir); tokenizer.save_pretrained(model_dir)
    torch.save(projection.state_dict(), model_dir / 'projection_200d.pt')
    text_encoder.eval(); projection.eval(); embeddings = {}
    with torch.no_grad():
        for start in tqdm(range(0, len(all_genes), args.batch_size), desc='Embedding all genes'):
            chunk = all_genes[start:start+args.batch_size]
            zs = encode(text_encoder, projection, tokenizer, chunk, device).cpu().numpy()
            embeddings.update(zip(chunk, zs))
    torch.save(embeddings, emb_dir / 'gene_embeddings_200d.pt')
    (out_dir / 'training_history.json').write_text(json.dumps(history, indent=2))
    print(f'Saved {len(embeddings)} gene embeddings to {emb_dir}')


if __name__ == '__main__':
    main()
