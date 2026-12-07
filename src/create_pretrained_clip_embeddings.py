"""Frozen pretrained CLIP gene-name embeddings, reduced to 200D using training-only PCA.
No interaction labels or validation/test data used to fit PCA.
"""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from transformers import CLIPTextModel, CLIPTokenizer
from tqdm.auto import tqdm


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--model-name', default='openai/clip-vit-base-patch32')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    a = p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    splits = {}
    for name in ('train','valid','test'):
        lines = (Path(a.data_dir) / f'{name}_text.txt').read_text().splitlines()
        pairs = [line.split() for line in lines if line.strip()]
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError(f'Invalid pairs in {name}')
        splits[name] = pairs
    train_genes = sorted({g for pair in splits['train'] for g in pair})
    genes = sorted({g for pairs in splits.values() for pair in pairs for g in pair})
    device = 'cuda' if a.device == 'auto' and torch.cuda.is_available() else ('cpu' if a.device == 'auto' else a.device)
    print(f'Encoding {len(genes)} genes; fitting PCA on {len(train_genes)} train genes only; device={device}', flush=True)
    tokenizer = CLIPTokenizer.from_pretrained(a.model_name)
    model = CLIPTextModel.from_pretrained(a.model_name).to(device).eval()
    for param in model.parameters(): param.requires_grad_(False)
    all_vectors = []
    with torch.inference_mode():
        for start in tqdm(range(0,len(genes),a.batch_size), desc='Frozen CLIP encoding'):
            batch = genes[start:start+a.batch_size]
            toks = tokenizer([f'Gene {g}' for g in batch], padding=True, truncation=True, max_length=77, return_tensors='pt').to(device)
            outputs = model(**toks)
            eos_pos = (toks['input_ids'] == tokenizer.eos_token_id).int().argmax(dim=1)
            pooled = outputs.last_hidden_state[torch.arange(len(batch), device=device), eos_pos]
            all_vectors.append(pooled.float().cpu().numpy())
    raw = np.concatenate(all_vectors, axis=0)
    gene_idx = {g:i for i,g in enumerate(genes)}
    train_idx = [gene_idx[g] for g in train_genes]
    pca = PCA(n_components=200, svd_solver='randomized', random_state=a.seed)
    pca.fit(raw[train_idx])
    reduced = pca.transform(raw).astype(np.float32)
    reduced /= np.maximum(np.linalg.norm(reduced, axis=1, keepdims=True), 1e-12)
    embeddings = {g:torch.from_numpy(reduced[i].copy()) for i,g in enumerate(genes)}
    emb_dir = out/'embeddings'; emb_dir.mkdir(exist_ok=True)
    path = emb_dir/'gene_embeddings_200d.pt'
    torch.save(embeddings, path)
    audit = {'method':'frozen_pretrained_CLIP_EOS_plus_train_only_PCA_200D', 'model':a.model_name, 'seed':a.seed, 'all_genes':len(genes), 'train_genes_for_pca':len(train_genes), 'PCA_explained_variance_ratio_sum':float(pca.explained_variance_ratio_.sum()), 'labels_used':False, 'embedding_file':str(path)}
    (out/'embedding_audit.json').write_text(json.dumps(audit,indent=2))
    print('AUDIT:',json.dumps(audit,indent=2),flush=True)
    print('Saved:',path,flush=True)

if __name__ == '__main__': main()
