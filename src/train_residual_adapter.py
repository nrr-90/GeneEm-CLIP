"""Residual adapter on frozen pretrained CLIP/PCA gene vectors.
Train labels only. Save embeddings after each epoch for downstream validation.
This does not fine-tune CLIP or use test labels.
"""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Adapter(nn.Module):
    def __init__(self, dim=200, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self, x, alpha):
        return F.normalize(x + alpha * self.net(x), dim=-1)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',required=True)
    p.add_argument('--embedding-pt',required=True,help='Frozen pretrained CLIP + train-only PCA embeddings')
    p.add_argument('--output-dir',required=True)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=1024)
    p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--alpha',type=float,default=0.2)
    p.add_argument('--reg',type=float,default=0.1)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    raw=torch.load(a.embedding_pt,map_location='cpu',weights_only=False)
    genes=sorted(raw); ix={g:i for i,g in enumerate(genes)}
    base=torch.stack([torch.as_tensor(raw[g],dtype=torch.float32).flatten() for g in genes])
    if base.shape[1]!=200:raise ValueError(f'Expected 200D vectors, got {base.shape}')
    base=F.normalize(base,dim=-1).to(device)
    def load(split):
        lines=(Path(a.data_dir)/f'{split}_text.txt').read_text().splitlines()
        labels=(Path(a.data_dir)/f'{split}_label.txt').read_text().splitlines()
        if len(lines)!=len(labels):raise ValueError('Mismatched rows')
        pairs=[tuple(x.split()) for x in lines]
        if any(len(x)!=2 for x in pairs):raise ValueError('Bad pair')
        return pairs,[int(y) for y in labels]
    pairs,labels=load('train')
    labelsets={}
    for pair,y in zip(pairs,labels):labelsets.setdefault(tuple(sorted(pair)),set()).add(y)
    conflicts={k for k,v in labelsets.items() if len(v)>1}
    filtered=[(ix[x],ix[y],float(z)) for (x,y),z in zip(pairs,labels) if tuple(sorted((x,y))) not in conflicts]
    # Important: only training rows enter the optimization objective.
    ids=torch.tensor([(i,j) for i,j,_ in filtered],dtype=torch.long)
    ys=torch.tensor([z for _,_,z in filtered],dtype=torch.float32)
    model=Adapter().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    history=[]
    def save(epoch):
        model.eval()
        with torch.no_grad():
            z=model(base,a.alpha).cpu()
        dest=out/f'epoch_{epoch}'/'embeddings';dest.mkdir(parents=True,exist_ok=True)
        torch.save({g:z[i].clone() for i,g in enumerate(genes)},dest/'gene_embeddings_200d.pt')
    save(0)
    for epoch in range(1,a.epochs+1):
        model.train(); perm=torch.randperm(len(ids)); total=0
        for idx in perm.split(a.batch_size):
            ij=ids[idx].to(device); y=ys[idx].to(device)
            z1=model(base[ij[:,0]],a.alpha);z2=model(base[ij[:,1]],a.alpha)
            # Train on known positive/negative pairs. Cosine logits; no held-out pairs.
            logits=(z1*z2).sum(-1)*5
            bce=F.binary_cross_entropy_with_logits(logits,y)
            reg=((z1-base[ij[:,0]])**2).sum(-1).mean()+((z2-base[ij[:,1]])**2).sum(-1).mean()
            loss=bce+a.reg*reg
            opt.zero_grad();loss.backward();opt.step()
            total+=float(loss.detach())*len(idx)
        save(epoch)
        record={'epoch':epoch,'train_loss':total/len(ids)};history.append(record)
        print(record,flush=True)
    (out/'audit.json').write_text(json.dumps({'base_embedding_file':a.embedding_pt,'seed':a.seed,'training_rows':len(ids),'conflicting_pairs_removed':len(conflicts),'genes':len(genes),'alpha':a.alpha,'reg':a.reg,'note':'Select epoch using downstream GGIPNN validation AUPRC; never test performance'},indent=2))
    (out/'history.json').write_text(json.dumps(history,indent=2))
    print('Saved epoch_0 (pretrained control) through epoch_'+str(a.epochs),flush=True)
if __name__=='__main__':main()
