import csv,json,random,hashlib,pathlib,time,os
import numpy as np, torch
import torch.nn as nn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
P=pathlib.Path('outputs'); P.mkdir(exist_ok=True)
C=['A','B','C','D']; NUM=['N'+str(i) for i in range(1,9)]; HEAD='FISH TREE HILL POT BIRD BOAT WATER OX'.split(); PRE='CROSS RING FORK'.split(); SUF='JAR COMB GRID'.split()
meaningA=dict(zip(HEAD,'star tree hill pot bird boat water ox'.split())); meaningB=dict(zip(HEAD,'fish tree hill pot bird boat water ox'.split()))
def dataset(seed,n):
 r=random.Random(seed); data=[]
 for c in C:
  for _ in range(n):
   num=r.choice(NUM); h=r.choice(HEAD); p=r.choice(PRE) if r.random()<.6 else None; s=r.choice(SUF) if r.random()<.7 else None
   g=[x for x in ([h,num,p,s] if c=='C' else [p,num,h,s]) if x]
   if c=='D': r.shuffle(g)
   m=f'{num[1:]} {(meaningA if c=="A" else meaningB)[h]}' if c in 'AB' else ''
   data.append((g,c,m))
 r.shuffle(data); return [(f'S{i+1:04}',g,c,m) for i,(g,c,m) in enumerate(data)]
def write(name,rows,header):
 with (P/name).open('w',newline='') as f:
  w=csv.writer(f); w.writerow(header); w.writerows(rows)
def features(g):
 t=['N' if x in NUM else 'H' if x in HEAD else 'P' if x in PRE else 'S' for x in g]; d={'len:'+str(len(g)):1}
 for i,k in enumerate(t): d['pos:'+str(i)+':'+k]=1; d['end:'+str(len(g)-1-i)+':'+k]=1
 for a,b in zip(t,t[1:]): d['pair:'+a+b]=1
 return d
train=dataset(2601,1000); test=dataset(2602,250)
write('blind.csv',[(i,' '.join(g)) for i,g,c,m in test],['id','glyph_sequence']); write('truth.csv',[(i,c,m) for i,g,c,m in test],['id','group','core_meaning'])
commitment=hashlib.sha256((P/'truth.csv').read_bytes()).hexdigest(); assert commitment=='4a0a24331981c3b84f39cdc15c9fe55c9bc7c818b06826a7aa1bfe5b1b8ec21d'
with (P/'blind.csv').open() as f: blind=list(csv.DictReader(f))
G=[x['glyph_sequence'].split() for x in blind]
base=make_pipeline(DictVectorizer(),LogisticRegression(max_iter=1000,random_state=9)); base.fit([features(g) for _,g,c,_ in train],['L' if c in 'AB' else c for _,g,c,_ in train]); bp=base.predict([features(g) for g in G]); bprob=base.predict_proba([features(g) for g in G])[:,list(base.classes_).index('L')]
print('Train/test',len(train),len(G),'truth commitment',commitment)

LANGS=['en','ta','hi']; nums={'en':'one two three four five six seven eight'.split(),'ta':'ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு'.split(),'hi':'एक दो तीन चार पाँच छह सात आठ'.split()}; keys='fish star tree hill pot bird boat water ox'.split()
words={'en':dict(zip(keys,keys)),'ta':dict(zip(keys,'மீன் விண்மீன் மரம் மலை பானை பறவை படகு நீர் எருது'.split())),'hi':dict(zip(keys,'मछली तारा पेड़ पहाड़ी घड़ा पक्षी नाव पानी बैल'.split()))}
PAD,BOS,EOS='<pad>','<bos>','<eos>'; vocab=list(dict.fromkeys([PAD,BOS,EOS,'DECODE','TRANSLATE','NONE','ASTRO','CATCH','L','C','D','OR']+LANGS+NUM+HEAD+PRE+SUF+[w for l in LANGS for w in nums[l]+list(words[l].values())])); vid={x:i for i,x in enumerate(vocab)}
def inp(g,l,h='NONE'): return ['DECODE',l,h]+g
def target(g,c,l,hint='NONE'):
 if c not in ('A','B','L'): return [c]
 n=next(x for x in g if x in NUM); h=next(x for x in g if x in HEAD); a=['L',nums[l][int(n[1:])-1]]
 if h=='FISH': return a+([words[l]['star']] if hint=='ASTRO' else [words[l]['fish']] if hint=='CATCH' else [words[l]['fish'],'OR',words[l]['star']])
 return a+[words[l][meaningB[h]]]
def pad(seqs):
 out=torch.full((len(seqs),max(map(len,seqs))),vid[PAD],dtype=torch.long)
 for i,s in enumerate(seqs): out[i,:len(s)]=torch.tensor([vid[x] for x in s])
 return out

random.seed(2604); np.random.seed(2604); torch.manual_seed(2604); torch.set_num_threads(2)
class TinySLM(nn.Module):
 def __init__(self):
  super().__init__(); d=48; h=80; self.emb=nn.Embedding(len(vocab),d,padding_idx=vid[PAD]); self.enc=nn.GRU(d,h,batch_first=True); self.dec=nn.GRU(d,h,batch_first=True); self.out=nn.Linear(h,len(vocab))
 def encode(self,x):
  z,_=self.enc(self.emb(x)); return z[torch.arange(len(x)),(x!=vid[PAD]).sum(1)-1].unsqueeze(0)
 def forward(self,x,y):
  z,_=self.dec(self.emb(y),self.encode(x)); return self.out(z)
 @torch.no_grad()
 def generate(self,x):
  h=self.encode(x); cur=torch.full((len(x),1),vid[BOS],dtype=torch.long); toks=[]; first=None
  for _ in range(6):
   z,h=self.dec(self.emb(cur),h); logits=self.out(z[:,0]); first=logits.clone() if first is None else first; cur=logits.argmax(1,keepdim=True); toks.append(cur[:,0])
  return torch.stack(toks,1),first
model=TinySLM(); print('Parameters',sum(p.numel() for p in model.parameters()))
def fit(rows,epochs,lr,seed):
 x=pad([a for a,b in rows]); y=pad([[BOS]+b+[EOS] for a,b in rows]); opt=torch.optim.AdamW(model.parameters(),lr=lr); gen=torch.Generator().manual_seed(seed); hist=[]
 for ep in range(epochs):
  total=0.
  for ix in torch.randperm(len(x),generator=gen).split(256):
   opt.zero_grad(); z=model(x[ix],y[ix,:-1]); loss=nn.functional.cross_entropy(z.reshape(-1,len(vocab)),y[ix,1:].reshape(-1),ignore_index=vid[PAD]); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); total+=float(loss.detach())*len(ix)
  hist.append(total/len(x))
 return hist
pre=[(['TRANSLATE',dst,nums[src][n],words[src][k]],[nums[dst][n],words[dst][k]]) for src in LANGS for dst in LANGS for n in range(8) for k in keys]
t0=time.perf_counter(); ph=fit(pre,14,.005,11); ps=time.perf_counter()-t0; print('Pretrain rows/loss/time',len(pre),ph[0],ph[-1],ps)

ft=[]
for _,g,c,_ in train:
 for l in LANGS:
  ft.append((inp(g,l),target(g,c,l)))
  if c in 'AB' and 'FISH' in g:
   for h in ['ASTRO','CATCH']: ft.append((inp(g,l,h),target(g,c,l,h)))
t0=time.perf_counter(); fh=fit(ft,12,.003,12); fs=time.perf_counter()-t0; print('Fine-tune rows/loss/time',len(ft),fh[0],fh[-1],fs)

def predict(rows):
 model.eval(); outputs=[]; prob=[]
 for i in range(0,len(rows),256):
  z,first=model.generate(pad(rows[i:i+256])); prob.extend(first[:,[vid[x] for x in ['L','C','D']]].softmax(1)[:,0].tolist())
  for seq in z.tolist():
   t=[]
   for k in seq:
    if k==vid[EOS]: break
    t.append(vocab[k])
   outputs.append(t)
 return outputs,np.array(prob)
preds={}; probs={}; hints={}
for l in LANGS:
 preds[l],probs[l]=predict([inp(g,l) for g in G])
 for h in ['ASTRO','CATCH']:
  ix=[i for i,g in enumerate(G) if 'FISH' in g]; out,_=predict([inp(G[i],l,h) for i in ix]); hints[l,h]=dict(zip(ix,out))
write('predictions.csv',[(blind[i]['id'],l,' '.join(preds[l][i]),float(probs[l][i]),' '.join(hints[l,'ASTRO'].get(i,[])),' '.join(hints[l,'CATCH'].get(i,[]))) for i in range(len(G)) for l in LANGS],['id','language','output','p_language','astro','catch']); pred_hash=hashlib.sha256((P/'predictions.csv').read_bytes()).hexdigest(); print('Prediction commitment',pred_hash)

assert hashlib.sha256((P/'truth.csv').read_bytes()).hexdigest()==commitment
with (P/'truth.csv').open() as f: truth=list(csv.DictReader(f))
assert [r['id'] for r in truth]==[r['id'] for r in blind]
y=np.array([r['group'] for r in truth]); y3=np.array(['L' if c in 'AB' else c for c in y]); binary=y3=='L'; seen={tuple(g) for _,g,_,_ in train}; novel=np.array([tuple(g) not in seen for g in G]); fish=[i for i,g in enumerate(G) if binary[i] and 'FISH' in g]
def metrics(p,prob,out,l,hfn):
 p=np.array(p); exp=[target(g,c,l) for g,c in zip(G,y3)]
 return {'structure':float(np.mean(p==y3)),'balanced':float(balanced_accuracy_score(y3,p)),'novel':float(np.mean(p[novel]==y3[novel])),'random_fp':float(np.mean(p[y=='D']=='L')),'auc':float(roc_auc_score(binary,prob)),'exact':float(np.mean([a==b for a,b in zip(out,exp)])),'ambiguity':float(np.mean([out[i]==exp[i] for i in fish])),'hint':float(np.mean([hfn(i,h)==target(G[i],'L',l,h) for i in fish for h in ['ASTRO','CATCH']])),'nonlanguage_gloss':float(np.mean([len(out[i])>1 for i in range(len(G)) if not binary[i]]))}
results={}
for l in LANGS:
 bout=[target(g,c,l) for g,c in zip(G,bp)]; results['rules_'+l]=metrics(bp,bprob,bout,l,lambda i,h:target(G[i],bp[i],l,h))
 out=preds[l]; pp=[o[0] if o else 'INVALID' for o in out]; results['slm_'+l]=metrics(pp,probs[l],out,l,lambda i,h:hints[l,h][i])
print('Novel rows',novel.sum(),'fish language rows',len(fish)); print(json.dumps(results,indent=2))
report={'truth_sha256':commitment,'prediction_sha256':pred_hash,'params':sum(p.numel() for p in model.parameters()),'pretrain_rows':len(pre),'finetune_rows':len(ft),'pretrain_seconds':ps,'finetune_seconds':fs,'pretrain_loss':ph,'finetune_loss':fh,'novel_n':int(novel.sum()),'fish_n':len(fish),'metrics':results,'torch':torch.__version__}; (P/'results.json').write_text(json.dumps(report,indent=2)); torch.save({'state_dict':model.state_dict(),'vocab':vocab},P/'tiny_slm.pt')

import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(9,4)); ks=['structure','novel','exact','ambiguity','hint']; x=np.arange(len(ks))
for j,name in enumerate(['rules_en','slm_en','slm_ta','slm_hi']): ax.bar(x+(j-1.5)*.19,[results[name][k] for k in ks],.19,label=name)
ax.set_xticks(x,ks); ax.set_ylim(0,1.08); ax.legend(); ax.set_ylabel('Fraction correct'); fig.tight_layout(); plt.show()
for i in fish[:4]: print(' '.join(G[i]), '|', ' '.join(preds['ta'][i]), '| hint:', ' '.join(hints['ta','ASTRO'][i]))
