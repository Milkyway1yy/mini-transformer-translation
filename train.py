import argparse,json,random
from pathlib import Path
import torch
from torch.nn import functional as F
from model import Transformer
SPECIAL=['<pad>','<bos>','<eos>','<unk>']
def corpus():
    # Original, deliberately limited compositional corpus; not a real-world benchmark.
    subjects=[('i','我'),('you','你'),('we','我们'),('they','他们')]
    verbs=[('like','喜欢'),('see','看见'),('want','想要')]
    objects=[('apples','苹果'),('books','书'),('flowers','花'),('cats','猫'),('dogs','狗'),('tea','茶'),('coffee','咖啡'),('water','水')]
    return [(f'{s} {v} {o}',a+b+c) for s,a in subjects for v,b in verbs for o,c in objects]
def vocab(texts,tokenize):return SPECIAL+sorted({w for s in texts for w in tokenize(s)})
def encode(s,v,tokenize):
    lookup={w:i for i,w in enumerate(v)}
    return [1]+[lookup.get(w,3) for w in tokenize(s)]+[2]
def batch(pairs,sv,tv):
    def pad(rows):return torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in rows],batch_first=True)
    return pad([encode(s,sv,str.split) for s,t in pairs]),pad([encode(t,tv,list) for s,t in pairs])
@torch.no_grad()
def translate(model,text,sv,tv,max_len=40):
    model.eval();src=torch.tensor([encode(text,sv,str.split)]);out=torch.tensor([[1]])
    for _ in range(max_len):
        logits=model(src,out)[:,-1].clone();logits[:,[0,1]]=float('-inf');idx=logits.argmax(-1).item()
        if idx==2:break
        out=torch.cat([out,torch.tensor([[idx]])],1)
    return ''.join(tv[i] for i in out[0,1:].tolist())
def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=100);p.add_argument('--output',default='results');p.add_argument('--data',help='UTF-8 TSV: English TAB Chinese, no header');p.add_argument('--translate');a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(42);random.seed(42);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if a.translate:
        ck=torch.load(out/'model.pt',map_location='cpu');model=Transformer(len(ck['sv']),len(ck['tv']));model.load_state_dict(ck['model']);print(translate(model,a.translate,ck['sv'],ck['tv']));return
    pairs=corpus() if not a.data else [tuple(line.strip().split('\t')) for line in Path(a.data).read_text().splitlines() if line.strip()]
    if any(len(pair)!=2 for pair in pairs):raise ValueError('Expected exactly two tab-separated fields')
    # Group by source so alternate translations cannot leak across splits.
    grouped={}
    for s,t in pairs:grouped.setdefault(s,[]).append((s,t))
    keys=sorted(grouped);random.shuffle(keys)
    if len(keys)<20:raise ValueError('Need at least 20 distinct source sentences')
    n=len(keys);train=[p for k in keys[:int(.75*n)] for p in grouped[k]];val=[p for k in keys[int(.75*n):int(.875*n)] for p in grouped[k]];test=[p for k in keys[int(.875*n):] for p in grouped[k]]
    sv=vocab([s for s,t in train],str.split);tv=vocab([t for s,t in train],list);model=Transformer(len(sv),len(tv));opt=torch.optim.Adam(model.parameters(),lr=.001);best=float('inf');history=[]
    for epoch in range(a.epochs):
        random.shuffle(train);model.train();losses=[]
        for start in range(0,len(train),24):
            src,tgt=batch(train[start:start+24],sv,tv);logits=model(src,tgt[:,:-1]);loss=F.cross_entropy(logits.reshape(-1,len(tv)),tgt[:,1:].reshape(-1),ignore_index=0)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            src,tgt=batch(val,sv,tv);vl=F.cross_entropy(model(src,tgt[:,:-1]).reshape(-1,len(tv)),tgt[:,1:].reshape(-1),ignore_index=0).item()
        history.append({'epoch':epoch+1,'train_loss':sum(losses)/len(losses),'val_loss':vl})
        if vl<best:best=vl;torch.save({'model':model.state_dict(),'sv':sv,'tv':tv},out/'model.pt')
    model.load_state_dict(torch.load(out/'model.pt',map_location='cpu')['model']);examples=[{'source':s,'reference':t,'prediction':translate(model,s,sv,tv)} for s,t in test]
    report={'seed':42,'dataset':'original synthetic compositional corpus' if not a.data else 'user TSV','sizes':{'train':len(train),'validation':len(val),'test':len(test)},'exact_match':sum(x['reference']==x['prediction'] for x in examples)/len(examples),'examples':examples,'history':history}
    (out/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print('Test exact match:',report['exact_match'])
if __name__=='__main__':main()
