# Read-only. Prints only aggregate numbers; never prints problem text.
import json, glob, hashlib, math, random, os, sys
# Usage on the cluster login node: python3 - <RESULTS_DIR> < osu_paired_quality.py
# The seed-2 and seed-3 pairs were run on a second cluster; pass that cluster's results directory the same way.
root=sys.argv[1] if len(sys.argv)>1 else os.environ['SLLM_OSU_RESULTS']
runs={}
for d in sorted(glob.glob(root+'/*/GRPO/*')):
    stamp=d.split('/')[-3]
    vals=sorted(glob.glob(d+'/val_generations/*.jsonl'), key=lambda p:int(os.path.basename(p).split('.')[0]))
    runs[stamp]={'dir':d,'vals':{int(os.path.basename(p).split('.')[0]):p for p in vals},'done':os.path.exists(d+'/DONE')}
first=None
for s,r in runs.items():
    if r['vals']:
        p=list(r['vals'].values())[0]
        with open(p) as f: first=json.loads(f.readline())
        print('KEYS', sorted(first.keys())); break
for s,r in runs.items(): print('RUN', s, 'done' if r['done'] else 'running', sorted(r['vals']))
def load(stamp,step):
    out={}
    with open(runs[stamp]['vals'][step]) as f:
        for i,l in enumerate(f):
            x=json.loads(l)
            key=None
            for k in ('index','idx','uid','id','problem_id','unique_id'):
                if k in x: key=('k',str(x[k])); break
            if key is None:
                txt=x.get('input') or x.get('prompt') or x.get('question') or ''
                key=('h',hashlib.sha256(txt.encode()).hexdigest()) if txt else ('i',i)
            out[key]=int(x['acc'])
    return out
def mcnemar(b,c):
    n=b+c
    if n==0: return 1.0
    k=min(b,c); p=sum(math.comb(n,i) for i in range(0,k+1))/2**n
    return min(1.0,2*p)
def compare(a,b,step,label):
    A=load(a,step); B=load(b,step)
    keys=sorted(set(A)&set(B))
    kinds=set(k[0] for k in keys)
    n=len(keys); ya=[A[k] for k in keys]; yb=[B[k] for k in keys]
    b_only=sum(1 for x,y in zip(ya,yb) if x==1 and y==0); c_only=sum(1 for x,y in zip(ya,yb) if x==0 and y==1)
    diff=100*(sum(ya)-sum(yb))/n
    rng=random.Random(20261220); bs=[]
    for _ in range(10000):
        idx=[rng.randrange(n) for _ in range(n)]
        bs.append(100*sum(ya[i]-yb[i] for i in idx)/n)
    bs.sort()
    print('PAIR', json.dumps(dict(label=label,step=step,n=n,key_kind=sorted(kinds),a_correct=sum(ya),b_correct=sum(yb),
        diff_pp=round(diff,2),a_only=b_only,b_only=c_only,mcnemar_p=round(mcnemar(b_only,c_only),4),
        boot95=[round(bs[249],2),round(bs[9749],2)])))
def find(prefix):
    c=[s for s in runs if s.startswith(prefix)]
    return c
plan=[('8b-tail-s1-1797731342','8b-sync-s1-','8B s1 Tail vs Sync'),
      ('8b-sorted-s1-','8b-sync-s1-','8B s1 Sorted vs Sync'),
      ('8b-tail-s2-','8b-sync-s2-','8B s2 Tail vs Sync'),
      ('8b-sync-s2-','8b-sync-s1-','8B Sync s2 vs Sync s1 (training seed)'),
      ('8b-tail-s2-','8b-tail-s1-1797731342','8B Tail s2 vs Tail s1 (training seed)'),
      ('1.7b-tail-s1-','1.7b-sync-s1-','1.7B Tail vs Sync'),
      ('1.7b-sorted-s1-','1.7b-sync-s1-','1.7B Sorted vs Sync'),
      ('1.7b-sync-repeat1-','1.7b-sync-s1-','1.7B Sync repeat vs Sync (same seed)'),
      ('1.7b-sorted-s1-','1.7b-sync-repeat1-','1.7B Sorted vs Sync repeat'),
      # second-cluster pairs (run with <root> = that cluster's results directory)
      ('1.7b-tail-s2-','1.7b-sync-s2-','1.7B s2 Tail vs Sync'),
      ('1.7b-tail-s3-2gpu-a6000','1.7b-sync-s3-2gpu-a6000','1.7B s3 Tail vs Sync (A6000)')]
for a,b,label in plan:
    A=[s for s in runs if s.startswith(a) and runs[s]['vals']]; B=[s for s in runs if s.startswith(b) and runs[s]['vals']]
    if not A or not B: print('SKIP',label); continue
    a1,b1=A[0],B[0]
    for step in sorted(set(runs[a1]['vals'])&set(runs[b1]['vals'])):
        compare(a1,b1,step,label)
