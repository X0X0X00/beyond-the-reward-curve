"""Third-party reconciliation. Frozen tolerances are applied to unrounded values."""
import json, math, sys, hashlib
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
def equal(a,b,eps):
 if isinstance(a,bool) or isinstance(b,bool):return type(a)==type(b) and a==b
 if isinstance(a,(float,int)) and isinstance(b,(float,int)):
  return math.isfinite(a) and math.isfinite(b) and abs(a-b)<=1e-10+eps*max(abs(a),abs(b))
 return type(a)==type(b) and a==b
def leaves(x,key=''):
 if isinstance(x,list):x={str(i):v for i,v in enumerate(x)}
 if isinstance(x,dict):
  for k,v in x.items():yield from leaves(v,key+'/'+k)
 else:yield key,x
def diff(x,y,eps):
 a=dict(leaves(x));b=dict(leaves(y))
 bad={k:[a.get(k,'absent'),b.get(k,'absent')] for k in sorted(a.keys()|b.keys()) if k not in a or k not in b or not equal(a[k],b[k],eps)}
 return dict(fields=len(a.keys()|b.keys()),mismatches=len(bad),details=bad)
section=['primary','secondary','sensitivities_not_frozen','spread_by_u','spread_lnL50','trend','partial_slope_vii','frozen_reading','not_frozen_drop_wave4','table_reruns']
def reruns(x):
 out={k:x[k] for k in section}
 out['partial_slope_vii']=dict(out['partial_slope_vii'])
 out['partial_slope_vii'].pop('anova_check_max_rel',None)
 out['table_reruns']=sorted(out['table_reruns'],key=lambda z:z['stamp'])
 return out
def reconcile(mode,root='output'):
 a,b=[read(f'{root}/{i}/{mode}.json')for i in 'AB']
 if mode=='history':
  f=Path('reference/results.json')
  assert hashlib.sha256(f.read_bytes()).hexdigest()=='45dc9763a8f2bfae545a48ba4dd3980eabe8d90e1fcfc4e1decb7f31977d3092'
  c=read(f);a,b=map(reruns,[a,b])
  reuse=read(f'{root}/C/results.json')
  fn=lambda x:{k:v for k,v in x.items()if k not in ('generated_utc','code_sha256')}
  result={'C_replay':diff(fn(c),fn(reuse),5e-7),'A-C':diff(reruns(c),a,5e-7),'B-C':diff(reruns(c),b,5e-7)}
 else:result={}
 result['A-B']=diff(a,b,1e-6)
 Path(f'{root}/comparison_{mode}.json').write_text(json.dumps(result,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
 for key,det in result.items():
  print(mode,key,det['fields'],det['mismatches'],list(det['details'])[:12])
 if any(q['mismatches'] for q in result.values()):sys.exit(1)
if __name__=='__main__':reconcile(*sys.argv[1:])
