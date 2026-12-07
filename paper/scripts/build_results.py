#!/usr/bin/env python3
"""Build all paper tables/figures from the bundled, immutable 0.6B snapshot.

Usage: python scripts/build_results.py
No training code, GPU, credentials, network, or external experiment paths needed.
"""
from pathlib import Path
import hashlib
import json
import re
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import size_tables  # noqa: E402

DATA, FIG, TAB = ROOT/'data', ROOT/'figures', ROOT/'tables'
FROZEN = DATA/'frozen_1.7b'
PEAK_TFLOPS = 312.0  # configured A100 BF16 dense peak used by the fit's lower bound and HFU
# Any home/mount path in a bundled data file.
LEAK = re.compile(r'/(?:home|mnt|Users)/')
for d in (FIG, TAB):
    d.mkdir(exist_ok=True)


def check_no_server_paths():
    """No bundled data file (including the redacted frozen artifact) may carry server paths."""
    for p in sorted(DATA.glob('*.csv')) + sorted(DATA.glob('*.json')) + sorted(FROZEN.glob('*')):
        assert not LEAK.search(p.read_text()), f'server path in {p.name}'


check_no_server_paths()
manifest = json.loads((DATA/'manifest.json').read_text())
for name, digest in manifest['sha256'].items():
    assert hashlib.sha256((DATA/name).read_bytes()).hexdigest() == digest, name
frozen_manifest = json.loads((FROZEN/'manifest.json').read_text())
for name, digest in frozen_manifest['sha256'].items():
    assert hashlib.sha256((FROZEN/name).read_bytes()).hexdigest() == digest, name
r = pd.read_csv(DATA/'runs_06b.csv').set_index('run').copy()  # copy() consolidates the 231 columns
f = pd.read_csv(DATA/'fit_first50_06b.csv').set_index('run')
b = pd.read_csv(DATA/'idle_first50_06b.csv').set_index('run')
cv = pd.read_csv(DATA/'cross_validation.csv')
co = pd.read_csv(DATA/'coefficients.csv').set_index('group')
diag = json.loads((DATA/'fit_diagnostics.json').read_text())
equiv = json.loads((DATA/'val2k_equivalence.json').read_text())
assert len(r) == len(f) == len(b) == 81
assert r.index.is_unique and f.index.is_unique and b.index.is_unique
assert set(r.index) == set(f.index) == set(b.index)
assert r.done.eq(1).all() and r.steps.sum() == 5400
assert f.timing_condition.eq('shared_load').all()
assert f.used_steps_sha1.eq(b.loc[f.index, 'fit50_used_steps_sha1']).all()
assert b.idle_eligible.eq(1).all() and b.round_coverage_fit50.eq(1).all()
assert r.loc[r.category.eq('core'), 'math500_acc'].notna().sum() == 27
assert len(cv) == 63 and np.isclose(cv.ape.mean(), 0.03452862437426476)
is_len = r.variant.isin(['len1k', 'len4k'])
assert r.loc[~is_len, 'val_limit_tokens'].eq(2048).all(), 'non-length runs must validate at 2K online'
assert r.loc[is_len, 'val2k_step50'].notna().sum() == 18, 'all 18 length runs need the 2K re-validation'
assert np.isclose(r.loc[equiv['run'], 'val_acc_step50'], equiv['online_accuracy'])
f['seed'] = f.index.str.extract(r'-(s[123])$', expand=False).to_numpy()
f['discard_frac'] = 1 - f.acc_resp/f.att_resp
f['req_idle'] = b.loc[f.index, 'req_idle_fit50']
r['train_alloc_peak_gib'] = r[['fsdp_actor_peak_allocated_gb', 'fsdp_critic_peak_allocated_gb']].max(axis=1)
r['device_peak_gib'] = r.device_mem_peak_mib/1024
r['val50_2k'] = np.where(is_len, r.val2k_step50, r.val_acc_step50)
A, S = ['grpo', 'ppo', 'dapo'], ['sync', 'tail', 'sorted']
V = ['default', 'len1k', 'len4k', 'n4', 'n16', 'p64', 'p256']
SN = {'sync':'Sync', 'tail':'Tail', 'sorted':'Sorted'}
VN = ['Default', 'L=1K', 'L=4K', 'n=4', 'n=16', 'P=64', 'P=256']
COLORS = {'grpo':'#2878B5', 'ppo':'#D37228', 'dapo':'#439A71'}
MARKERS = {'sync':'o', 'tail':'s', 'sorted':'^'}
LINES = {'sync':'-', 'tail':'--', 'sorted':':'}
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9,
    'axes.spines.top':False, 'axes.spines.right':False,
    'pdf.fonttype':42, 'ps.fonttype':42, 'savefig.bbox':'tight'})


def ms(vals, scale=1, digits=1):
    x=np.asarray(vals, dtype=float)*scale
    assert np.isfinite(x).all()
    return f'${x.mean():.{digits}f} \\pm {x.std(ddof=1):.{digits}f}$' if len(x)>1 else f'${x.mean():.{digits}f}$'


def mp(vals, scale=1, digits=1):
    """'mean (SD)' as plain text, for footnotesize tables (no 8-pt math fonts in the offline TeX cache)."""
    x=np.asarray(vals, dtype=float)*scale
    assert np.isfinite(x).all() and len(x)>1
    return f'{x.mean():.{digits}f} ({x.std(ddof=1):.{digits}f})'


def tab(name, spec, head, rows, header_lines=None):
    lines=[r'\begin{tabular}{'+spec+'}', r'\toprule'] + (header_lines or []) + [head+r' \\', r'\midrule']
    lines += [x+r' \\' for x in rows]
    lines += [r'\bottomrule', r'\end{tabular}']
    (TAB/name).write_text('\n'.join(lines)+'\n')


def save(fig, name):
    # No creation date, so rebuilding identical data reproduces the PDFs.
    fig.savefig(FIG/(name+'.pdf'), metadata={'CreationDate': None})
    fig.savefig(FIG/(name+'.png'), dpi=180)
    plt.close(fig)


def pct(x, digits=1):
    return f'{100*x:.{digits}f}'


def signed(x, digits=1):
    """Explicit sign with a typographic minus (text font, safe in footnotesize tables)."""
    t = f'{x:+.{digits}f}'
    return '\\textminus{}' + t[1:] if t.startswith('-') else t


# ---------------------------------------------------------------- core tables
core=[]; quality=[]; memory=[]; systems=[]; aggregates=[]
for a in A:
    baseline=f[(f.algo==a)&(f.scheduler=='sync')&(f.variant=='default')].set_index('seed')
    for s in S:
        g=f[(f.algo==a)&(f.scheduler==s)&(f.variant=='default')].sort_values('seed')
        assert len(g)==3
        speed=np.array([baseline.loc[x.seed,'sec_per_step']/x.sec_per_step for _,x in g.iterrows()])
        core.append(' & '.join([a.upper(),SN[s],ms(g.sec_per_step),ms(speed,digits=3),ms(g.req_idle,100),ms(g.discard_frac,100)]))
        q=r.loc[g.index]
        quality.append(' & '.join([a.upper(),SN[s],ms(q.val_acc_step50,100),ms(q.val_acc_step100,100),ms(q.math500_acc,100),
                                   ms(q.gpu_h_total, digits=2),f'{q.gpu_h_failed.sum():.2f}',f'{q.gpu_h_math500.sum():.2f}']))
        critic=ms(q.fsdp_critic_peak_allocated_gb) if a=='ppo' else 'n/a'
        if a=='ppo':
            assert q.fsdp_critic_peak_reserved_gb.eq(q.fsdp_actor_peak_reserved_gb).all()
        assert q.kv_cache_tokens.nunique()==1 and q.kv_cache_gib.nunique()==1
        kv=f'{int(q.kv_cache_tokens.iloc[0]):,} / {q.kv_cache_gib.iloc[0]:.2f}'
        memory.append(' & '.join([a.upper(),SN[s],ms(q.fsdp_actor_peak_allocated_gb),critic,ms(q.fsdp_actor_peak_reserved_gb),ms(q.device_peak_gib),kv]))
        mfu_c=mp(q.mfu_critic,100) if a=='ppo' else 'n/a'
        systems.append(' & '.join([a.upper(),SN[s]]+[mp(q[k],100) for k in ('gpu_idle_frac_step','gpu_idle_frac_gen','gpu_idle_frac_train',
                                   'hfu_gen','hfu_train','hfu_step','mfu_actor')]+[mfu_c,mp(q.gen_throughput_tok_s,1e-3,2)]))
        aggregates.append(dict(algo=a,scheduler=s,step_s=g.sec_per_step.mean(),step_sd=g.sec_per_step.std(),
            speedup=speed.mean(),speedup_sd=speed.std(ddof=1),gen_s=g.gen_s.mean(),train_s=g.train_s.mean(),other_s=g.other_s.mean(),
            idle=g.req_idle.mean(),discard=g.discard_frac.mean(),val50=q.val_acc_step50.mean(),val100=q.val_acc_step100.mean(),
            math500=q.math500_acc.mean(),gpu_h_total=q.gpu_h_total.mean()))
tab('core_cost.tex','llrrrr',r'Algorithm & Schedule & Seconds/update & Speedup & Request idle (\%) & Discarded (\%)',core)
tab('core_quality.tex','llrrrrrr',r'Algorithm & Schedule & Val@50 (\%) & Val@100 (\%) & MATH-500 (\%) & Per run & Failed, sum & MATH-500, sum',quality,
    [r' & & & & & \multicolumn{3}{c}{Recorded GPU-hours} \\', r'\cmidrule(lr){6-8}'])
tab('memory.tex','llrrrrr',r'Algorithm & Schedule & Actor alloc. & Critic alloc. & Reserved peak & Device peak & KV cache (tokens / GiB)',memory)
tab('systems_metrics.tex','llrrrrrrrrr',r'Algorithm & Schedule & Step & Gen. & Train & Gen. & Train & Step & Actor & Critic & Gen. (k tok/s)',systems,
    [r' & & \multicolumn{3}{c}{GPU-utilization idle (\%)} & \multicolumn{3}{c}{HFU (\%)} & \multicolumn{2}{c}{verl MFU (\%)} & Throughput \\',
     r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}\cmidrule(lr){11-11}'])
c=pd.DataFrame(aggregates)
c.to_csv(DATA/'core_summary.csv',index=False)

# Token and overhead accounting. Whole-run per-update means over
# the 100 updates of each core run, except training time per accepted token (first-50 window).
assert r.loc[r.category.eq('core'), 'token_steps'].eq(100).all()
tokrows=[];tokfacts={}
for a in A:
    for s in S:
        g=f[(f.algo==a)&(f.scheduler==s)&(f.variant=='default')];q=r.loc[g.index]
        # Sync never defers a prompt, so its regenerated tokens and pending prompts are zero by definition.
        regen='0' if s=='sync' else f'{(q.regenerated_response_tokens_total/q.token_steps).mean()/1e3:,.0f}'
        pend='0' if s=='sync' else f'{q.pending_prompts_end.mean():.0f}'
        per_mtok=(g.train_s/(g.acc_resp+g.acc_prompt)*1e6).mean()
        tokrows.append(' & '.join([a.upper(),SN[s],f'{q.resp_len_mean.mean():.0f}',f'{q.tok_attempted_response_per_step.mean()/1e3:,.0f}',
                                   f'{q.tok_accepted_response_per_step.mean()/1e3:,.0f}',regen,f'{q.tok_surplus_response_per_step.mean()/1e3:.0f}',
                                   f'{q.fresh_prompts_per_step.mean():.0f}',pend,f'{per_mtok:.0f}',f'{60*q.gpu_h_val.mean():.1f}',f'{60*q.gpu_h_ckpt.mean():.1f}']))
        tokfacts[a+'|'+s]=dict(resp_len=float(q.resp_len_mean.mean()),att_k=float(q.tok_attempted_response_per_step.mean()/1e3),
                              acc_k=float(q.tok_accepted_response_per_step.mean()/1e3),surplus_k=float(q.tok_surplus_response_per_step.mean()/1e3),
                              fresh=float(q.fresh_prompts_per_step.mean()),train_s_per_mtok=float(per_mtok),
                              long_rounds_per_run=None if s=='sync' else float(q.sched_long_rounds_total.mean()))
tab('core_tokens.tex','llrrrrrrrrrr',r'Algorithm & Schedule & tokens & Attempted & Accepted & Regen. & Surplus & Fresh & Pending & s/M tok & Val. & Ckpt.',tokrows,
    [r' & & Length & \multicolumn{4}{c}{Response tokens/update (k)} & \multicolumn{2}{c}{Prompts} & Training & \multicolumn{2}{c}{GPU-min/run} \\',
     r'\cmidrule(lr){4-7}\cmidrule(lr){8-9}\cmidrule(lr){11-12}'])

# ------------------------------------------------- per-configuration 0.6B values
f['train_alloc_peak_gib']=r.loc[f.index,'train_alloc_peak_gib']
f['device_peak_gib']=r.loc[f.index,'device_peak_gib']
for k in ('val_acc_step50','val_acc_step100','math500_acc','val50_2k'):
    f[k]=r.loc[f.index,k]
cfg=[]
for a in A:
    for s in S:
        for v in V:
            g=f[(f.algo==a)&(f.scheduler==s)&(f.variant==v)].sort_values('seed' if v=='default' else 'variant')
            ref=f[(f.algo==a)&(f.scheduler=='sync')&(f.variant==v)]
            if v=='default':
                ref=ref.set_index('seed');ratio=np.array([ref.loc[x.seed,'sec_per_step']/x.sec_per_step for _,x in g.iterrows()])
            else:
                ratio=np.array([ref.sec_per_step.iloc[0]/g.sec_per_step.iloc[0]])
            row=dict(algo=a,scheduler=s,variant=v,n_runs=len(g))
            for out,col in [('sec_per_step','sec_per_step'),('gen_s','gen_s'),('train_s','train_s'),('other_s','other_s'),('req_idle','req_idle'),('discard','discard_frac'),('train_alloc_peak_gib','train_alloc_peak_gib'),
                            ('device_peak_gib','device_peak_gib'),('val50','val_acc_step50'),('val50_2k','val50_2k'),('val100','val_acc_step100'),('math500','math500_acc')]:
                x=g[col].astype(float)
                row[out]=x.mean() if x.notna().all() else np.nan
                row[out+'_sd']=x.std(ddof=1) if len(g)>1 and x.notna().all() else np.nan
            row['speedup']=ratio.mean();row['speedup_sd']=ratio.std(ddof=1) if len(ratio)>1 else np.nan
            cfg.append(row)
cfg=pd.DataFrame(cfg);assert len(cfg)==63
cfg.to_csv(DATA/'measured_06b_configs.csv',index=False,float_format='%.10g')

# ------------------------------------------------------------------- figures
fig,ax=plt.subplots(figsize=(7.1,2.65))
x=np.arange(9);bottom=np.zeros(9)
for k,label,color in [('gen_s','Generation + reward','#5386B9'),('train_s','Training / log-probability','#EDAD5D'),('other_s','Other / weight transfer','#A6ADB4')]:
    ax.bar(x,c[k],bottom=bottom,label=label,color=color,width=.72);bottom+=c[k].to_numpy()
ax.errorbar(x,c.step_s,yerr=c.step_sd,fmt='none',ecolor='#202020',capsize=3,lw=1)
ax.set_xticks(x,[a.upper()+'\n'+SN[s] for a in A for s in S]);ax.set_ylabel('Seconds per update')
ax.set_ylim(0,345);ax.legend(ncol=3,frameon=False,fontsize=8,loc='upper left');ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
save(fig,'phase_cost')

heat=[];heatrows=[]
for a in A:
    for s in ['tail','sorted']:
        vals=[]
        for v in V:
            z=f[(f.algo==a)&(f.variant==v)]
            if v=='default':
                sy=z[z.scheduler=='sync'].set_index('seed');ss=z[z.scheduler==s].set_index('seed')
                rat=(sy.sec_per_step/ss.sec_per_step).mean()
            else:
                rat=z[z.scheduler=='sync'].sec_per_step.iloc[0]/z[z.scheduler==s].sec_per_step.iloc[0]
            vals.append(rat);heatrows.append(dict(algo=a,scheduler=s,variant=v,speedup=rat,n=3 if v=='default' else 1))
        heat.append(vals)
heat=np.array(heat);pd.DataFrame(heatrows).to_csv(DATA/'scheduler_speedups.csv',index=False)
fig,ax=plt.subplots(figsize=(7.1,2.8))
im=ax.imshow(heat,cmap='RdYlGn',norm=TwoSlopeNorm(vmin=min(.65,float(heat.min())),vcenter=1,vmax=max(1.35,float(heat.max()))),aspect='auto')
ax.set_xticks(range(7),VN);ax.set_yticks(range(6),[a.upper()+' '+SN[s] for a in A for s in ['tail','sorted']])
for i in range(6):
    for j in range(7): ax.text(j,i,f'{heat[i,j]:.2f}',ha='center',va='center',fontsize=9)
fig.colorbar(im,ax=ax,pad=.02,label='Sync time / scheduler time (higher is faster)')
save(fig,'scheduler_speedups')

# Quality versus cost (left) and seed-mean validation with SD (right).
core_runs=r[r.category=='core']
overhead=(core_runs.gpu_h_failed>1)|(core_runs.gpu_h_math500>1)
fig,axs=plt.subplots(1,2,figsize=(7.1,3.0))
for a in A:
    for s in S:
        q=core_runs[(core_runs.algo==a)&(core_runs.scheduler==s)]
        for flag in (False,True):
            z=q[overhead.loc[q.index]==flag]
            if len(z):
                axs[0].scatter(z.gpu_h_total,100*z.math500_acc,marker=MARKERS[s],s=28,alpha=.9,
                               facecolors='none' if flag else COLORS[a],edgecolors=COLORS[a],linewidths=1.1)
axs[0].set_xlabel('Recorded total GPU-hours / core run');axs[0].set_ylabel('Final MATH-500 accuracy (%)')
axs[0].legend(handles=[Line2D([],[],ls='none',marker='o',color=COLORS[a],label=a.upper()) for a in A]
              +[Line2D([],[],ls='none',marker='o',mfc='none',color='gray',label='>1 GPU-h failed/eval')],frameon=False,fontsize=8,
              loc='lower left',bbox_to_anchor=(0,1.0),ncol=4,handletextpad=.2,columnspacing=.8,borderaxespad=.2)
axs[0].grid(alpha=.18)
offsets={(a,s):(i-4)*1.1 for i,(a,s) in enumerate([(a,s) for a in A for s in S])}
lo,hi=100,0
for a in A:
    for s in S:
        q=core_runs[(core_runs.algo==a)&(core_runs.scheduler==s)]
        m=[100*q[k].mean() for k in ('val_acc_step50','val_acc_step100')];sd=[100*q[k].std(ddof=1) for k in ('val_acc_step50','val_acc_step100')]
        xs=[50+offsets[a,s],100+offsets[a,s]]
        axs[1].errorbar(xs,m,yerr=sd,color=COLORS[a],ls=LINES[s],marker=MARKERS[s],ms=4.5,lw=1.1,capsize=2,elinewidth=.8)
        lo=min(lo,min(np.subtract(m,sd)));hi=max(hi,max(np.add(m,sd)))
base=100*r.val_acc_step0.iloc[0];assert r.val_acc_step0.nunique()==1
axs[1].set_xlim(38,112);axs[1].set_ylim(np.floor(lo)-1,np.ceil(hi)+1.5)
axs[1].set_xticks([50,100]);axs[1].set_xlabel('Training update');axs[1].set_ylabel('Validation accuracy (%)');axs[1].grid(alpha=.18)
axs[1].text(39,np.ceil(hi)+1.0,f'Update 0 (all runs): {base:.1f}%',fontsize=8,va='center',color='#404040')
axs[1].legend(handles=[Line2D([],[],color='gray',ls=LINES[s],marker=MARKERS[s],ms=4.5,label=SN[s]) for s in S],
              frameon=False,fontsize=8,loc='lower center',ncol=3)
fig.tight_layout(w_pad=2)
save(fig,'quality_cost')

fig,axs=plt.subplots(1,2,figsize=(7.1,2.65))
for a in A:
    z=cv[cv.group.str.startswith(a+'|')]
    axs[0].scatter(z.measured,z.predicted,c=COLORS[a],label=a.upper(),s=23,alpha=.85)
lim=max(cv.measured.max(),cv.predicted.max())*1.06
axs[0].plot([0,lim],[0,lim],color='gray',ls='--',lw=1);axs[0].set_xlim(0,lim);axs[0].set_ylim(0,lim)
axs[0].set_xlabel('Measured seconds / update');axs[0].set_ylabel('LOO predicted seconds / update');axs[0].legend(frameon=False,fontsize=8);axs[0].grid(alpha=.18)
groups=[a+'|'+s for a in A for s in S]
z=[cv[cv.group==g].ape.mean()*100 for g in groups]
axs[1].barh(range(9),z,color=[COLORS[a] for a in A for s in S]);axs[1].set_yticks(range(9),[f'{a.upper()} {SN[s]}' for a in A for s in S],fontsize=8)
axs[1].invert_yaxis();axs[1].set_xlabel('Mean absolute percentage error (%)');axs[1].set_xlim(0,6.2)
for i,v in enumerate(z):axs[1].text(v+.08,i,f'{v:.2f}',va='center',fontsize=8)
fig.tight_layout(w_pad=2);save(fig,'loo_fit')

fig,axs=plt.subplots(1,2,figsize=(7.1,2.6))
for j,(k,label) in enumerate([('idle','Request idle (%)'),('discard','Discarded response tokens (%)')]):
    for i,s in enumerate(S):
        vals=[c[(c.algo==a)&(c.scheduler==s)][k].iloc[0]*100 for a in A]
        axs[j].bar(np.arange(3)+(i-1)*.24,vals,width=.23,label=SN[s],color=['#607D9F','#DC9B62','#65A68B'][i])
    axs[j].set_xticks(range(3),[a.upper() for a in A]);axs[j].set_ylabel(label);axs[j].set_ylim(0,85 if j else 65);axs[j].grid(axis='y',alpha=.18);axs[j].set_axisbelow(True)
axs[0].legend(ncol=3,frameon=False,fontsize=8,loc='upper left');fig.tight_layout(w_pad=2);save(fig,'idle_work')

# ------------------------------------------------------- held-out validation
cvrows=[]
for a in A:
    for s in S:
        z=cv[cv.group==(a+'|'+s)]
        cvrows.append(f'{a.upper()} & {SN[s]} & {len(z)} & {100*z.ape.mean():.2f} & {100*z.ape.max():.2f}')
cvrows.append(f'All & -- & {len(cv)} & {100*cv.ape.mean():.2f} & {100*cv.ape.max():.2f}')
tab('cross_validation.tex','llrrr',r'Algorithm & Schedule & Cells & MAPE (\%) & Max. APE (\%)',cvrows)

# --------------------------------------------- coefficients and fitted functions
fdoc=json.loads((FROZEN/frozen_manifest['prediction_file']).read_text())
DIMS=fdoc['dims']['0.6b'];PN={k:tuple(v) for k,v in fdoc['options']['variant_pn'].items()}
W_OTHER=2*DIMS['N_total']
assert f.W_other.eq(W_OTHER).all()
assert np.isclose(fdoc['options']['alpha_floor_flop_phases'],1/(PEAK_TFLOPS*1e12))
assert not co.bound_active.any()
coefrows=[];eqs=[];eff=[]
for a in A:
    for s in S:
        g=a+'|'+s;ag,at,ao=(co.loc[g+'|'+ph,'alpha'] for ph in ('gen','train','other'))
        tg,tt=1/(ag*1e12),1/(at*1e12)
        eff.append(dict(group=g,gen_tflops=tg,train_tflops=tt,other_s=ao*W_OTHER))
        coefrows.append(' & '.join([a.upper(),SN[s],f'{ag*1e12:.4f}',f'{tg:.1f} ({100*tg/PEAK_TFLOPS:.1f})',f'{at*1e12:.4f}',
                                   f'{tt:.1f} ({100*tt/PEAK_TFLOPS:.1f})',f'{ao*1e9:.3f}',f'{ao*W_OTHER:.2f}',
                                   signed(co.loc[g+"|gen","ols_beta"]),signed(co.loc[g+"|train","ols_beta"])]))
        eqs.append(f'\\hat t_{{\\mathrm{{{a.upper()}}},\\,\\mathrm{{{SN[s]}}}}} &= {ag*1e12:.4f}\\,W_g + {at*1e12:.4f}\\,W_t + {ao*1e9:.3f}\\,W_o')
tab('coefficients.tex','llrrrrrrrr',r'Algorithm & Schedule & s/TFLOP & TFLOP/s (\% peak) & s/TFLOP & TFLOP/s (\% peak) & s/GB & s/update & Gen. & Train',coefrows,
    [r' & & \multicolumn{2}{c}{Generation + reward} & \multicolumn{2}{c}{Training} & \multicolumn{2}{c}{Other} & \multicolumn{2}{c}{OLS intercept (s)} \\',
     r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}'])
lines=[r'\begin{align*}']+[e+(r',\\' if i<len(eqs)-1 else '.') for i,e in enumerate(eqs)]+[r'\end{align*}']
(TAB/'fitted_functions.tex').write_text('\n'.join(lines)+'\n')
eff=pd.DataFrame(eff)


def step_work(x):
    """Architecture-derived generation/training FLOPs (Appendix A), as in the frozen fit."""
    P,n=PN[x.variant];L,da,Na=DIMS['L'],DIMS['d_att'],DIMS['N_actor']
    lp=x.accepted_prompt_tokens/(P*n);q=x.attempted_prompt_tokens/lp;lr=x.attempted_response_tokens/q;qu=x.attempted_prompt_unique_tokens/lp
    wg=2*Na*(x.attempted_prompt_unique_tokens+x.attempted_response_tokens)+2*da*L*qu*lp*lp+4*da*L*q*(lp*lr+lr*lr/2)
    B=P*n;ell=lp+x.accepted_response_tokens/B;T=x.accepted_prompt_tokens+x.accepted_response_tokens
    wt=5*(2*Na*T+2*da*L*B*ell*ell)
    if x.algo=='ppo':
        wt+=5*(2*DIMS['N_critic']*T+2*da*L*B*ell*ell)
    return wg,wt


def predict(x):
    g=x.algo+'|'+x.scheduler
    return co.loc[g+'|gen','alpha']*x.W_g+co.loc[g+'|train','alpha']*x.W_t+co.loc[g+'|other','alpha']*W_OTHER


# In-sample residuals of the 81 originals: eps = t - alpha W (beta = 0).
f['t_hat']=[co.loc[x.algo+'|'+x.scheduler+'|gen','alpha']*x.W_gen+co.loc[x.algo+'|'+x.scheduler+'|train','alpha']*x.W_train
            +co.loc[x.algo+'|'+x.scheduler+'|other','alpha']*x.W_other for _,x in f.iterrows()]
f['resid']=f.sec_per_step-f.t_hat;f['rel_resid']=f.sec_per_step/f.t_hat-1
la=diag['load_error_diagnostics']['all']
assert np.isclose(f.resid.mean(),la['mean_residual_s']) and np.isclose(f.resid.abs().mean(),la['mae_s']) and np.isclose(np.sqrt((f.resid**2).mean()),la['rmse_s'])

# ------------------------------------------------ same-seed re-timing (Sec. 5)
fit_table=next(n for n in frozen_manifest['sha256'] if n.endswith('_fit_table.csv'))
ft=pd.read_csv(FROZEN/fit_table)
assert ft.run.str.startswith('0.6b-').all(), 'the frozen 0.6B fit table holds no target-size rows'
ft['variant']=ft.variant.fillna('default').replace({'s1':'default','s2':'default','s3':'default'})
W=ft.apply(lambda x:pd.Series(step_work(x),index=['W_g','W_t']),axis=1);ft=pd.concat([ft,W],axis=1)
ft['t_hat']=ft.apply(predict,axis=1)
orig=ft[~ft.run.str.contains('-rerun')].set_index('run')
assert set(orig.index)==set(f.index)
assert np.allclose(orig.loc[f.index,'sec_per_step'],f.sec_per_step) and orig.loc[f.index,'used_steps_sha1'].eq(f.used_steps_sha1).all()
assert np.allclose(orig.loc[f.index,'W_g'],f.W_gen,rtol=1e-9) and np.allclose(orig.loc[f.index,'W_t'],f.W_train,rtol=1e-9)
rer=ft[ft.run.str.contains('-rerun')].copy();rer['original']=rer.run.str.replace(r'-rerun\d+$','',regex=True)
rt=[]
for _,x in rer.iterrows():
    y=orig.loc[x.original]
    rt.append(dict(rerun=x.run,original=x.original,algo=x.algo,scheduler=x.scheduler,steps_orig=int(y.n_steps_used),steps_rerun=int(x.n_steps_used),
        sec_orig=y.sec_per_step,sec_rerun=x.sec_per_step,d_att_resp=x.attempted_response_tokens/y.attempted_response_tokens-1,
        d_time=x.sec_per_step/y.sec_per_step-1,d_work_pred=x.t_hat/y.t_hat-1,d_norm=(x.sec_per_step/x.t_hat)/(y.sec_per_step/y.t_hat)-1,
        conc_orig=y.our_concurrency_mean,conc_rerun=x.our_concurrency_mean,foreign_flag_orig=int(r.loc[x.original,'foreign_gpu_process'])))
rt=pd.DataFrame(rt);rt['_a']=rt.algo.map(A.index);rt['_s']=rt.scheduler.map(S.index)
rt=rt.sort_values(['_a','_s','rerun']).drop(columns=['_a','_s']).reset_index(drop=True)
rt.to_csv(DATA/'retiming_06b.csv',index=False,float_format='%.10g')


def run_label(run):
    """'0.6b-ppo-sync-n4' -> 'PPO Sync n=4' (same SN/VN maps as every other table)."""
    _, a, s, v = run.split('-')[:4]
    return size_tables.label_run(a, s, v)


def stats(v):
    v=np.asarray(v,dtype=float)
    return dict(min=v.min(),max=v.max(),mean=v.mean(),mean_abs=np.abs(v).mean(),rms=np.sqrt((v**2).mean()))


rstats={k:stats(rt[k]) for k in ('d_att_resp','d_time','d_work_pred','d_norm')}
insample=stats(f.rel_resid)
rows=[]
for k,label in [('d_att_resp','Attempted response tokens, $\\Delta R_{\\mathrm{att}}$'),('d_time','Measured time, $\\Delta t$'),
                ('d_work_pred','Work-predicted time, $\\Delta\\hat t$'),('d_norm','Work-normalized time, $\\Delta(t/\\hat t)$')]:
    z=rstats[k];rows.append(f'{label} & {signed(100*z["min"],2)} & {signed(100*z["max"],2)} & {signed(100*z["mean"],2)} & {100*z["mean_abs"]:.2f} & {100*z["rms"]:.2f}')
rows.append(r'\midrule In-sample $t/\hat t-1$, 81 originals & '+f'{signed(100*insample["min"],2)} & {signed(100*insample["max"],2)} & {signed(100*insample["mean"],2)} & {100*insample["mean_abs"]:.2f} & {100*insample["rms"]:.2f}')
rows.append(f'Held-out APE, 63 cells (Table~\\ref{{tab:cv}}) & & {100*cv.ape.max():.2f} & & {100*cv.ape.mean():.2f} & ')
tab('retiming_summary.tex','lrrrrr',r'Quantity (rerun vs.\ original, \%) & Min & Max & Mean & Mean $|\cdot|$ & RMS',rows)
lines=[r'{\footnotesize',r'\begin{longtable}{llrrrrrrrr}',
       r'\caption{All 21 same-seed re-timing pairs (0.6B, updates 1--50, same selection rules). Change columns are rerun/original $-1$ in percent: attempted response tokens, measured time $t$, time $\hat t$ predicted by the fitted functions from each run\textquotesingle s own work, and the work-normalized ratio $t/\hat t$. Concurrency is the mean number of our jobs on the node. *Original carries a foreign-process flag.}\label{tab:retiming}\\',
       r'\toprule & & \multicolumn{2}{c}{Seconds/update} & \multicolumn{4}{c}{Change (\%)} & \multicolumn{2}{c}{Concurrency} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-8}\cmidrule(lr){9-10}',
       r'Configuration & Rerun & Orig. & Rerun & Tokens & Time & Predicted & Normalized & Orig. & Rerun \\ \midrule\endfirsthead',
       r'\toprule Configuration & Rerun & Orig. & Rerun & Tokens & Time & Predicted & Normalized & Orig. & Rerun \\ \midrule\endhead',r'\bottomrule\endfoot']
for _,x in rt.iterrows():
    name=run_label(x.original)+('*' if x.foreign_flag_orig else '')
    lines.append(f'{name} & {x.rerun.rsplit("-",1)[1]} & {x.sec_orig:.1f} & {x.sec_rerun:.1f} & {signed(100*x.d_att_resp)} & {signed(100*x.d_time)} & {signed(100*x.d_work_pred)} & {signed(100*x.d_norm)} & {x.conc_orig:.1f} & {x.conc_rerun:.1f}'+r' \\')
lines+=[r'\end{longtable}}'];(TAB/'retiming.tex').write_text('\n'.join(lines)+'\n')
fig,ax=plt.subplots(figsize=(7.1,4.3))
yy=np.arange(len(rt))
for k,label,color,mk,z,hollow in [('d_work_pred','Work-predicted $\\Delta\\hat t$','#5386B9','s',3,True),('d_time','Measured time $\\Delta t$','#202020','o',4,False),
                                  ('d_norm','Work-normalized $\\Delta(t/\\hat t)$','#D37228','D',3,False)]:
    ax.scatter(100*rt[k],yy,label=label,marker=mk,s=34 if hollow else 16,zorder=z,linewidths=1.1,
               facecolors='none' if hollow else color,edgecolors=color)
for i,(_,x) in enumerate(rt.iterrows()):
    ax.plot([100*x.d_time,100*x.d_work_pred],[i,i],color='#B0B0B0',lw=.8,zorder=1)
ax.axvline(0,color='gray',lw=.8);ax.axvspan(-100*cv.ape.mean(),100*cv.ape.mean(),color='#EDAD5D',alpha=.15,lw=0,label='$\\pm$ held-out MAPE (3.45%)')
ax.set_yticks(yy,[run_label(x.original)+' '+x.rerun.rsplit('-',1)[1].replace('rerun','r') for _,x in rt.iterrows()],fontsize=8);ax.invert_yaxis()
ax.set_xlabel('Rerun vs. original (%)');ax.grid(axis='x',alpha=.18);ax.legend(frameon=False,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.0),ncol=4)
save(fig,'retiming')

# ------------------------------------------------------------- sweep quality
sq=[]
for a in A:
    for s in S:
        cells=[a.upper(),SN[s]]
        d=r[(r.algo==a)&(r.scheduler==s)&(r.category=='core')]
        cells.append(f'{pct(r.loc[f"0.6b-{a}-{s}-s1","val_acc_step50"])} [{pct(d.val_acc_step50.min())}, {pct(d.val_acc_step50.max())}]')
        for v in V[1:]:
            q=r.loc[f'0.6b-{a}-{s}-{v}']
            cells.append(f'{pct(q.val2k_step50)} ({pct(q.val_acc_step50)})' if v in ('len1k','len4k') else pct(q.val_acc_step50))
        sq.append(' & '.join(cells))
tab('sweep_quality.tex','lllllllll',r'Algorithm & Schedule & Default & L=1K & L=4K & n=4 & n=16 & P=64 & P=256',sq)

# ------------------------------------------------------------- all formal runs
head=r'\toprule Algorithm & Schedule & Variant & Steps & s/update & Att.\ ktok & Fresh & GPU-h & Val@50, 2K & Val@50, own & MATH-500 \\ \midrule'
lines=[r'{\setlength{\tabcolsep}{4pt}',r'\begin{longtable}{lllrrrrrrrr}',r'\caption{All 81 completed formal runs; accuracies in percent. Steps are valid first-50 steps; seconds per update and attempted response tokens per update (thousands) use the matched first-50 window. Fresh is new prompts drawn per update (whole run); GPU-h is recorded total GPU-hours, including evaluation, checkpointing, and failed attempts, so quality can be read against realized cost. Val@50, 2K is greedy validation at update 50 with a 2,048-token decoding budget: online for all runs trained at the 2K limit and an offline re-validation of the update-50 checkpoint for the 18 response-limit runs, whose online value at their own limit is shown separately. MATH-500 is evaluated only for core runs at update 100. Core seeds are separate rows; sweeps use seed 1.}\label{tab:allruns}\\',
       head+r'\endfirsthead',head+r'\endhead',r'\bottomrule\endfoot']
for a in A:
    for s in S:
        for v in ['s1','s2','s3','len1k','len4k','n4','n16','p64','p256']:
            name=f'0.6b-{a}-{s}-{v}';q=r.loc[name];z=f.loc[name]
            math=f'{100*q.math500_acc:.1f}' if pd.notna(q.math500_acc) else 'n/a'
            own=f'{100*q.val_acc_step50:.1f}' if v in ('len1k','len4k') else ''
            lines.append(f'{a.upper()} & {SN[s]} & {size_tables.VN[v]} & {int(z.n_steps_used)} & {z.sec_per_step:.1f} & {z.att_resp/1e3:,.0f} & {q.fresh_prompts_per_step:.0f} & {q.gpu_h_total:.2f} & {100*q.val50_2k:.1f} & {own} & {math}'+r' \\')
lines.append(r'\end{longtable}}');(TAB/'all_runs.tex').write_text('\n'.join(lines)+'\n')

# --------------------------------------------------------------- facts / sizes
lr=r[is_len]
facts={'formal_runs':len(r),'updates':int(r.steps.sum()),'fitting_steps':int(f.n_steps_used.sum()),
    'total_gpu_h':float(r.gpu_h_total.sum()),'failed_attempts':int(r.failed_attempts.sum()),'failed_gpu_h':float(r.gpu_h_failed.sum()),
    'foreign_process_flag_runs':r.index[r.foreign_gpu_process.eq(1)].tolist(),
    'core_gpu_h_failed_gt1':{k:float(v) for k,v in core_runs.gpu_h_failed[core_runs.gpu_h_failed>1].items()},
    'core_gpu_h_math500_gt1':{k:float(v) for k,v in core_runs.gpu_h_math500[core_runs.gpu_h_math500>1].items()},
    'math500_wall_s_other_core_range':[float(core_runs.math500_wall_s[core_runs.gpu_h_math500<=1].min()),float(core_runs.math500_wall_s[core_runs.gpu_h_math500<=1].max())],
    'loo_mape_pct':float(cv.ape.mean()*100),'loo_max_pct':float(cv.ape.max()*100),
    'scheduler_speedup_range':[float(heat.min()),float(heat.max())],
    'insample_residual_s':{'mean':float(f.resid.mean()),'mae':float(f.resid.abs().mean()),'rmse':float(np.sqrt((f.resid**2).mean()))},
    'insample_rel_residual_pct':{k:float(100*v) for k,v in insample.items()},
    'effective_tflops':{'gen':[float(eff.gen_tflops.min()),float(eff.gen_tflops.max())],'train':[float(eff.train_tflops.min()),float(eff.train_tflops.max())]},
    'other_s_at_06b':[float(eff.other_s.min()),float(eff.other_s.max())],
    'ols_intercept_s':[float(co.ols_beta.min()),float(co.ols_beta.max())],
    'retiming_pairs':len(rt),'retiming_originals':int(rt.original.nunique()),
    'retiming_pct':{k:{m:float(100*v) for m,v in z.items()} for k,z in rstats.items()},
    'val2k':{v:{'own_cap_mean_pct':float(100*lr[lr.variant==v].val_acc_step50.mean()),'2k_mean_pct':float(100*lr[lr.variant==v].val2k_step50.mean()),
                'shift_pts':[float(100*(lr[lr.variant==v].val2k_step50-lr[lr.variant==v].val_acc_step50).min()),float(100*(lr[lr.variant==v].val2k_step50-lr[lr.variant==v].val_acc_step50).max())]}
             for v in ('len1k','len4k')},
    'systems_core_mean_pct':{k:[float(100*core_runs.groupby(['algo','scheduler'])[k].mean().min()),float(100*core_runs.groupby(['algo','scheduler'])[k].mean().max())]
                             for k in ('gpu_idle_frac_step','gpu_idle_frac_gen','gpu_idle_frac_train','hfu_gen','hfu_train','hfu_step','mfu_actor','mfu_critic')},
    'core_tokens':tokfacts,
    'max_gen_batch_equiv':{'value':float(r.gen_batch_equiv_max.max()),'runs':r.index[r.gen_batch_equiv_max.eq(r.gen_batch_equiv_max.max())].tolist(),'cap':6},
    'gpu_h_val_ckpt_total':{'val':float(r.gpu_h_val.sum()),'ckpt':float(r.gpu_h_ckpt.sum())},
    'gen_throughput_tok_s':[float(core_runs.groupby(['algo','scheduler']).gen_throughput_tok_s.mean().min()),float(core_runs.groupby(['algo','scheduler']).gen_throughput_tok_s.mean().max())]}
(DATA/'paper_facts.json').write_text(json.dumps(facts,indent=2)+'\n')
size_tables.build(ROOT)
size_tables.build_static(ROOT)
check_no_server_paths()
print(json.dumps(facts,indent=2))
