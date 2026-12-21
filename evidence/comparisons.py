"""Additional analyses of existing scores. Called from plots.py in evidence/."""
from pathlib import Path
from itertools import combinations
import numpy as np, pandas as pd, scipy.stats as st
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
navy='#171717'; teal='#353535'; gold='#A5233B'; gray='#696969'; light='#E7E7E7'
def analyse(v,z,t,w,entries,table,name,finish):
    vals=z.reset_index().pivot(index='target',columns='model',values='auc_paired')
    parents=z.reset_index().groupby('target').parent.first()
    assert vals.shape==(75,28) and vals.notna().all().all()
    x=vals.groupby(parents).mean()
    pd.testing.assert_frame_equal(x,v)
    x=x.round(12)
    n,k=x.shape
    ranks=x.rank(axis=1,ascending=False,method='average')
    ranks.to_csv('parent_ranks.csv')
    means=ranks.mean().sort_values()
    assert n==39 and k==28 and np.allclose(ranks.sum(axis=1),406)
    q=st.studentized_range.ppf(.95,k,np.inf)/np.sqrt(2)
    cd=q*np.sqrt(k*(k+1)/(6*n))
    fr=st.friedmanchisquare(*x.to_numpy().T)
    assert fr.pvalue<.05
    # Check the tie correction and calibrate the range under joint exchangeability.
    R=ranks.to_numpy()-(k+1)/2
    obs=(k-1)*(R.sum(0)**2).sum()/(R**2).sum()
    assert abs(obs-fr.statistic)<1e-10
    rng=np.random.default_rng(42)
    sums=np.concatenate([rng.permuted(np.broadcast_to(R,(500,n,k)),axis=2).sum(1) for _ in range(100)])
    perm_span=np.ptp(sums,axis=1)/n
    perm_stat=(k-1)*(sums**2).sum(1)/(R**2).sum()
    emp=np.quantile(perm_span,.95,method='higher')
    rows=[]
    for a,b in combinations(means.index,2):
        diff=means[b]-means[a]
        rows.append([a,b,means[a],means[b],diff,cd,diff>cd,emp,diff>emp,(1+np.sum(np.ptp(sums,axis=1)>=round(2*n*diff)/2))/(1+len(sums))])
    contrasts=pd.DataFrame(rows,columns=['lower_rank','higher_rank','mean_a','mean_b','distance','CD','exceeds_CD','perm95','exceeds_perm95','global_range_tail'])
    contrasts.to_csv('cd_pairs.csv',index=False)
    print('FR',fr,'CD',cd,'rank permutation',emp,'p',(1+sum(perm_stat>=obs))/50001)
    print(contrasts[contrasts.exceeds_CD|contrasts.exceeds_perm95].to_string(index=False))
    print('distinct',ranks.nunique(axis=1).median())
    # All maximal contiguous groups on the ordered rank scale.
    groups=[]
    for i,a in enumerate(means):
        j=np.where(means.values-a<=cd)[0][-1]
        if not groups or groups[-1][1]<j:groups.append((i,j))
    assert all((abs(means.iloc[i]-means.iloc[j])<=cd)==any(lo<=i<=j<=hi for lo,hi in groups) for i,j in combinations(range(k),2))
    print('groups',groups)
    # Distance ruler and mean ranks with two numeric gutters.
    fig=plt.figure(figsize=(7.08,4.40))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1),ylim=(0,1)); ax.axis('off')
    def X(r):return .265+.47*(r-11)/8
    def line(xs,ys,col=gray,lw=.7,**kw):ax.plot(xs,ys,color=col,lw=lw,solid_capstyle='butt',**kw)
    def txt(x,y,s,ha='center',size=9,col=navy,weight='normal'):
        ax.text(x,y,s,va='center',ha=ha,fontsize=size,color=col,fontweight=weight)
    line([X(11),X(11+cd)],[.925,.925],gold,1.5)
    for r in [11,11+cd]:line([X(r),X(r)],[.912,.938],gold,1.5)
    txt((X(11)+X(11+cd))/2,.965,f'Critical difference = {cd:.2f}',size=10,col=gold,weight='bold')
    line([X(11),X(19)],[.835,.835],navy,1.1)
    for i in np.arange(11,19.1,.5):
        line([X(i)]*2,[.835,.858 if i%1==0 else .847],navy,1)
        if i%1==0:txt(X(i),.883,str(int(i)),size=9)
    txt(.01,.873,'Better mean rank',ha='left',size=10,weight='bold')
    txt(.99,.873,'Worse mean rank',ha='right',size=10,weight='bold')
    for j in range(14):
        y=.662-.048*j
        if j%2==0:
            for a in [0,.755]:ax.add_patch(Rectangle((a,y-.023),.245,.046,color='#F4F4F4',lw=0))
        for left,idx in [(True,j),(False,27-j)]:
            key=means.index[idx];r=means.iloc[idx];c=gold if idx in [0,1] else navy
            end=.249 if left else .751
            line([X(r),X(r),end],[.835,y,y],'#868686',.54,zorder=1)
            txt(.009 if left else .991,y,name(key),'left' if left else 'right',8.50,c,'bold' if idx in [0,1] else 'normal')
            txt(.238 if left else .762,y,f'{r:.2f}','right' if left else 'left',8.8,c,'bold')
    for j,(a,b) in enumerate(groups):
        y=.803-.038*j
        for color,lw in [('white',5),(teal,2.9)]:
            line([X(means.iloc[a]),X(means.iloc[b])],[y,y],color,lw,zorder=3)
    finish(fig,'cd')
    # Recompute scores under different denominators. Bootstrap parents as blocks.
    counts=t.groupby(t.family+'/'+t.project).size().reindex(vals.index)
    assert counts.sum()==15428 and counts.min()>0
    pair=vals[['HDP_Random_LR','TargetOnly_MeanRank']]
    assert np.allclose(pair.mul(2*counts,axis=0),pair.mul(2*counts,axis=0).round(),rtol=0,atol=1e-8)
    ids=np.random.default_rng(42).integers(n,size=(50000,n))
    rows=[];records=[]
    for label,weights in [('Parent',1/parents.map(parents.value_counts())),('Release',counts*0+1),('Pair',counts)]:
        weighted=pair.mul(weights,axis=0).groupby(parents).sum()
        denom=weights.groupby(parents).sum()
        a,b=weighted.sum()/denom.sum()
        deltas=weighted.iloc[:,0]-weighted.iloc[:,1]
        bs=deltas.values[ids].sum(1)/denom.values[ids].sum(1)
        lo,hi=np.quantile(bs,[.025,.975])
        print(label,'weights',a,b,a-b,lo,hi,'max weight',denom.idxmax(),denom.max()/denom.sum())
        rows.append([label,a,b,f'{100*(a-b):+.2f}',f'[{100*lo:+.2f}, {100*hi:+.2f}]'])
        records.append([label,a,b,a-b,lo,hi])
    pd.DataFrame(records,columns=['unit','LR','target','delta','lower','upper']).to_csv('weighting.csv',index=False)
    table('weighting','Random LR versus target mean rank on the same matches.',r'Unit & Random LR & Target & Gap & 95\% CI',rows,r'Each unit receives equal weight. Gaps and paired parent bootstrap limits are in percentage points. A positive gap favors Random LR.')
    compact('weighting')
    prop=parents.eq('PROMISE/prop')
    net=(pair.iloc[:,0]-pair.iloc[:,1])*counts
    assert counts[prop].sum()==8464 and np.isclose(net[prop].sum(),-35) and np.isclose(net[~prop].sum(),17)
    # Absolute history gap groups. All methods keep the original batch and missing rules.
    gap=(w.cb-w.cc).abs()
    assert gap.notna().all() and np.allclose(gap,gap.round())
    bins=pd.cut(gap,[-1,0,1,3,np.inf],labels=['0','1','2–3','4+'])
    groups=list(bins.cat.categories)
    tab=[];ledger=[]
    for lab in groups:
        mask=bins==lab
        f=mask.copy();f.iloc[80:]=False
        g=mask&~f
        def avg(m):return w['hist'][m].mean()
        both=mask&(w.cb>0)&(w.cc>0)
        tab.append([lab,str(sum(f)),avg(f),str(sum(g)),avg(g),str(sum(mask)),avg(mask),str(sum(both)),avg(both)])
        for judge in ['Flash','Astra','Opus']:
            gain=entries[judge+' + history']-w['hist']
            ledger.append([lab,judge,sum(mask),w.repo[mask].nunique(),avg(mask),entries[judge][mask].mean(),sum(gain[mask]),sum(gain[f]),sum(gain[g]),sum(gain[both])])
    dat=pd.DataFrame(ledger,columns=['gap','judge','pairs','repos','history','alone','net','first_net','second_net','both_active_net'])
    dat.to_csv('commit_gap.csv',index=False)
    print(tab);print(dat.to_string(index=False))
    table('gaps','History accuracy by absolute difference in prior commit counts.',r'Gap & $n_1$ & First & $n_2$ & Second & $n$ & Pooled & $n_a$ & Both active',tab,r'First and second denote Holdout-1 and Holdout-2. The last two columns retain only pairs with positive counts on both sides. A zero gap earns half credit by construction.')
    fig,axes=plt.subplots(1,3,figsize=(7.05,2.43),layout='constrained',sharey=True)
    for ax,judge in zip(axes,['Flash','Astra','Opus']):
        sub=dat[dat.judge==judge]
        y=sub.net.values
        assert y.sum()==(entries[judge+' + history']-w['hist']).sum()
        ax.bar(range(4),y,width=.59,color=[teal if m>=0 else '#C64B58' for m in y])
        ax.axhline(0,color=navy,lw=.9)
        for i,m in enumerate(y):
            ax.text(i,m+(.35 if m>=0 else -.35),f'{m:+.1f}' if m!=0 else '0',va='bottom' if m>=0 else 'top',ha='center',fontsize=9.4,color=navy)
        ax.set_xticks(range(4),groups);ax.set_ylim(-9,11)
        ax.set_yticks([-8,-4,0,4,8]);ax.tick_params(length=0,pad=4)
        ax.set_axisbelow(True);ax.grid(axis='y',lw=.55,color=light)
        ax.set_title(judge+' + history',fontsize=10.5,loc='left',pad=5)
        ax.set_xlabel('Commit gap',fontsize=9.5)
    axes[0].set_ylabel('Net wins over history',fontsize=9.5)
    finish(fig,'gaps')
    # No binning. Compute a within-repository concordance by cross-comparing strict decisions.
    records=[]; vals=[]
    for label,sub in [('All',w),('Holdout-1',w.iloc[:80]),('Holdout-2',w.iloc[80:]),('Both active',w[(w.cb>0)&(w.cc>0)])]:
        u=[]
        for repo,part in sub.groupby('repo'):
            a=gap.loc[part.index[part['hist']==1]].to_numpy()
            b=gap.loc[part.index[part['hist']==0]].to_numpy()
            if len(a)*len(b)==0:continue
            zeta=.5+.5*np.sign(a[:,None]-b).mean()
            assert abs(zeta-st.mannwhitneyu(a,b).statistic/(len(a)*len(b)))<1e-12
            u.append(zeta)
            records.append([label,repo,len(a),len(b),zeta])
        lo,hi=np.quantile(np.random.default_rng(42).choice(u,size=(50000,len(u))).mean(1),[.025,.975])
        vals.append((label,len(u),lo,np.mean(u),hi))
    pd.DataFrame(records,columns=['subset','repo','correct','incorrect','concordance']).to_csv('gap_order.csv',index=False)
    print(vals)
    fig,ax=plt.subplots(figsize=(3.46,1.91),layout='constrained')
    ax.set(xlim=(.40,.86),ylim=(3.47,-.56),xticks=np.arange(.4,.86,.1))
    ax.set_yticks(range(4),[f'{l} ({n})' for l,n,*_ in vals])
    ax.axvline(.5,color=gray,ls=':',lw=1.1)
    ax.grid(axis='x',color=light,lw=.65);ax.set_axisbelow(True);ax.tick_params(length=0,pad=3)
    for i,(label,n,lo,m,hi) in enumerate(vals):
        col=navy if i!=3 else gold
        ax.hlines(i,lo,hi,color=col,lw=1.8)
        ax.scatter(m,i,marker='D' if i==0 else 'o',zorder=3,color=col,s=25)
        ax.text(.854,i,f'{m:.3f}',color=col,ha='right',va='center',fontsize=8.6)
    ax.set_xlabel('Mean within-repository concordance')
    finish(fig,'gap_order')
def compact(key):
    path=Path('../generated')/(key+'.tex')
    path.write_text(path.read_text().replace('table*','table').replace(r'.93\textwidth',r'\linewidth').replace(r'\begin{tabular}',r'\setlength{\tabcolsep}{3pt}\begin{tabular}'))

