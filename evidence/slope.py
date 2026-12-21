import pandas as pd,numpy as np
d=pd.read_csv('slope_scores.csv')
old=pd.read_csv('ablation51_pairs.csv').query("head=='linear'")
rows=[]
for (m,c,k),g in d.groupby(['model','cond','cohort']):
 b=g.query("side=='sb'").set_index('pair_id')
 a=g.query("side=='sc'").set_index('pair_id').loc[b.index]
 ref=old[old.model==m].set_index('pair_id').loc[b.index]
 err=np.r_[b.full-ref[c+'_sb'],a.full-ref[c+'_sc']]
 delta=b[['zero','half','full']]-a[['zero','half','full']]
 assert np.all(np.sign(delta.full)==np.sign(ref[c+'_sb']-ref[c+'_sc']))
 l=g.log_size
 slopes=[np.polyfit(l,g[t],1)[0] for t in delta]
 mid=abs(g.half-(g.zero+g.full)/2).max()
 rows.append([m,c,k,len(a),abs(err).max(),abs(err-err.mean()).max(),mid,*slopes,slopes[0]-slopes[2],*((np.sign(delta).mean()+1)/2),sum(np.sign(delta.zero)!=np.sign(delta.full))])
s=pd.DataFrame(rows,columns='model cond cohort n raw centered mid beta0 beta05 beta1 projected acc0 acc05 acc1 flips'.split())
s.to_csv('slope_summary.csv',index=False)
print(s[['raw','centered','mid']].max(),s.groupby('cohort')[['beta0','beta1','acc0','acc1','flips']].mean())
print(s[['model','cond','cohort','beta0','beta1','flips']].round(4).to_string(index=False))
