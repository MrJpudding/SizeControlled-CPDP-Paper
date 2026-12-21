"""Final display names. Run after all analytical scripts to leave archive keys intact."""
from pathlib import Path
import pandas as pd
out=Path('../generated')
meta=pd.read_csv('provenance60.csv')
assert len(meta)==meta.method.nunique()==28
meta['display']=meta.name.replace({'Mean Rank':'Target rank','ManualDown':'Size'})
assert meta.display.is_unique
meta[['method','display','role','input','unit']].to_csv('dictionary66.csv',index=False)
for k,n in [(8,80),(2,160)]:
 d=pd.read_csv('src/v17_3_en/data/primary_5seed_gelu_holdout%d_pairs.csv'%k)
 assert len(d)==n and sum(d.sloc_buggy<d.sloc_clean)==sum(d.sloc_buggy>d.sloc_clean)==n//2
for p in out.glob('*.tex'):
 text=p.read_text(encoding='utf8')
 raw=text
 for key,val in [('TargetOnly MeanRank','Target rank'),('ManualDown Size','Size'),('SingleMetric Complexity','Complexity'),('OT EGW','OT-EGW'),('FD HDP','FD-HDP')]:
  text=text.replace(key,val)
 if p.stem=='provenance60':
  text=text.replace('Mean Rank & control','Target rank & control').replace('ManualDown & control','Size & control')
 if p.stem=='weighting':
  text=text.replace('& Target & Gap','& Target rank & Gap')
 if p.stem=='external':
  text=text.replace('Score & First &','Score & H1 &').replace('& Second & Pooled','& H2 & Pooled')
  text=text.replace('First and second refer to 8 and 16 repositories. Short and long refer to the fix-side file.', 'H1 has 80 pairs in 8 repositories and H2 has 160 in 16. Pooled uses 240 pairs. Short and Long each use 120 pairs, classified by the relative length of the touched file.')
 if p.stem=='route':
  text=text.replace('Second score & First & Second & Pooled','Second score & H1 & H2 & Pooled').replace('Gain is relative to history across all 240 pairs.', 'H1 and H2 use 80 and 160 pairs. Gain is a proportion relative to history across all 240 pairs. Linear and MLP use UniXcoder.')
 if p.stem=='legacy':
  for label in meta.display:assert label+' &' in text,label
 if text!=raw:p.write_text(text,encoding='utf8')

