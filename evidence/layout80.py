"""Normalize decimals in the generated tables. Normalization is restricted to data rows."""
from pathlib import Path
import json,re,collections
base=Path('..')
def normalize(t):
 lines=t.splitlines(keepends=True)
 for i,line in enumerate(lines):
  if '&' not in line or r'\\' not in line:continue
  # Never alter LaTeX widths, citation identifiers or model revisions.
  lines[i]=re.sub(r'(?<![\w.{}])\.(\d{2,})(?![\w.])',r'0.\1',line)
  # Keep archived precision when rounding would imply additional information.
 return ''.join(lines)
for p in (base/'generated').glob('*.tex'):
 t=p.read_text('utf8')
 v=normalize(t)
 if p.name=='moves.tex':v=v.replace('[!t]','[tp]')
 if p.name=='families.tex':v=v.replace('[!t]','[tp]')
 if p.name=='stages.tex':v=v.replace('The first four columns show parent means.','Stage scores are parent means. Changes use unrounded values.')
 if p.name=='expanded.tex':v=v.replace('Fixed-score decomposition for the other 19 implementations.',r'Reconstructed scores for 19 implementations. For archived matched scores see Table~\ref{t:legacy}.')
 if p.name=='legacy.tex':v=v.replace('Matched concordance across 39 parents.',r'Archived matched concordance across 39 parents. Tables~\ref{t:stages}, \ref{t:panel25} and~\ref{t:expanded} use reconstructed scores.')
 if t!=v:p.write_text(v,encoding='utf8')
print('Table layout refreshed. Static inputs retain their recorded precision.')

