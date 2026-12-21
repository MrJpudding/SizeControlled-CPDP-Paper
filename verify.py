"""Run from the repository root. Never writes to the supplied inputs."""
from pathlib import Path
import json,hashlib,sys,subprocess,tempfile,shutil,re
import fitz
H=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
root=Path(__file__).resolve().parent
def check(d):
 for k,h in json.loads((d/'SHA256.json').read_text(encoding='utf-8-sig')).items():
  if H(d/k)!=h:raise ValueError('Mismatch: '+k)
check(root)
if not __debug__:raise RuntimeError('Run without -O')
for path in sorted((root/'generated').glob('*.pdf')):
 with fitz.open(path) as pdf:
  names={font[3].split('+')[-1] for page in pdf for font in page.get_fonts(full=True)}
  assert names and all('TimesNewRoman' in n for n in names),names
  assert all(w[0]>-1 and w[1]>-1 and w[2]<p.rect.width+1 and w[3]<p.rect.height+1 for p in pdf for w in p.get_text('words')),path
print('Font families and text bounds checked')
with tempfile.TemporaryDirectory() as temp:
 d=Path(temp)/'work'
 shutil.copytree(root,d)
 path=d/'generated/external.tex'
 orig=path.read_bytes()
 path.write_bytes(orig.replace(b'0.6354',b'0.9954'))
 try:check(d)
 except ValueError:print('Mutation detected')
 else:raise ValueError('Mutation missed')
 path.write_bytes(orig)
 shutil.rmtree(d/'generated')
 subprocess.run([sys.executable,'-X','utf8','-B','pair_checks.py'],cwd=d/'evidence',check=True)
 assert len(list((root/'generated').glob('*.tex')))==51 and len(list((root/'generated').glob('*.pdf')))==14
 assert not list(d.rglob('*.arff')),'ARFF files must not be bundled'
 assert not any(p.name in {'local_audit49','admin_key_mapping.csv','admin_key_mapping.json','adjudication_sheet.csv','rater_A_annotations.csv','rater_B_annotations.csv','private_randomization_keys.json','MANUAL_ADMIN_ZH.md','MANUAL_RATER_A_ZH.md','MANUAL_RATER_B_ZH.md','local_build_manifest.json'} for p in d.rglob('*')),'Local audit materials must not be bundled'
 assert not any(p.suffix=='.npz' and any(tok in p.name for tok in ('codet5p_110m_emb','jina_code_v2','qwen25_coder','starcoder2_3b')) for p in d.rglob('*.npz')),'External Phase-2 embedding caches must not be bundled'
 result=subprocess.check_output([sys.executable,'-X','utf8','-B','plots.py'],cwd=d/'evidence')
 for f_new in ['weighting24_releases.csv','weighting24_summary.csv','matching25_pairs.csv','matching25_summary.csv','matching33_pairs.csv','matching33_releases.csv','matching33_summary.csv','panel25_releases.csv','panel25_summary.csv','tiebreak28_summary.csv','tiebreak28_comparisons.csv','order31_summary.csv','order31_pairs.csv','discrepancy32_releases.csv','discrepancy32_summary.csv','stratum36_releases.csv','stratum36_summary.csv','features37_pairs.csv','features37_releases.csv','features37_summary.csv','source38_releases.csv','source38_summary.csv','history39_pairs.csv','history39_summary.csv','resid41_releases.csv','resid41_summary.csv','ks42_edges.csv','ks42_releases.csv','ks42_summary.csv','nonlin43_releases.csv','nonlin43_summary.csv','native44_checks.csv','native44_parents.csv','native44_releases.csv','native44_summary.csv','native44_edges.csv','native45_summary.csv','native45_releases.csv','native45_parents.csv','native45_loo_parents.csv','native45_fallback_strata.csv','matched46_releases.csv','matched46_summary.csv','matched46_strata.csv','placebo47_repos.csv','placebo47_summary.csv','placebo48_overlap_repos.csv','placebo48_overlap_summary.csv','audit49_strata.csv','audit49_repos.csv','audit49_summary.csv','ablation51_cells.csv','ablation51_contrasts.csv','ablation51_replay.csv','trunc52_coverage.csv','trunc52_strata_cells.csv','trunc52_strata_contrasts.csv','trunc52_shared_support.csv','trunc52_shared_results.csv','budget53_cells.csv','budget53_contrasts.csv','budget53_coverage.csv','number_audit.csv']:
  (d/'evidence'/f_new).unlink(missing_ok=True)
 subprocess.run([sys.executable,'-X','utf8','-B','weighting24.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','matching25.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','matching33.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','panel25.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','tiebreak28.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','order31.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','discrepancy32.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','stratum36.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','features37.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','source38.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','history39.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','resid41.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','ks42.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','nonlin43.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','native44.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','native45.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','matched46.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','placebo47.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','placebo48_overlap.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','audit49.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','audit49_prepare.py','--self-test'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','ablation51.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','trunc52.py'],cwd=d/'evidence',check=True)
 subprocess.run([sys.executable,'-X','utf8','-B','budget53.py'],cwd=d/'evidence',check=True)
 for script,outputs in [('review82',['reliability82','results82','bounds82']),('size76',['length76','scale76']),('strata79',['inclusion79','slices79']),('audit79',['frame79','agreement79','scores79']),('analyze77',['decoder77','premise77']),('expanded',['expanded_cells','expanded_estimates']),('assoc',['expanded_sensitivity','expanded_joint']),('orientation',['direction_release']),('window',['window_estimates']),('robust',['robust_gap','robust_mix','robust_match']),('source_draws',['source_release','source_range']),('ties',['ties_check']),('slope',['slope_summary']),('tree',['tree_summary']),('support58',['support58']),('review59',['review_agreement','review_rates']),('single60',['edge60','targets60','summary60']),('provenance60',['provenance60']),('match61',['pairs61','degree61','cells61','protocol61','draws61','loo61']),('tables61',['compare61','margins61','coverage61']),('inference62',['units62','contrasts62','legacy62','families62','power62','stages62']),('tables62',[]),('paired63',['paired63','votes63','splits63']),('replay64',['directions64','orders64','sensitivity64','gains64','adjust64','paired64']),('weights66',['release66','parent66','weights66']),('lucene66',['lucene_48','lucene_bins','corrected_900']),('rank66',['rank_sensitivity','forest_data','permutation','rank_gaps']),('terms66',['dictionary66']),('analysis67',['placement67','adjusted67','window67','strata67','heads67','contrasts67','restriction67','fallback67']),('tables67',[]),('audit68',['lineage68','config68','influence68']),('replay71',['peers71','decisions71','contrasts71']),('library72',['edges72','cells72','summary72']),('pruned73',['coverage73','cells73','summary73']),('common74',['returns74','mask74','cells74','contrasts74','deletions74'])]:
  for name in outputs:(d/'evidence'/(name+'.csv')).unlink()
  subprocess.run([sys.executable,'-X','utf8','-B',script+'.py'],cwd=d/'evidence',check=True)
  import pandas as pd
  for name in outputs:
   def frame(folder):return pd.read_csv(folder/'evidence'/(name+'.csv'),float_precision='round_trip')
   pd.testing.assert_frame_equal(frame(root),frame(d),rtol=1e-11,atol=1e-12)

 for inp in (d/'evidence').glob('budget53*'):
  assert inp.suffix in {'.txt','.json','.csv','.py'}
  assert not re.search(r'(?i)[a-z]:[\\/]|/users/|/home/',inp.read_text(encoding='utf-8-sig')),inp
 subprocess.run([sys.executable,'-X','utf8','-B','verify_numbers.py'],cwd=d/'evidence',check=True)
 for report in ['eligibility.csv','signed_correlations.csv','small_parents.csv','cutoffs.csv','leave_one.csv','parent_ranks.csv','cd_pairs.csv','weighting.csv','gap_order.csv','commit_gap.csv','identity_controls.csv','redraw.csv','decomposition.csv','bounds.csv','weighting24_releases.csv','weighting24_summary.csv','matching25_pairs.csv','matching25_summary.csv','matching33_pairs.csv','matching33_releases.csv','matching33_summary.csv','panel25_releases.csv','panel25_summary.csv','tiebreak28_summary.csv','tiebreak28_comparisons.csv','order31_summary.csv','order31_pairs.csv','discrepancy32_releases.csv','discrepancy32_summary.csv','stratum36_releases.csv','stratum36_summary.csv','features37_pairs.csv','features37_releases.csv','features37_summary.csv','source38_releases.csv','source38_summary.csv','history39_pairs.csv','history39_summary.csv','resid41_releases.csv','resid41_summary.csv','ks42_edges.csv','ks42_releases.csv','ks42_summary.csv','nonlin43_releases.csv','nonlin43_summary.csv','native44_checks.csv','native44_parents.csv','native44_releases.csv','native44_summary.csv','native44_edges.csv','native45_summary.csv','native45_releases.csv','native45_parents.csv','native45_loo_parents.csv','native45_fallback_strata.csv','matched46_releases.csv','matched46_summary.csv','matched46_strata.csv','placebo47_repos.csv','placebo47_summary.csv','placebo48_overlap_repos.csv','placebo48_overlap_summary.csv','audit49_strata.csv','audit49_repos.csv','audit49_summary.csv','ablation51_cells.csv','ablation51_contrasts.csv','ablation51_replay.csv','trunc52_coverage.csv','trunc52_strata_cells.csv','trunc52_strata_contrasts.csv','trunc52_shared_support.csv','trunc52_shared_results.csv','budget53_cells.csv','budget53_contrasts.csv','budget53_coverage.csv','number_audit.csv']:
  assert (d/'evidence'/report).read_text(encoding='utf-8-sig')==(root/'evidence'/report).read_text(encoding='utf-8-sig'),report
 for script_txt in ['features_rebuild.py','original_match.py','features37.py','source_extract38.py','source38.py','history_extract39.py','history39.py','resid41.py','ks_extract42.py','ks42.py','nonlin43_train.py','nonlin43.py','native44.py','native45.py','matched46_train.py','matched46.py','placebo47_extract.py','placebo47.py','placebo48_overlap_extract.py','placebo48_overlap.py','audit49_prepare.py','audit49.py','ablation51_train.py','ablation51.py','trunc52_extract.py','trunc52.py']:
  txt=(d/'evidence'/script_txt).read_text(encoding='utf8')
  compile(txt,script_txt,'exec')
  assert not re.search(r'[A-Za-z]:[/\\]|/Users/|/home/',txt),script_txt
 assert not re.search(r'^\s*(?:import|from)\s+sklearn\b',(d/'evidence'/'nonlin43.py').read_text(encoding='utf8'),re.M)
 assert not re.search(r'^\s*(?:import|from)\s+sklearn\b',(d/'evidence'/'matched46.py').read_text(encoding='utf8'),re.M)
 assert not re.search(r'^\s*(?:import|from)\s+sklearn\b',(d/'evidence'/'placebo47.py').read_text(encoding='utf8'),re.M)
 p48_py=(d/'evidence'/'placebo48_overlap.py').read_text(encoding='utf8')
 assert not re.search(r'^\s*(?:import|from)\s+(?:sklearn|subprocess)\b',p48_py,re.M)
 a49_py=(d/'evidence'/'audit49.py').read_text(encoding='utf8')
 assert not re.search(r'^\s*(?:import|from)\s+(?:sklearn|subprocess)\b',a49_py,re.M)
 a51_py=(d/'evidence'/'ablation51.py').read_text(encoding='utf8')
 assert not re.search(r'^\s*(?:import|from)\s+(?:torch|sklearn|subprocess)\b',a51_py,re.M)
 t52_py=(d/'evidence'/'trunc52.py').read_text(encoding='utf8')
 assert not re.search(r'^\s*(?:import|from)\s+(?:torch|sklearn|subprocess)\b',t52_py,re.M)
 t52e_py=(d/'evidence'/'trunc52_extract.py').read_text(encoding='utf8')
 assert not re.search(r'^\s*(?:import|from)\s+(?:torch|sklearn|subprocess)\b',t52e_py,re.M)
 cnt39_txt=(d/'evidence'/'history39_counts.csv').read_text(encoding='utf8')
 assert '@' not in cnt39_txt and 'frozen_buggy' not in cnt39_txt and 'frozen_clean' not in cnt39_txt and not re.search(r'[A-Za-z]:[/\\]|/Users/|/home/',cnt39_txt)
 p47_grp_txt=(d/'evidence'/'placebo47_groups.csv').read_text(encoding='utf8')
 assert '@' not in p47_grp_txt and 'commit_sha' not in p47_grp_txt and 'touched_path' not in p47_grp_txt and 'ctrl_path' not in p47_grp_txt and not re.search(r'[A-Za-z]:[/\\]|/Users/|/home/',p47_grp_txt)
 p48_flg_txt=(d/'evidence'/'placebo48_overlap_flags.csv').read_text(encoding='utf8')
 assert '@' not in p48_flg_txt and '/' not in p48_flg_txt and '\\' not in p48_flg_txt and '.java' not in p48_flg_txt and '.py' not in p48_flg_txt and not re.search(r'[0-9a-fA-F]{40}|[A-Za-z]:[/\\]|/Users/|/home/',p48_flg_txt)
 p48_lines=p48_flg_txt.strip().splitlines()
 assert len(p48_lines)==223 and p48_lines[0]=='group_id,kw_commit_overlap,nonkw_commit_overlap,any_commit_overlap,both_commit_overlap,kw_exact_path_pair_overlap,nonkw_exact_path_pair_overlap,kw_same_commit_exact_path_pair,nonkw_same_commit_exact_path_pair,any_exact_path_pair_overlap'
 assert all(re.match(r'^P47_H[12]_[A-Za-z0-9._-]+_G\d{2}(?:,[01]){9}$',ln) for ln in p48_lines[1:])
 ks42_in_txt=(d/'evidence'/'ks_edges42.csv').read_text(encoding='utf8')
 assert not re.search(r'[A-Za-z]:[/\\]|/Users/|/home/',ks42_in_txt)
 for aux_txt in ['nonlin43_sources.csv','nonlin43_meta.json','native45_protocol.txt','matched46_protocol.txt','matched46_meta.json','matched46_edges.csv','placebo47_protocol.txt','placebo47_git_manifest.csv','placebo47_funnel.csv','placebo47_repos.csv','placebo47_summary.csv','placebo48_overlap_repos.csv','placebo48_overlap_summary.csv','audit49_protocol.txt','audit49_external_checks.csv','audit49_strata.csv','audit49_repos.csv','audit49_summary.csv','ablation51_protocol.txt','ablation51_meta.json','ablation51_pairs.csv','ablation51_cells.csv','ablation51_contrasts.csv','ablation51_replay.csv','trunc52_protocol.txt','trunc52_meta.json','trunc52_pairs.csv','trunc52_coverage.csv','trunc52_strata_cells.csv','trunc52_strata_contrasts.csv','trunc52_shared_support.csv','trunc52_shared_results.csv']:
  assert not re.search(r'[A-Za-z]:[/\\]|/Users/|/home/',(d/'evidence'/aux_txt).read_text(encoding='utf8')),aux_txt
 a51_pairs_txt=(d/'evidence'/'ablation51_pairs.csv').read_text(encoding='utf8')
 assert '@' not in a51_pairs_txt and '/' not in a51_pairs_txt and '\\' not in a51_pairs_txt and '.java' not in a51_pairs_txt and '.py' not in a51_pairs_txt and not re.search(r'[0-9a-fA-F]{40}',a51_pairs_txt),'ablation51_pairs.csv must be anonymized'
 t52_pairs_txt=(d/'evidence'/'trunc52_pairs.csv').read_text(encoding='utf8')
 assert '@' not in t52_pairs_txt and '/' not in t52_pairs_txt and '\\' not in t52_pairs_txt and '.java' not in t52_pairs_txt and '.py' not in t52_pairs_txt and not re.search(r'[0-9a-fA-F]{40}',t52_pairs_txt),'trunc52_pairs.csv must be anonymized'
 for a49_csv in ['audit49_external_checks.csv','audit49_strata.csv','audit49_repos.csv','audit49_summary.csv']:
  a49_txt=(d/'evidence'/a49_csv).read_text(encoding='utf8')
  assert '@' not in a49_txt and '\\' not in a49_txt and '.java' not in a49_txt and '.py' not in a49_txt and 'commit_sha' not in a49_txt and 'buggy_path' not in a49_txt and 'clean_path' not in a49_txt and not re.search(r'[0-9a-fA-F]{40}|RA_\d{3}|RB_\d{3}|ADJ_\d{3}',a49_txt),a49_csv
 a49p_txt=(d/'evidence'/'audit49_prepare.py').read_text(encoding='utf8')
 a49proto_txt=(d/'evidence'/'audit49_protocol.txt').read_text(encoding='utf8')
 assert 'import secrets' in a49p_txt and 'import hmac' in a49p_txt and 'private_randomization_keys.json' in a49p_txt and '--overwrite-existing' in a49p_txt and '--keys-file' in a49p_txt and 'FIXED_EPOCH_UTC' in a49p_txt
 assert not re.search(r'\b[0-9a-fA-F]{64}\b',a49p_txt) and not re.search(r'\b[0-9a-fA-F]{64}\b',a49proto_txt),'No private keys or 64-hex fingerprints in audit49_prepare.py or audit49_protocol.txt'
 for seed_chk_p in [d/'evidence'/'audit49_prepare.py',d/'evidence'/'audit49_protocol.txt',d/'ARTIFACT_NOTES.txt']:
  seed_chk_t=seed_chk_p.read_text(encoding='utf8')
  assert not re.search(r'(?:SEED_RATER|SEED_ADJ|order_seed\d{4})',seed_chk_t),f'Old fixed seed leaked in {seed_chk_p.name}'
 print('Resampling, decomposition, protocol weighting, optimal matching, fixed-direction matching, exact/non-exact stratification, exact-feature sensitivity, source-weighting/single-source sensitivity, KS fallback coverage sensitivity, cheap visible-history controls, general-activity placebo diagnostic, rank-OLS low-size-correlation stress test, nonlinear functional-form stress test, raw matched-feature classifier/representation stress test, extended panel, discrepancy common-support sensitivity, modern tie-breaking sensitivity, judge order stability, key-number audit and feasible bounds reproduced')
 for key in ['differences75','signed75','cohorts75']:(d/'evidence'/(key+'.csv')).unlink()
 subprocess.run([sys.executable,'-X','utf8','-B','figures75.py'],cwd=d/'evidence',check=True)
 for key in ['differences75','signed75','cohorts75']:
  pd.testing.assert_frame_equal(pd.read_csv(root/'evidence'/(key+'.csv')),pd.read_csv(d/'evidence'/(key+'.csv')),rtol=1e-11,atol=1e-12)
 subprocess.run([sys.executable,'-X','utf8','-B','layout80.py'],cwd=d/'evidence',check=True)
 for p in (root/'generated').glob('*.tex'):
  assert p.read_text(encoding='utf-8-sig')==(d/'generated'/p.name).read_text(encoding='utf-8-sig'),p
 for p in (root/'generated').glob('*.pdf'):
  def raster(path):
   with fitz.open(path) as doc:return doc[0].get_pixmap().samples
  assert raster(p)==raster(d/'generated'/p.name)
 print('All 51 generated tables and 14 figures (including three archived plots) reproduced. Other static material is integrity checked.')
