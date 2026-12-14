"""Portable entry point; existing completed outputs are reused."""
from pathlib import Path
import os,sys,subprocess,argparse
ROOT=Path(__file__).resolve().parent
os.environ['DUET_DATA']=str(ROOT/'data/npz')
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
tasks={
 'mechanisms':['run_mechanism_queue.py'],
 'pipeline':['run_pipeline_queue.py','coem','cvsp','scmvc','fastmice'],
 'graphs':['graph_filter_controls.py','smc_control.py'],
 'sensitivity':['sensitivity_complete.py'],
 'seeds_efficiency':['extra_queue.py'],
 'paired_seeds':['paired_seed_blocks.py'],
 'cpu':['cpu_reference.py'],
 'deep_validation':['deep_core_validation.py'],
 'fmcnof_validation':['fmcnof_core_validation.py'],
 'published_calibration':['published_calibration.py','published_calibration_more.py','published_calibration_final.py','fdagf_paper_calibration.py'],
 'cvsp_protocol':['cvsp_protocol.py'],
 'cvsp_matched_budgets':['cvsp_matched_budgets.py'],
 'native_fastmice':['native_fastmice.py','fastmice_native_readout.py'],
 'noise':['noise_controls.py','noise_weighting.py','mvcan_noise.py','mvcan_noise_extension.py','noise_same_pipeline.py'],
 'shared_nuisance':['shared_nuisance.py'],
 'parameter_free':['amgl_control.py','comic_control.py','simplemkkm_control.py','comic_known_k_control.py'],
 'transfer':['run_holdout.py','agnews_holdout.py'],
 'compression':['compression_control.py','compression_stability.py'],
 'scmvc_budget_completion':['scmvc_budget_completion.py'],
 'summaries':['historical_statistics.py','collect_revision.py','acm_partition_audit.py','execution_inventory.py','audit_checkpoint_reuse.py','extended_analysis.py','additional_summaries.py','domain_controls.py','summarize_paired_seeds.py','summarize_source_overlap.py','summarize_noise_mechanism.py','summarize_noise_weighting_rules.py','summarize_noise_pipeline.py','revision_figures.py','calibration_summary.py','build_extended_tables.py','release_docs.py','write_results_report.py'],
 'verify':['verify_results.py']}
ap=argparse.ArgumentParser();ap.add_argument('task',choices=list(tasks)+['all']);a=ap.parse_args()
tasks['summaries'].append('summarize_scmvc_budget_completion.py')
for name in (tasks if a.task=='all' else [a.task]):
 scripts=tasks[name]
 if name=='pipeline':commands=[scripts]
 else:commands=[[s] for s in scripts]
 for command in commands:
  cmd=[sys.executable,str(ROOT/'revision/scripts'/command[0]),*command[1:]];print('Running',name,command,flush=True);subprocess.run(cmd,check=True,cwd=ROOT)
