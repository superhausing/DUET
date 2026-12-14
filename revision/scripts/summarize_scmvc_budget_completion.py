"""Report a resource-completion control separately from the primary fixed cap."""
from pathlib import Path
import json, re
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
R, P = ROOT/'revision', ROOT/'DUET_supplement/DUET_TPAMI_paper'
D = R/'raw/scmvc_budget_completion/CIFAR10'

def replace_block(path, text, tex=False):
    start = '% BEGIN SCMVC RESOURCE COMPLETION' if tex else '<!-- BEGIN SCMVC RESOURCE COMPLETION -->'
    end = '% END SCMVC RESOURCE COMPLETION' if tex else '<!-- END SCMVC RESOURCE COMPLETION -->'
    content = path.read_text()
    content = re.sub(re.escape(start)+r'.*?'+re.escape(end)+r'\n?', '', content, flags=re.S)
    block = start+'\n'+text+'\n'+end+'\n'
    if tex and r'\end{document}' in content:
        content = content.replace(r'\end{document}', block+'\n'+r'\end{document}')
    else:
        content += '\n'+block
    path.write_text(content)

def main():
    if not (D/'REGISTERED.json').exists():
        return
    state = json.loads((R/'STATUS.json').read_text())
    done = (D/'summary.json').exists()
    state.update(scmvc_extended_budget_datasets=int(done), scmvc_extended_budget_target=1)
    (R/'STATUS.json').write_text(json.dumps(state, indent=2)+'\n')
    if not done:
        replace_block(R/'COVERAGE_审稿对应.md',
            'M1/M6 资源预算补充：SCMVC/CIFAR10 的 900 秒限制下保留实际超时记录；参数与种子不变的 1,800 秒补充运行已登记，尚未完成。')
        return
    extension = json.loads((D/'summary.json').read_text())
    rows = []
    for original in sorted((ROOT/'DUET_results/raw/main').glob('*.json')):
        name = original.stem
        source = R/'raw/pipeline/scmvc'/name/'summary.json'
        run = extension if name == 'CIFAR10' else json.loads(source.read_text())
        duet = json.loads((R/'raw/mechanisms'/f'{name}_s10_o0.json').read_text())['metrics']['base']['mean']
        for i, metric in enumerate(['ACC', 'NMI', 'ARI']):
            rows.append(dict(dataset=name, metric=metric, DUET=duet[i], SCMVC=run['uniform_consensus'][i],
                             delta=duet[i]-run['uniform_consensus'][i],
                             SCMVC_cap_seconds=1800 if name=='CIFAR10' else 900))
    details = pd.DataFrame(rows)
    assert details.dataset.nunique() == 46
    details.to_csv(R/'tables/scmvc_resource_completion_tasks.csv', index=False)
    summary = []
    for scope in ['primary_900_seconds', 'complete_with_extended_CIFAR10']:
        selected = details if scope.startswith('complete') else details[details.dataset!='CIFAR10']
        for metric, q in selected.groupby('metric', sort=False):
            values = q.delta.to_numpy()
            rng = np.random.default_rng(20261129)
            samples = rng.choice(values, (10000, len(values))).mean(1)
            summary.append(dict(scope=scope, metric=metric, n=len(q), DUET=q.DUET.mean(),
                                SCMVC=q.SCMVC.mean(), delta=values.mean(),
                                ci_low=np.quantile(samples,.025), ci_high=np.quantile(samples,.975),
                                p=wilcoxon(values).pvalue if np.any(values) else 1.,
                                wins=int(sum(values>.05)), ties=int(sum(abs(values)<=.05)),
                                losses=int(sum(values<-.05))))
    table = pd.DataFrame(summary)
    table.to_csv(R/'tables/scmvc_resource_completion_summary.csv', index=False)
    tex = [r'\begin{table}[H]',r'\centering\small\setlength{\tabcolsep}{3pt}',
           r'\caption{SCMVC with shared inputs and consensus. The primary 900-second cap completes 45 tasks. The complete cohort permits 1,800 seconds per fit on CIFAR10, with all other settings unchanged. Differences are DUET minus SCMVC; intervals bootstrap tasks.}',
           r'\label{tab:scmvc_resource_completion}',r'\begin{tabular}{llrrrr}',r'\toprule',
           r'Cohort & Metric & DUET & SCMVC & $\Delta$ & 95\% interval\\',r'\midrule']
    for row in table.itertuples():
        cohort = '45 primary' if row.n==45 else '46 completed'
        tex.append(f'{cohort} & {row.metric} & {row.DUET:.2f} & {row.SCMVC:.2f} & {row.delta:+.2f} & [{row.ci_low:.2f}, {row.ci_high:.2f}]'+r'\\')
    tex += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (P/'tables/revision_scmvc_resource_completion.tex').write_text('\n'.join(tex)+'\n')
    acc = table[(table.scope=='complete_with_extended_CIFAR10')&(table.metric=='ACC')].iloc[0]
    text = (f'With the same smoothed inputs and ten-seed consensus, the complete 46-task comparison gives mean ACC of {acc.DUET:.2f}\\% for DUET and {acc.SCMVC:.2f}\\% for SCMVC '
            f'(paired difference {acc.delta:+.2f} points, task-bootstrap interval [{acc.ci_low:.2f}, {acc.ci_high:.2f}]). '
            f'SCMVC reaches {extension["uniform_consensus"][0]:.2f}\\% ACC on CIFAR10. '
            'Its CIFAR10 fits use a 1,800-second cap; the other 45 tasks retain the primary 900-second cap. '
            'Network and optimization settings remain fixed across both cohorts.')
    detail = (text+' The extended cap follows a primary-budget timeout. Every successful primary checkpoint is reused and every missing slot is completed; the original timeout and all predictions are retained.')
    replace_block(P/'revision_supplement_more.tex',
                  r'\subsection{Completing the large-scale deep control under an extended resource cap}'+'\n'+detail+'\n'+r'\input{tables/revision_scmvc_resource_completion}', True)
    replace_block(R/'RESPONSE_TO_REVIEWERS.tex',r'\paragraph{M1/M6 resource-completion follow-up.} '+detail,True)
    replace_block(P/'sections/revision_results.tex',
                  r'\noindent\textbf{Large-scale deep control.} '+text,True)
    chinese=(f'SCMVC 资源预算补充已完成：原 900 秒协议覆盖 45 个任务；CIFAR10 单独采用 1,800 秒上限补齐，'
             f'配置、种子与共识保持一致。完整 46 集的平均 ACC 为 DUET {acc.DUET:.2f}%、SCMVC {acc.SCMVC:.2f}%，'
             f'配对差 {acc.delta:+.2f} 点，95% 区间 [{acc.ci_low:.2f}, {acc.ci_high:.2f}]。'
             '原超时记录与补充结果分别保留。详见 `revision/tables/scmvc_resource_completion_summary.csv`。')
    for path in [R/'COVERAGE_审稿对应.md',ROOT/'README_修订版.md',R/'REPORT.md']:
        replace_block(path,chinese)
    print('SCMVC resource completion: 46 tasks, three metrics; primary cap separately retained.')

if __name__ == '__main__':
    main()
