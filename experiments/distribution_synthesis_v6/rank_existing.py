"""Verify cached inference and rank every v5 row; no API calls or model fits."""
import argparse
import csv
import html
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from g4.common import ROOT, read_json, read_rows, sha256, write_json, write_rows

SOURCE = ROOT / 'outputs/distribution_synthesis_v5/run_2026-11-13_AL_format_first'
OUT = ROOT / 'outputs/distribution_synthesis_v6/run_2026-11-13_iterative/ranking'
MODELS = {
    'baseline_real1k': '初始 BERT：真实 1,000 条训练',
    'v5_synthetic1k': '上一轮 BERT：合成 1,000 条训练，dev 86.55%',
}


def entropy(p):
    q = min(max(p, 1e-12), 1 - 1e-12)
    return -(q * math.log2(q) + (1 - q) * math.log2(1 - q))


def verified_rankings(source):
    dataset = source / 'selected_1000.jsonl'
    rows = read_rows(dataset)
    by_id = {r['id']: r for r in rows}
    if len(rows) != 1000 or len(by_id) != 1000:
        raise ValueError('Expected 1000 unique existing synthetic rows')
    metadata = read_json(source / 'diagnosis/difficulty.json')
    if metadata['state'] != 'complete':
        raise ValueError('Prior inference is incomplete')
    if metadata['sources_sha256'].get(str(dataset)) != sha256(dataset):
        raise ValueError('Dataset differs from cached inference source')
    rankings, input_hashes = {}, {str(dataset): sha256(dataset)}
    input_hashes[str(source / 'diagnosis/difficulty.json')] = sha256(source / 'diagnosis/difficulty.json')
    for model in MODELS:
        checkpoint = metadata['models'][model]
        artifact = Path(checkpoint['path']) / 'artifact.json'
        if sha256(artifact) != checkpoint['artifact_sha256']:
            raise ValueError('Checkpoint artifact changed: ' + model)
        path = source / 'diagnosis' / (model + '_on_v5_synthetic.jsonl')
        preds = read_rows(path)
        if len(preds) != 1000 or {r['id'] for r in preds} != set(by_id):
            raise ValueError('Missing, repeated, or unrelated prediction IDs')
        scored = []
        for pred in preds:
            row = by_id[pred['id']]
            p = pred['p']
            if not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError('Invalid prediction probability')
            h = entropy(p)
            if pred['label'] != row['label'] or abs(h - pred['entropy_bits']) > 1e-10:
                raise ValueError('Prediction label/entropy mismatch')
            scored.append({
                'id': row['id'], 'seed_id': row['seed_id'], 'slot_id': row['slot_id'],
                'source_cluster': row['source_cluster'], 'context': row['context'],
                'action': row['action'], 'label': row['label'],
                'p_nonnegative': p, 'p_negative': 1-p, 'entropy_bits': h,
                'predicted_label': int(p >= .5), 'agrees_with_synthetic_label': int(p >= .5) == row['label'],
                'seen_in_this_students_training': model == 'v5_synthetic1k',
            })
        scored.sort(key=lambda r: (r['entropy_bits'], r['id']))
        label_counts = Counter()
        rankings[model] = []
        for i, row in enumerate(scored):
            label_counts[row['label']] += 1
            rankings[model].append(dict(row, rank=i+1, within_label_rank=label_counts[row['label']]))
        input_hashes[str(path)] = sha256(path)
        input_hashes[str(artifact)] = sha256(artifact)
    return rankings, metadata, input_hashes


def summarize(rankings, metadata, hashes):
    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'state': 'ranked_no_generation', 'rows': 1000, 'new_api_calls': 0,
        'new_fits': 0, 'new_inference': False, 'input_hashes': hashes,
        'models': {}, 'interpretation': [
            'Low entropy ranks are descriptive, not a claim that these rows are useless.',
            'The v5 student has already trained on these rows; its scores measure current familiarity.',
            'Label agreement is with synthetic labels, not independent human correctness.',
            'Bottom-200 and bottom-500 summaries are budget scenarios, not selection thresholds or optima.',
        ],
    }
    for name, rows in rankings.items():
        subsets = {}
        for n in (100, 200, 500):
            part = rows[:n]
            subsets[str(n)] = {
                'max_entropy': part[-1]['entropy_bits'],
                'mean_entropy': statistics.mean(r['entropy_bits'] for r in part),
                'label_agreement_count': sum(r['agrees_with_synthetic_label'] for r in part),
                'labels': dict(Counter(r['label'] for r in part)),
                'source_clusters': dict(Counter(r['source_cluster'] for r in part)),
            }
        result['models'][name] = {
            'description': MODELS[name], 'checkpoint': metadata['models'][name],
            'mean_entropy': statistics.mean(r['entropy_bits'] for r in rows),
            'median_entropy': statistics.median(r['entropy_bits'] for r in rows),
            'label_agreement_count': sum(r['agrees_with_synthetic_label'] for r in rows),
            'lowest_entropy_budget_scenarios': subsets,
            'per_label': {
                str(label): {
                    'rows': len(group),
                    'mean_entropy': statistics.mean(r['entropy_bits'] for r in group),
                    'median_entropy': statistics.median(r['entropy_bits'] for r in group),
                    'label_agreement_count': sum(r['agrees_with_synthetic_label'] for r in group),
                }
                for label in (0, 1)
                for group in [[r for r in rows if r['label'] == label]]
            },
        }
    result['lowest200_overlap'] = len(
        {r['id'] for r in rankings['baseline_real1k'][:200]} &
        {r['id'] for r in rankings['v5_synthetic1k'][:200]}
    )
    return result


def render(out, rankings, summary):
    e = html.escape
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>合成 1,000 条的不确定性排序</title>',
        '<style>body{font:16px/1.7 system-ui,sans-serif;margin:30px;color:#203445}',
        'table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;border:1px solid #d5dfe6;vertical-align:top}',
        'th{background:#eaf2f6;position:sticky;top:0}h2{margin-top:38px}a{color:#165675}',
        '.scroll{overflow:auto;max-height:680px}.note{background:#eef5fa;padding:16px}select{padding:7px}</style>',
        '<h1>已有合成 1,000 条的不确定性排序</h1>',
        '<p class="note">复用已完成的推理，并核对数据、模型元数据、ID 和熵值。没有新增 API 调用、训练或 GPU 作业。',
        '熵越小表示该模型越有把握。上一轮模型见过这 1,000 条，因此其低熵包含学习和记忆的影响。',
        '当前方案只改写上一轮模型高确定性且预测与标签一致的 200 条；其余 800 条原样保留。此处提供排序，尚未改写或修改训练数据。</p>',
        '<p>两个模型最低熵的 200 条中，有 '+str(summary['lowest200_overlap'])+' 条重合。</p>',
        '<p class="note">已发现：上一轮模型全局最低熵的 200 条全部为非负面类。可切换类别查看类内排序；这些预算情景未用于改写或替换数据。</p>',
        '<label>类别 <select id="label" onchange="showRows()"><option value="all">全部</option><option value="0">负面 0</option><option value="1">非负面 1</option></select></label> ',
        '<label>每个模型显示 <select id="limit" onchange="showRows()"><option value="20">前 20 条</option><option value="100">前 100 条</option><option value="200">前 200 条</option><option value="500">前 500 条</option><option value="1000">全部符合项</option></select></label>',
    ]
    for name in ('v5_synthetic1k', 'baseline_real1k'):
        m = summary['models'][name]
        parts += ['<h2>'+e(MODELS[name])+'</h2>',
            '<p>平均熵 '+format(m['mean_entropy'],'.4f')+' bit；与合成标签一致 '+str(m['label_agreement_count'])+'/1,000。',
            '<a href="'+name+'_ranked.csv">下载 CSV</a> · <a href="'+name+'_ranked.jsonl">JSONL</a></p>',
            '<div class="scroll"><table><thead><tr><th>全局名次</th><th>类内名次</th><th>Context</th><th>Action</th><th>合成标签</th><th>P(非负面)</th><th>熵 bit</th><th>预测与标签一致</th><th>来源簇</th></tr></thead><tbody>']
        for r in rankings[name]:
            values = [str(r['rank']),str(r['within_label_rank']),r['context'],r['action'],str(r['label']),
                      format(r['p_nonnegative'],'.5f'),format(r['entropy_bits'],'.5f'),
                      '是' if r['agrees_with_synthetic_label'] else '否',str(r['source_cluster'])]
            parts.append('<tr data-rank="'+str(r['rank'])+'" data-label="'+str(r['label'])+'">'+''.join('<td>'+e(v)+'</td>' for v in values)+'</tr>')
        parts.append('</tbody></table></div>')
    parts += ['<p><a href="../iteration_plan.html">阅读迭代改写方案</a> · <a href="summary.json">统计及来源校验记录</a></p>',
        '<script>function showRows(){const n=Number(document.getElementById("limit").value),label=document.getElementById("label").value;document.querySelectorAll("tbody").forEach(tb=>{let seen=0;tb.querySelectorAll("tr[data-rank]").forEach(r=>{const match=label==="all"||r.dataset.label===label;r.hidden=!(match&&seen++<n)})})}showRows();</script></html>']
    (out / 'report.html').write_text(''.join(parts), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=SOURCE)
    ap.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args()
    rankings, metadata, hashes = verified_rankings(args.source)
    summary = summarize(rankings, metadata, hashes)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in rankings.items():
        write_rows(args.out / (name+'_ranked.jsonl'), rows)
        with (args.out / (name+'_ranked.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    write_json(args.out / 'summary.json', summary)
    render(args.out, rankings, summary)
    print('Verified and ranked both models:', args.out / 'report.html', flush=True)


if __name__ == '__main__':
    main()
