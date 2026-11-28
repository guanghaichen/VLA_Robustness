"""Summarize completed inference validation without treating smoke runs as benchmarks."""
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
runs = []
for folder, expected in [('libero_pretrained_4090',4), ('camera_pretrained_4090',4),
                         ('camera_finetuned_4090',1)]:
    out = ROOT/'results'/folder
    summary = json.loads((out/'summary.json').read_text())
    rows = [json.loads(line) for line in (out/'episodes.jsonl').read_text().splitlines()]
    assert len(rows) == expected and summary['total'] == expected
    assert summary['pipeline_ok'] and not summary['render_only']
    latencies = []
    for row in rows:
        assert row['error'] is None and row['policy_calls'] > 0 and row['action_shape'] == [10,7]
        assert len(row['first_actions']) == 10 and all(len(a) == 7 for a in row['first_actions'])
        video = Path(row['video'])
        if not video.is_absolute(): video = ROOT/video
        assert video.stat().st_size > 0
        latencies.extend(row['inference_seconds'][1:])
    runs.append(dict(folder=folder, benchmark=summary['benchmark'], total=len(rows),
                     successes=sum(r['success'] for r in rows), errors=0,
                     policy_calls=sum(r['policy_calls'] for r in rows), action_shape=[10,7],
                     median_inference_seconds_excluding_first_call_per_task=statistics.median(latencies),
                     wall_seconds=sum(r['wall_seconds'] for r in rows),
                     note='Representative pipeline validation, not a full benchmark score.'))
provenance = json.loads((ROOT/'checkpoints/from_3090/smoke_libero_22/21/IMPORT_PROVENANCE.json').read_text())
assert provenance['all_inference_parameters_equal']
weights_log = (ROOT/'logs/download_weights.log').read_text()
assert 'ALL_WEIGHTS_COMPLETE' in weights_log
items = json.loads((ROOT/'configs/sources/gcs_pi05_libero.json').read_text())['items']
for item in items:
    file = ROOT/'models'/item['name'].removeprefix('checkpoints/')
    assert file.stat().st_size == int(item['size'])
    assert f'VERIFIED {file} {item["size"]}' in weights_log
result = dict(machine='4090', root=str(ROOT), environment=json.loads((ROOT/'results/environment.json').read_text()),
              official_weights=dict(files=len(items), bytes=sum(int(i['size']) for i in items),
                                    integrity='All files verified against canonical GCS MD5 and size during download.'),
              checkpoint_import=provenance, inference_runs=runs,
              note='No full multi-trial benchmark or converged training run is claimed.')
(ROOT/'results/inference_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
lines=['4090 推理机验收（2026-11-28）',f'工作目录：{ROOT}',
       '环境：uu，Python 3.11.18，JAX 0.5.3，PyTorch 2.7.1，NumPy 1.26.4，MuJoCo 2.3.7，robosuite 1.4.0。',
       'GPU BF16、原生 ImageMagick、Python 包兼容检查通过。',
       '原版 LIBERO 四个 suite 与 LIBERO-90、Plus camera 四个 suite 的代表场景渲染通过。',
       '官方 pi05_libero 权重全部按原始 GCS 大小与 MD5 校验；Plus 资源 ZIP 的 SHA256 校验通过。',
       '两机分别以独立 Deploy Key 对 GitHub main 分支读写；私钥和机器路径配置不进入仓库。','']
for run in runs:
    lines.append(f"{run['folder']}：任务 {run['total']} 个，成功 {run['successes']} 个，异常 0，策略调用 {run['policy_calls']} 次。")
    lines.append(f"  排除每任务首次调用后的动作块推理中位数：{run['median_inference_seconds_excluding_first_call_per_task']:.3f} 秒；action shape=(10,7)。")
lines += ['', '微调来源：3090 LIBERO expert 初始化 LoRA，完成22个优化步骤，原始 checkpoint 为 smoke_libero/21。',
          '跨机只传约82.5MB参数更新与归一化统计，在4090用官方底座重建。',
          f"重建后逐项读取校验全部 {provenance['verified_leaves']} 组 BF16 推理参数，与3090推理时使用的参数完全一致。",
          '4090精简副本仅供推理，优化器状态留在3090，续训使用3090原始checkpoint。',
          '这些结果属于代表性链路验证，不是40/130任务原版全量成绩、1599 camera全量成绩或收敛微调成绩。',
          '入口和代码同步方法见 docs/TWO_SERVERS.txt；机器目录说明见 docs/INFERENCE_DIRECTORY_4090.txt。',
          '逐任务JSON、初始图和双相机MP4分别在上述 results/ 子目录；总报告为 results/inference_validation.json。']
(ROOT/'docs/INFERENCE_4090.txt').write_text('\n'.join(lines)+'\n')
print(json.dumps(runs,indent=2))
