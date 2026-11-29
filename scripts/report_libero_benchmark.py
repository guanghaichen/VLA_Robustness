"""Audit all 2000 unique rollouts before writing the final LIBERO report."""
import argparse
import collections
import datetime
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
LIMITS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}
REFERENCE = {'libero_spatial': 98.8, 'libero_object': 98.2, 'libero_goal': 98., 'libero_10': 92.4}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--doc', type=Path, default=ROOT/'docs/LIBERO_2000_RESULT_20261129.txt')
    args = parser.parse_args()
    out = args.out.resolve()
    summary = json.loads((out/'summary.json').read_text())
    config = json.loads((out/'run_config.json').read_text())
    weights = json.loads((out/'weights_verification.json').read_text())
    rows = [json.loads(line) for line in (out/'episodes.jsonl').read_text().splitlines()]
    assert summary['complete'] and summary['full_libero_2000'] and summary['errors']==0
    expected = {(s,t,e) for s in LIMITS for t in range(10) for e in range(50)}
    actual = [(r['suite'],r['task_index'],r['trial_index']) for r in rows]
    assert len(rows)==len(set(actual))==len(expected)==2000 and set(actual)==expected
    assert weights['all_verified'] and len(weights['files'])==16
    assert all(r['crc32c_verified'] for r in weights['files'])
    assert sum(r['md5_verified'] for r in weights['files'])==10
    original_states = {(r['suite'],r['task_index']): r for r in json.loads((out/'initial_states_preflight.json').read_text())}
    tasks = []
    for suite in LIMITS:
        for task in range(10):
            task_dir = out/suite/f'task_{task:02d}'
            complete = json.loads((task_dir/'complete.json').read_text())
            task_rows = [r for r in rows if r['suite']==suite and r['task_index']==task]
            assert sorted(task_rows,key=lambda r:r['trial_index'])==complete['episodes']
            attempt = out/task_rows[0]['attempt']
            settings = json.loads((attempt/'task_config.json').read_text())
            assert settings['selected_initial_states_sha256']==original_states[(suite,task)]['initial_states_sha256']
            tasks.append({'suite':suite,'task_index':task,'name':task_rows[0]['task_name'],
                          'successes':sum(r['success'] for r in task_rows),'total':50})
    for row in rows:
        assert row['error'] is None and row['action_shape']==[10,7]
        assert row['initial_state_index']==row['trial_index']
        assert 1 <= row['steps'] <= LIMITS[row['suite']]
        assert row['policy_calls']==math.ceil(row['steps']/5)
        assert len(row['inference_seconds'])==row['policy_calls']
        assert all(math.isfinite(x) and x>=0 for x in row['inference_seconds'])
        assert len(row['first_actions'])==10 and all(len(a)==7 for a in row['first_actions'])
        assert all(math.isfinite(x) for a in row['first_actions'] for x in a)
        if config['protocol']['video_mode']!='none' and (not row['success'] or row['trial_index']==0):
            assert row['video'] and (out/row['video']).stat().st_size>0
    results = []
    for suite in LIMITS:
        subset = [r for r in rows if r['suite']==suite]
        assert len(subset)==500
        successes=sum(r['success'] for r in subset)
        rate=100*successes/500
        assert summary['per_suite'][suite]['successes']==successes
        latencies=[v for r in subset for v in r['inference_seconds'][1:]]
        results.append({'suite':suite,'successes':successes,'total':500,'success_rate_percent':rate,
                        'official_reference_percent':REFERENCE[suite],'difference_percentage_points':round(rate-REFERENCE[suite],4),
                        'policy_calls':sum(r['policy_calls'] for r in subset),
                        'median_warm_inference_seconds':statistics.median(latencies)})
    total=sum(r['success'] for r in rows)
    assert total==summary['successes']
    report={'run_id':out.name,'out':str(out),'valid_complete_2000':True,'unique_episodes':2000,
            'successes':total,'success_rate_percent':100*total/2000,'official_reference_percent':96.85,
            'difference_percentage_points':round(100*total/2000-96.85,4),'results':results,'tasks':tasks,
            'saved_videos':sum(bool(r['video']) for r in rows),'policy_calls':sum(r['policy_calls'] for r in rows),
            'protocol':config['protocol'],'project_commit':config['project_commit'],
            'checks':{'all_expected_initial_states_once':True,'40_complete_task_records_match':True,
                      'all_recorded_action_chunks_finite':True,'all_episode_errors_zero':True,
                      'all_required_videos_exist':True,'all_16_weight_files_crc32c_verified':True},
            'generated_at':datetime.datetime.now().isoformat(),
            'limitations':['Official legacy simulator client used Python3.8/NumPy1.22.4; this project uses a shared Python3.11/NumPy1.26.4 uu environment.',
                          'Policy noise stream starts from key0 independently for each suite. Exact reference run RNG lifetime was not separately published.',
                          'This is original LIBERO, not LIBERO-Plus; no Plus robustness score is inferred.']}
    (out/'validated_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    lines=['原版LIBERO 2000回合复现验收（2026-11-29）',f'结果目录：{out}',
           '机器：4090；模型：官方pi05_libero；未追加训练或微调。',
           '两机均使用既有uu，MuJoCo3.2.3、robosuite1.4.1、NumPy1.26.4。',
           f"运行代码提交：{config['project_commit']}",'']
    for result in results:
        lines.append(f"{result['suite']}：{result['successes']}/500，成功率{result['success_rate_percent']:.2f}%；官方参考{result['official_reference_percent']:.2f}%，差{result['difference_percentage_points']:+.2f}个百分点。")
    lines += [f'总体：{total}/2000，成功率{100*total/2000:.2f}%；官方参考96.85%，差{100*total/2000-96.85:+.2f}个百分点。','',
              '完整性：40任务x50个发布初始状态的唯一键恰好2000个，无缺漏、重复或运行异常。',
              '核对每任务完成记录、全部动作形状/有限值检查、策略调用次数、初始状态SHA256和必需视频。',
              '16个权重对象均通过GCS大小/CRC32C核验；有MD5的10个对象另行校验。',
              f"保存视频：{report['saved_videos']}个；策略调用：{report['policy_calls']}次。",'',
              '协议：seed7，等待10步，replan5，NFE10，action10x7；各suite上限220/280/300/520步。',
              '原版Task.language，两路图像旋转180度，PIL双线性pad224；每suite独立policy key0，suite内连续。',
              '环境差异：官方原始客户端Python3.8/NumPy1.22.4；本项目按统一环境要求保留Python3.11/NumPy1.26.4。',
              '本结果为原版LIBERO成绩，不代表Plus。84.4%文献环境的已知/未知项见docs/ENVIRONMENT_AUDIT_20261129.txt。',
              '逐任务细节、环境全量版本、原始回合记录和视频保留在结果目录；validated_report.json为完整审计结果。']
    args.doc.parent.mkdir(parents=True,exist_ok=True)
    args.doc.write_text('\n'.join(lines)+'\n')
    print(json.dumps({'successes':total,'total':2000,'success_rate_percent':report['success_rate_percent'],'results':results},indent=2))


if __name__=='__main__':
    main()
