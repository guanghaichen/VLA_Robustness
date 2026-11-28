import json
import math
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]

def training(logs, total, checkpoint):
    rows = []
    for log in logs:
        text = (ROOT / 'logs' / log).read_text().replace('\r', '')
        assert 'UU_TRAIN_COMPLETE' in text, log
        for step, grad, loss, norm in re.findall(r'Step (\d+): grad_norm=([\d.e+\-]+), loss=([\d.e+\-]+), param_norm=([\d.e+\-]+)', text):
            row = dict(step=int(step), grad_norm=float(grad), loss=float(loss), param_norm=float(norm))
            assert all(math.isfinite(row[k]) for k in ('grad_norm', 'loss', 'param_norm'))
            rows.append(row)
    assert [r['step'] for r in rows] == list(range(total)), rows
    path = ROOT / checkpoint
    assert all((path / k).exists() for k in ('params', 'train_state', 'assets'))
    return {'ok': True, 'steps': total, 'checkpoint': str(path), 'metrics': rows, 'logs': logs}

def camera(folder):
    path = ROOT / 'results' / folder
    result = json.loads((path / 'summary.json').read_text())
    assert result['pipeline_ok'] and not result['render_only']
    episodes = [json.loads(s) for s in (path / 'episodes.jsonl').read_text().splitlines()]
    assert len(episodes) == result['total']
    for item in episodes:
        assert item['error'] is None and item['action_shape'] == [10, 7]
        video = Path(item['video'])
        if not video.is_absolute():
            video = ROOT / video
        assert video.is_file()
        assert 'view_' not in item['prompt'] and 'initstate' not in item['prompt']
    result['episodes'] = [{k: ep[k] for k in ('suite', 'id', 'difficulty_level', 'prompt', 'success', 'steps', 'policy_calls', 'video')} for ep in episodes]
    return result

download_log = (ROOT / 'logs/download_weights_modelscope.log').read_text()
assert 'ALL_WEIGHTS_COMPLETE' in download_log
models = {}
for name in ('pi05_base', 'pi05_libero'):
    items = json.loads((ROOT / 'configs/sources' / f'gcs_{name}.json').read_text())['items']
    for item in items:
        path = ROOT / 'models' / item['name'].removeprefix('checkpoints/')
        assert path.is_file() and path.stat().st_size == int(item['size']), str(path)
    models[name] = {'files': len(items), 'bytes': sum(int(x['size']) for x in items),
                    'official_md5_verified_during_download': True}

result = {'date': '2026-11-27', 'server': '3090_wulin', 'root': str(ROOT), 'conda_environment': 'uu',
          'environment': json.loads((ROOT / 'results/environment.json').read_text()),
          'data': json.loads((ROOT / 'results/data_check.json').read_text()),
          'models': models,
          'libero_expert_lora': training(['train_smoke_libero.log', 'train_resume_libero.log'], 22, 'checkpoints/pi05_libero_lora_uu/smoke_libero/21'),
          'base_lora': training(['train_smoke_base.log'], 20, 'checkpoints/pi05_libero_lora_uu/smoke_base/19'),
          'camera_pretrained': camera('camera_pretrained'),
          'camera_finetuned_libero': camera('camera_finetuned_libero'),
          'camera_finetuned_base': camera('camera_finetuned_base'),
          'websocket': json.loads((ROOT / 'results/websocket_check.json').read_text()),
          'scope': 'Real-data smoke training and representative camera rollouts; not a converged 30k-step run or all 1599 camera tasks.'}
assert result['websocket']['websocket_ok']
(ROOT / 'results/validation_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
report = '''验收记录（2026-11-27）
服务器：3090_wulin
目录：/data/wulin/uu/2
环境：uu（Python 3.11.18 / JAX 0.5.3 / PyTorch 2.7.1）

已完成：
1. 环境兼容检查：234 个包兼容；3090 GPU BF16 运算与离屏渲染通过。
2. π0.5 base 与 LIBERO expert 原始权重齐全，逐文件核对官方大小与 MD5。
3. LIBERO-Plus 完整 assets.zip 通过官方 SHA256，资源已解压整理。
4. 真实训练数据：40 个任务各一条示范，共 6,632 帧。
5. LIBERO expert 起点 LoRA：20 步 + 恢复模型/优化器后续训 2 步，共 22 步。
   checkpoint：checkpoints/pi05_libero_lora_uu/smoke_libero/21
6. π0.5 base 起点 LoRA：20 步。
   checkpoint：checkpoints/pi05_libero_lora_uu/smoke_base/19
7. 两个微调 checkpoint 均已保存、重新加载，并用于真实 camera 扰动闭环。
8. WebSocket 独立服务与客户端通过，真实示范输入返回有限的 (10,7) 动作。

按场景原始指令、每任务一次 rollout 的最终 camera 结果：
  官方 LIBERO expert：四个任务集的代表性任务，成功 3/4。
    spatial 609：成功，103 步；object 648：成功，168 步。
    goal 692：成功，118 步；libero_10 689：700 步上限，未成功。
  LIBERO expert 微调 22 步：spatial 609 成功，74 步（1/1）。
  base 微调 20 步：spatial 609 达到 600 步上限，未成功（0/1）；推理链路无异常。

这些是短程链路验证，不代表模型已训练收敛，也不是全部 1,599 个 camera 任务的成绩。
results/diagnostics 内保留早期“文件名附带相机参数”的诊断试跑；最终结果使用
results/camera_pretrained、camera_finetuned_libero、camera_finetuned_base。

训练、续训、代表性推理、全量 camera 与全数据下载命令见项目 README.txt。
完整指标和日志索引见 results/validation_summary.json；每次 rollout 的视频在对应 results 子目录。
'''
(ROOT / 'docs/VALIDATION.txt').write_text(report)
print('VALIDATION_SUMMARY_OK', ROOT / 'results/validation_summary.json')
