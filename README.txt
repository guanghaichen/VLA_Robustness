π0.5 / LIBERO-Plus 课题工作区
训练：3090_wulin:/data/wulin/uu/2
推理：4090:/media/asus/1070ecbd-49b3-49fc-a60e-1a5d109d9f55/cgh/VLA_Robustness
代码仓库：git@github.com:guanghaichen/VLA_Robustness.git
双机用法及同步说明：docs/TWO_SERVERS.txt

进入环境
  ssh 3090_wulin
  cd /data/wulin/uu/2
  source scripts/env.sh

Conda 环境名：uu（Python 3.11.18）。代码以 editable 方式安装。
主要版本：JAX 0.5.3、PyTorch 2.7.1、NumPy 1.26.4、MuJoCo 3.2.3、robosuite 1.4.1。
机器参数在 configs/local/machine.sh，3090 默认 GPU 2，4090 默认 GPU 0。
在 3090 切换整条推理链路可使用：
  CUDA_VISIBLE_DEVICES=3 MUJOCO_EGL_DEVICE_ID=3 bash scripts/eval_camera.sh
环境、训练与评测验证记录见 results/ 和 logs/。短程验证不代表训练收敛或全量 benchmark 成绩。

目录约定
  code/         固定版本的 OpenPI、LIBERO、LIBERO-Plus 源码（按机器角色安装）
  models/       官方 pi05_base / pi05_libero 原始权重，不写训练产物
  data/         真实 LIBERO LeRobot 数据；训练验证子集的说明与 episode 清单
  assets/       LIBERO-Plus 官方资源、原始 ZIP、本地原生库、训练归一化资源
  configs/      环境锁定文件、LIBERO 路径配置、训练 episode 清单
  scripts/      本课题训练、推理、下载与验证入口
  checkpoints/  微调 checkpoint（包含优化器状态与归一化统计）
  logs/         安装、下载、训练、推理日志
  results/      环境检查、camera 结果 JSON、PNG、MP4
  cache/        Hugging Face、OpenPI、uv、JAX、Numba 等缓存
  tmp/          临时文件；docs/ 保存源码补丁与复现信息

微调训练
  bash scripts/train_smoke.sh --steps 20 --exp-name my_lora_run --init pi05_base

这是 JAX π0.5 LoRA：语言主干和动作专家使用 LoRA，视觉编码器冻结，关闭 EMA，
batch size=1，action horizon=10，输出 LIBERO 7 维动作。使用真实图像、语言和动作数据。
默认子集为 40 个任务各一条示范，共 6,632 帧；configs/train_episodes.json 精确记录 episode。
归一化统计使用官方 pi05_libero 的完整 LIBERO 统计，并复制进训练 checkpoint。
--init pi05_libero 可以从官方 LIBERO expert 权重继续微调。

断点续训（--steps 是目标总步数）
  bash scripts/train_smoke.sh --steps 22 --exp-name my_lora_run --init pi05_base --resume

正式微调入口（需要先下载全数据；尚未承诺模型收敛或成功率）
  python scripts/download_dataset.py --full
  UU_FULL_DATASET=1 bash scripts/train_smoke.sh --steps 30000 --exp-name libero_lora_full \
      --init pi05_base --batch-size 1 --warmup-steps 1000 --learning-rate 5e-5

原版 LIBERO 代表性闭环推理（推理机已安装原版代码）
  bash scripts/eval_libero.sh libero --out results/libero_pretrained_new

Plus camera 代表性闭环推理
  bash scripts/eval_camera.sh --out results/camera_pretrained_new

默认从四个 LIBERO-Plus 任务集各选一个 camera 扰动实例，覆盖不同难度。
只筛选官方 task_classification.json 中 category=Camera Viewpoints 的任务；不使用原版
LIBERO 替代扰动场景。每任务一次 rollout，seed=10000，等待物体稳定 30 步，
spatial/object/goal 最多 600 步、libero_10 最多 700 步；每 5 步重新规划，去噪 10 步。
支持 --suites libero_spatial --max-tasks 1 --max-steps 20 做更短的链路检查。
每次推理校验动作 shape=(10,7) 且数值有限，保存任务清单、初始画面、双相机视频和 JSON。

使用微调 checkpoint（将路径换成实际 checkpoint 子目录，保留 --lora）
  bash scripts/eval_camera.sh --lora \
      --checkpoint checkpoints/pi05_libero_lora_uu/smoke_libero/21 \
      --suites libero_spatial --max-tasks 1 --out results/camera_finetuned_new

全量 camera 评测入口（共 1599 个任务，运行时间较长）
  bash scripts/eval_camera.sh --all --out results/camera_all_new
  # 微调权重同样追加 --lora --checkpoint <path>

输出目录已经有 episodes.jsonl 时会拒绝覆盖，请为新实验指定新的 --out。
summary.json 的 full_camera_benchmark 字段区分代表性检查与全量结果。

WebSocket 推理服务（仅在需要分离模型与环境进程时启动）
  source scripts/env.sh
  python scripts/serve_uu.py --host 127.0.0.1 --port 8002
  # 微调权重追加 --lora --checkpoint <path>

来源与版本
  OpenPI: https://github.com/Physical-Intelligence/openpi
    commit 215abfb217dbac7d5f1273282331b9b1866c0479
  LIBERO: https://github.com/Lifelong-Robot-Learning/LIBERO
    commit f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
  LIBERO-Plus: https://github.com/sylvestf/LIBERO-plus
    commit 4976dc30028e805ff8094b55501d532c48fec182
  LeRobot: OpenPI 官方锁定 commit 0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
  数据：https://huggingface.co/datasets/physical-intelligence/libero
  权重原始来源：gs://openpi-assets/checkpoints/pi05_base 和 pi05_libero
  下载优先使用魔搭传输镜像，hf-mirror/GCS 作为后备；每个权重文件校验官方 GCS 大小和 CRC32C；提供 MD5 的对象另行校验 MD5。
  传输镜像：wmhchMS/pi05-libero-offcial、hairuoliu/pi05_base。
  LIBERO-Plus assets.zip 校验官方 LFS SHA256：
    96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf

源码兼容修改
  docs/openpi.patch：将训练脚本硬编码的 JAX 缓存改为读取课题缓存路径。
  docs/libero-plus.patch：PyTorch 2.7 加载官方可信初始状态时显式 weights_only=False。
  LIBERO_CONFIG_PATH 独立设置，不改已有 ~/.libero/config.yaml。
  ImageMagick 及缺失原生依赖放在 assets/system，无需修改系统软件。
  assets/nvidia-egl 中隔离匹配当前驱动 570.133.07 的 EGL 用户态库，避免系统 535 库冲突。
  scripts/uu_config.py 适配旧版 LeRobot 的子集 episode 边界索引，不改原始数据或 site-packages。
  assets/compiler-runtime 仅提供所需 C++ 运行库，避免将整个 conda lib 注入系统命令。
  独立服务先加载 Arrow，再加载 OpenPI 原生模块，已验证 WebSocket 请求与动作返回。

3090 的 2026-11-27 实际验收结果
  π0.5 base 起点 LoRA：20 步，checkpoint 在 smoke_base/19；600 步 camera 闭环无异常，任务未成功。
  LIBERO expert 起点 LoRA：20 步 + 续训 2 步，checkpoint 在 smoke_libero/21；camera 任务 1/1 成功。
  官方 LIBERO expert：四个任务集代表性 camera 测试 3/4 成功。
  使用场景原始语言指令，避免把文件名附带的相机参数作为模型输入。
  这属于真实数据短程验证，尚未跑 30,000 步收敛训练或全部 1,599 个 camera 任务。
  详细结果见 docs/VALIDATION.txt 与 results/validation_summary.json。
  新实验请使用新的 --exp-name；保留现有目录时使用 --resume，不覆盖验证 checkpoint。

4090 的 2026-11-28 实际验收结果
  原版 LIBERO：四个 suite 各一个任务，3/4 成功，四个闭环均无异常。
  Plus camera：四个 suite 各一个相机扰动任务，4/4 成功，四个闭环均无异常。
  3090 expert 起点短程 LoRA（22步）：跨机同步后 camera 1/1 成功。
  传输约82.5MB参数更新，在4090复用官方底座重建；全部71组BF16推理参数与3090逐项一致。
  稳态动作块推理中位数约74–78ms，输出shape=(10,7)，每5步重新规划；不包含首次调用。
  这些是代表性链路检查，不是完整benchmark成绩或收敛训练结果。
  详细验收见 docs/INFERENCE_4090.txt、results/inference_validation.json。
  4090各文件夹说明见 docs/INFERENCE_DIRECTORY_4090.txt；双机操作见 docs/TWO_SERVERS.txt。

统一环境与原版LIBERO正式评测（2026-11-29）
  两机都使用原有uu环境，仿真版本按configs/simulation_versions.json固定。
  本次取消并删除了临时uu_libero环境；没有另建训练/推理环境。
  上一节2026-11-27/28的验证结果是历史记录，其原仿真依赖2.3.7/1.4.0保留在当时结果JSON内。
  环境资料核对及84.4%基线证据范围见docs/ENVIRONMENT_AUDIT_20261129.txt。
  正式原版LIBERO（40任务x50回合）：
    bash scripts/eval_libero_benchmark.sh --out results/my_libero_2000
  中断后同一命令追加--resume，按任务边界恢复并保留中断尝试。
  使用官方Task.language、seed7、等待10步、replan5、NFE10和原版suite步数上限。
  今后默认不保存视频，仅保留JSON、统计和日志；明确需要时再传--video-mode all。
  小样本/Plus camera入口保存视频需明确追加--save-video。
  已启动的20261129_192048任务保持原先失败回合与每任务首回合的视频配置。
  episodes.jsonl保存全部回合，progress.json实时进度，summary.json仅在所有唯一回合完成后生成。
