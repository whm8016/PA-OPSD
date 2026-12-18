# LongTutor 导师错句的局部回放

7B 已完成的结果和复核见 [正式报告](../../../outputs/pa_opsd/tutor_replay_20261216_r1/7B结果.md)、[审阅](../../../outputs/pa_opsd/tutor_replay_20261216_r1/7B审阅.md) 和 [五组复算](../tutor_drift/REPRODUCE.md)。正式回传后使用 verify2.py 以避免同目录 queue.py 覆盖标准库。新增分析只用于离线复查，未使用新语义裁判。

本地复验 [实验目录](../../../outputs/pa_opsd/tutor_replay_20261216_r1/结果.md)。真实训练轨迹来自联合 42 的训练过程，开发错稿来自最终联合 42。CPU 模型是 Qwen2.5-0.5B-Instruct 固定修订 7ae557604adf67be50417f59c2c2f167def9a775。7B 北邮复验入口为 joint.py，使用现有联合 42 和 4 位基座。两个主干分开报。训练启动前请读 [约定](../../../outputs/pa_opsd/tutor_replay_20261216_r1/训练约定.md) 和 [审阅](../../../outputs/pa_opsd/tutor_replay_20261216_r1/审阅.md)。

## 本机复算

从 D:/OPSD 启动，固定 Python 环境及离线模型缓存。下面以新目录为例。保留首次运行的 input01、short01、full01、fitshort01、fit01 和 sham01 命名以便校验。模型计算过程请在 Windows 使用隐藏进程，按顺序核验退出状态。正式跑之前先核验短批更新、用例测试和四人生成结果。对照运行互不续训。除已存在的归档，按阶段各开新输出路径，失败亦保留。原始完整前向缓存约占 560 MB，不重复下载模型。

~~~powershell
$env:HF_HUB_OFFLINE='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:TOKENIZERS_PARALLELISM='false'
$env:PYTHONUTF8='1'
$old='outputs/pa_opsd/tutor_replay_20261216_r1'
$a='outputs/pa_opsd/tutor_replay_check01'
New-Item -ItemType Directory $a
Copy-Item "$old/*约定.md","$old/预案.md" -Destination $a
$m='scripts.experiments.tutor_replay'
function Invoke-TutorReplay([string]$Step,[string]$Folder,[string]$Extra='') {
    $job=Start-Process -FilePath (Get-Command python).Source -WindowStyle Hidden -Wait -PassThru -ArgumentList "-X utf8 -u -m $m.$Step $a $Folder $Extra" -RedirectStandardOutput "$a/$Folder.log" -RedirectStandardError "$a/$Folder.err"
    if ($job.ExitCode -ne 0) { throw $Folder }
}
python -X utf8 -m "$m.prepare" "$a/input01"
python -X utf8 -m pytest -q tests/test_tutor_replay.py tests/test_tutor_replay_joint.py
Invoke-TutorReplay cache short01 short
Invoke-TutorReplay fit fitshort01 'short01 short'
Invoke-TutorReplay cache full01 full
Invoke-TutorReplay fit fit01 'full01 full'
python -X utf8 -m "$m.report" "$a/fit01" "$a/report02"
Invoke-TutorReplay sham sham01
Invoke-TutorReplay contrast contrast01
Invoke-TutorReplay free genshort01 short
Invoke-TutorReplay verify verifyshort01 genshort01
Invoke-TutorReplay free gen01 full
Invoke-TutorReplay verify verify01 gen01
~~~

prepare 从固定 420 人的历史训练档案和固定 140 人的开发档案取回原始文本与公开输入，加载 data/pa_opsd/tutor_patch_20261216 的 train.json、changes.json。edit 顺序为原错、修正、保错改述。cache 只计算冻结的状态。fit 对训练侧 43 份逐步更新稀疏输出层，开发侧 38 份只读。sham 交换训练目标，供反证使用。report 和 contrast 逐人配对，并按题聚簇。free 使用公开题面和学情，无原稿。verify 保留全分母、去重错稿供隐藏组名审阅，外置诊断四分类仅作离线复核。新输出不能自动套用原来的数学标签。无新裁判接口调用。

归档的隐藏核算结果为 核算.json，和 verify01/blind.jsonl 一一对应。对这次运行可用 python -m scripts.experiments.tutor_replay.audit_free 运行根目录 新结果目录名 重新合并，view 模块使用同样参数从 free01 生成 HTML。先核实 blind.jsonl 文本与次序相同。

## 北邮 7B

运行目录中 build.py 从 plan_bridge_20261216_r1/train.tgz 提取已核验的依赖，包含 7B 固定基座校验、420/140 对应清单中的选定文本和 140 份用户输入。先检查接入指南和原队列，按当时实例重新核对端口、公钥、GPU 身份和工作负载。node.py 执行 SSH/SCP 无窗口验证和只读状态查询。使用 hidden.py 加新的日志名启动每一步。transfer.py 仅供本次实例。新实例必须更新它的连接参数、原队列检查和产物位置。不得依据本机测试跳过 GPU 短批。

本次已由 stage.py 上传完成并在禁用 CUDA 的环境中验证导入，不能重复创建同名目录。核对当前实例独占后，依次执行 transfer.py 的 launch smoke、status smoke、return smoke，核对返回的 receipt、verified.json 和 offline/verified.json。确认真实一步更新、旧模型逐词复现和评分核对后，再以 formal 代替 smoke 执行同样操作。内部入口 bash run.sh smoke 或 formal。正式部署回传 ce、fixed、live 和原模型同一 140 人记录。后续数学检查须保留无图 86 人全部分母并先隐藏组名。不要部署反向监督的模型。
