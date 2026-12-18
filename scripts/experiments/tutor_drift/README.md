# 同一错句两种说法，训练增量究竟学到什么

**2026-12-16 更新。** [7B 正式结果](../../../outputs/pa_opsd/tutor_replay_20261216_r1/7B结果.md) · [复算顺序](REPRODUCE.md) · [数字干预](../../../outputs/pa_opsd/tutor_digit_20261216_r2/约定.md)。下文早期首分歧探针只留档。实际回放用 plus2.py 和 penalty.py，增加真实生成器的重复惩罚，追加两错各半组。数字干预使用 digit.py，核验使用 check_digits.py，展示使用 digit_view.py。credit.py 局部屏蔽训练分数的梯度，positions.py 复用父代前缀做十数字条件检查。各入口均保留独立数据与证据。

复用 [局部回放](../tutor_replay/README.md) 的真实训练轨迹、三稿中段与语言模型缓存。在 43 道训练题内做按题五折的离线实验。第一部分更新语言模型输出层并检验给定前缀的局部偏好；第二部分用已有权重随父代真实贪心前向记录首次分歧。不要将离线读出当作模型准确定位首错或自由生成的效果。

运行资料在 [tutor_drift_20261216_r1](../../../outputs/pa_opsd/tutor_drift_20261216_r1/约定.md)。保留原命名和相邻 tutor_replay_20261216_r1。CPU 代码要求项目 Python、torch、numpy、safetensors，使用既有环境。所有相对路径从 D:/OPSD 开始。复跑创建空目录，先复制约定文件。不得覆盖旧日志。以下为本机完整重算顺序。

~~~powershell
$src='outputs/pa_opsd/tutor_drift_20261216_r1'
$d='outputs/pa_opsd/tutor_drift_check01'
New-Item -ItemType Directory $d
Copy-Item "$src/*约定.md","$src/训练时去偏.md" -Destination $d
$env:CUDA_VISIBLE_DEVICES=''
$env:HF_HUB_OFFLINE='1'
$env:PYTHONUTF8='1'
function Invoke-TutorDrift([string]$Step,[string]$Name,[string]$Params) {
    $task=Start-Process -WindowStyle Hidden -Wait -PassThru -FilePath (Get-Command python).Source -ArgumentList "-X utf8 -u -m scripts.experiments.tutor_drift.$Step $d $Name $Params" -RedirectStandardOutput "$d/$Name.log" -RedirectStandardError "$d/$Name.err"
    if ($task.ExitCode -ne 0) {throw $Name}
}
python -X utf8 -m pytest tests/test_tutor_drift.py tests/test_tutor_trace.py tests/test_tutor_replay.py tests/test_tutor_replay_joint.py -q
Invoke-TutorDrift cv small_short01 'small short'
Invoke-TutorDrift cv small01 'small full'
Invoke-TutorDrift score score01 small01
Invoke-TutorDrift split split01 small01
Invoke-TutorDrift split_stats splitstats01 split01
Invoke-TutorDrift center small01_centershort02 'small01 short'
Invoke-TutorDrift center small01_center02 'small01 full'
Invoke-TutorDrift centerscore centerstats01 'small01 small01_center02'
~~~

cv 只读 train.safetensors 和 input01/train.jsonl。每个 foldN 下 index.json 保存有序行号、训练词表和留出行复核，按种子与方法分别保存梯度、采样、每轮读出和权重。score 输出 held.jsonl、training.jsonl、moves.jsonl、metrics.json。用相同错句的保错改述辅助判断。主读数是修正相对两种错误中变化较大者的对数概率优势变化，含义见约定.md。留出题重现训练稿前文，并未模拟学生输入或后续学习。

split 只对训练后权重做分解，保存每折均值、分数偏置和各变体逐人读出。center 重新从同一次随机初始化训练，保留每折均值与尺度。训练输入强度用双精度核算。每次正式更新前先核对对应前四题的真实短批。需更换为已完成的联合 42 缓存时，运行目录的 series.py 中列出了同样次序，复用原 43 份文本。Windows 采用 hidden.py 将标准输出写到新日志，子进程始终无窗口。正式权重回传校验之前禁止将试跑缓存当作 7B 全量数据。

## 首次改词探针

build.py 复用固定推理包，排除编辑文本，包里只有原 140 人公开输入、模型参数路径和代码。node.py 核对同一实例的 SSH/SCP 无窗口和哈希，stage.py 只上传及禁用 CUDA 后检查入口。当前目录已完成上传。原正式回传 verified.json 成功后，核对实例 ID、用户队列、显存及原权重，再用 hidden.py 和不同日志名顺序启动 runprobe.py smoke 和 full。先验证父代 4 人再运行完整 140 人。启动时逐次检查原 receipt 哈希及运行是否已存在，重复观察同一 PID 不重新训练。trace.py 只读取输出层输入及 logits，父代每个词元必须与旧档吻合。branch.py 独立在 CPU 分析第一次分歧、原位残差和置换对照，保留所有学生。验证后可用 Invoke-TutorDrift branch 独立重算，输入目录为已回传的 smoke 或 full。原始提示与预测诊断始终固定。没有语义裁判接口。
