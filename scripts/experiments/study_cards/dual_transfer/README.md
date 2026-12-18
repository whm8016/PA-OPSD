# 在其他训练来源复验双模型选稿

[预案](../../../../outputs/pa_opsd/dual_transfer_20261216_r1/预案.md) · [结果](../../../../outputs/pa_opsd/dual_transfer_20261216_r1/结果.md) · [审阅](../../../../outputs/pa_opsd/dual_transfer_20261216_r1/审阅.md) · [按人核对](../../../../outputs/pa_opsd/dual_transfer_20261216_r1/view01/来源与原稿.html)

沿用相邻 dual_read 的冻结数学和教学模型、三参数选择器、词元和历史输入，另需 order_consistency、citation_prefix、citation_swap 全套已归档的 7B 回答、权重和原始评分，按 pack.py 中 FOLDERS 指定。仅本地 CPU，保留源码、训练划分及完整评分失败。只打开先前核验过的官方评分结果。没有接口调用、GPU 或写作更新。需 Python、NumPy、SciPy、PyTorch、tokenizers、accelerate、transformers 和已缓存的两套 1.5B 权重，依赖同上轮。

从仓库根执行。复跑前把 pack.py 的 BASE 改为未使用的同级路径，复制预案。各阶段名固定，下列命令前缀为 `python -X utf8 -u -m scripts.experiments.study_cards.dual_transfer.`，点号后紧接模块名。开启 Python 断言，隐藏启动并分别存标准输出和错误。设置 CUDA_VISIBLE_DEVICES=-1、HF_HUB_OFFLINE=1、TOKENIZERS_PARALLELISM=false、OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=10、ONEDNN_PRIMITIVE_CACHE_CAPACITY=16 和 DNNL_PRIMITIVE_CACHE_CAPACITY=16。先检查目标卷剩余空间，两个模型顺序运行。

~~~text
pack pack01
readout math math01
readout ped ped02
freeze freeze01
score score02
audit audit02
source_test source01
check_source check_source01
view view01
~~~

pack 核对实际提示、权重和生成上限。readout 先对七份短批复算，再跑纯文字候选。freeze 对每个候选集合输出决策以及反向枚举同文来源的敏感性。score 以原评分协议和指纹绑定，保存逐人回执、汇总、学生内相关差值和备选稿对。audit 独立算秩并复核分差。source_test 和 check_source 为事后来源比例对照及旧池复算。view 导出静态交互 HTML。测试使用 `python -m unittest discover -s tests -p test_dual_transfer.py`。首次教学前向、早期统计与修订记录见审阅。
