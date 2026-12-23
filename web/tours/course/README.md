# 第二至第六阶段交互演示

每个阶段导出一个独立的 HTML 文件。每章从一个具体问题开始，用同一张图比较几种条件。主线只在读者操作时前进，图下的刻度可以回看状态或改变参数。「原理与自测」提供当前计算的依据及对应章节的练习。

| 阶段 | 离线文件 | 可以试试 |
| --- | --- | --- |
| 模型结构 | `models.html` | 在「位置与旋转」里一起平移两根指针，再改变它们的距离，比较夹角与点积。 |
| 规模化训练 | `train.html` | 在「流水线排程」里对比 GPipe 与 1F1B，数出留存激活和空闲槽。 |
| 任务适配 | `finetune.html` | 在「偏好优化 DPO」里试试好回答的概率下降时，损失能否继续下降。 |
| 推理部署 | `infer.html` | 在「KV 缓存与分页」里用三个不连续的物理页接收一条新请求。 |
| Agent | `agent.html` | 从「一次行动闭环」进入「证据链」，再模拟回执丢失后重试。 |

图中使用可复算的小例子。训练曲线、网络耗时、请求和工具回执为教学模拟。精确测量与工程实现见对应章节。浏览器里的操作不会调用模型、工具或写入真实服务。原题按阶段在构建期从课程题库选取，公式编译成 MathML，离线使用无需下载资源。

## 图形参考

以下资料用于研究怎样画清楚机制。演示采用本项目的中文例子与手写 SVG，所有图形均在本地生成。

- [MIT 的分组查询注意力交互图](https://zardini.mit.edu/diagrams/grouped-query-attention/)和 [Hugging Face 的 MoE 图解](https://huggingface.co/blog/moe)分别启发了共享连线与稀疏路由。前者固定左侧查询数量，后者用线宽表示入选后的相对权重。
- [Diffusion Meets Flow Matching](https://diffusionflow.github.io/)展示了生成路径。这里用固定噪声、目标图案与插值系数展示已知端点的路径，真实网络还要估计方向。
- [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)和[环形归约交互演示](https://10605.github.io/viz/allreduce-ring.html)用于对照流水线时序与分块传递。训练章节把留存份数放在时间轴下方，环上只跟踪一个分块。
- [LoRA 原论文图 1](https://arxiv.org/pdf/2106.09685#page=1)呈现了冻结主路与可训练旁路。[RLHF 图解](https://huggingface.co/blog/rlhf)和[组内相对优势示例](https://huggingface.co/learn/llm-course/chapter12/3)用于对照偏好、奖励与更新三个步骤。
- [vLLM 的分页示意图](https://vllm.ai/blog/2023-06-20-vllm)和[连续批处理图解](https://huggingface.co/blog/continuous_batching)分别用于对照逻辑页与物理页映射、序列退出后新请求的加入时机。
- [Anthropic 的工作流与 Agent 图解](https://www.anthropic.com/research/building-effective-agents)和[Vespa 的近邻图可视化](https://blog.vespa.ai/exploring-hierarchical-navigable-small-world/)启发了消息轨迹、并行委派和向量图寻路。图中只追踪一次任务或一条候选路径。

## 维护与验证

在 web 目录运行以下命令。最后一行需要本机预览服务、Playwright 和 Chrome。可通过 --base 指向已有的生产预览，或通过 --dist 指定离线构建目录。

```sh
npm run check:tours
npm run build
npm run check:bundle
python scripts/check-course-ui.py --channel chrome --all
```

- 站点章节顺序来自 [chapterGroups.js](../../src/data/chapterGroups.js)。[episodes.js](../../src/data/episodes.js) 只登记入口。分镜按课程路由名写在对应阶段的 JS 文件中，独立打包。
- 用 lesson 登记章节，用 exp 登记问题、步骤名、引导语、绘图函数和原理。绘图函数返回图形、结论及可选计算说明。可选的 dial 描述独立实验参数。例子见 [models.js](models.js) 的位置旋转与 [train.js](train.js) 的显存分片。
- 站内链接使用 `#/demo?episode=train&scene=train-memory&step=4`，离线使用 `train.html#train-memory/4`。步号从 1 开始。链接定位步骤，手动输入的实验值留在当前会话，在总览与展开之间共享。
- [check-course.mjs](../../scripts/check-course.mjs) 会核对逐章覆盖和关键数值。[check-course-ui.py](../../scripts/check-course-ui.py) 检查文字边界、手机布局、离线操作、参数与站内导航。
