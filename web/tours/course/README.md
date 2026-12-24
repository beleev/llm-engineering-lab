# 从写出 hello，到准时提醒我带伞

每个阶段导出一个独立 HTML。打开阶段总览，按动作按钮推进故事，随时可退回上一步重选。「深入原理」解释当前画面里的计算，并列出可以动手的技术实验。实验结束后回到原来的故事进度。从正文进入时，演示只播放对应章节。

阶段总览在标题下先给出「本章一句话」，展开导读可查学习目标和代码。点「完整章节」可在新标签页查看原文。跳幕和实验入口在演示里的「目录与实验」。

六个阶段都默认显示「本步讲解」。「连续阅读」支持翻页定位原文和滚动原文定位画面。「只看演示」让画面占满内容区。切换读法会保留步骤和已选条件。窄屏先看图，再向下读讲解。

场景由读者手动推进。可以直接点图中的旋钮、照片、回答或手机，也可以用下方选项做同样的操作。切换步骤时，同一个物体会移动到下一个位置。开启系统的「减少动态效果」后，直接显示计算结果。

| 阶段 | 离线文件 | 故事幕数 | 可以试试 |
| --- | --- | ---: | --- |
| 模型基础 | `basic.html` | 6 | 从 e 的注意力份额跟到它的加权贡献，再试着调整 o 的分数。 |
| 模型结构 | `models.html` | 7 | 把水珠从窗上移到冷饮杯上，再问该带什么。 |
| 规模化训练 | `train.html` | 8 | 依次拆分更新记录、梯度和权重，再看四张卡怎样拼回当前层。 |
| 微调与对齐 | `finetune.html` | 7 | 比较两种回答，把「有雨」换成「无雨」，最后撤掉预报。 |
| 推理与部署 | `infer.html` | 8 | 每页选 8 格，等小红离开，再看小夏能否借用小明的页。 |
| Agent 应用 | `agent.html` | 8 | 让写入成功但丢失回执，再对照不同重试方式下的日历。 |

在「目录与实验」中可以直接跳幕、打开独立支线或按编号查找技术章。主线上 33 章，随幕深入 29 章，支线 58 章。同一章可以支撑连续几幕，只统计一次。独立实验可以采用更小的对照例子，练习和故事分别保存输入。离线文件可以直接打开，站内版本还可以从结尾前往下一阶段。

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

在 web 目录运行以下命令。浏览器检查需要本机预览服务、Playwright 和 Chrome。可通过 --base 指向已有的生产预览，或通过 --dist 指定离线构建目录。

```sh
npm run check:tours
npm run build
npm run check:bundle
python scripts/check-story-ui.py --channel chrome
python scripts/check-basic-ui.py --channel chrome
python scripts/check-course-ui.py --channel chrome --all
```

- [atlas.js](../story/atlas.js) 记录六个阶段的故事、章节关联和支线顺序。每一幕的第一项是主讲，其余是可选深入。对应阶段的分镜函数用当前选择重新计算画面，[player.js](../story/player.js) 负责导航和返回。每个 HTML 只打包本阶段的内容。
- [art.js](../story/art.js) 定义通用道具，分镜用 `part` 标识同一件物体，用 `tap` 关联当前步骤的选项编号。添加步骤后同步调整正文索引，再运行 `npm run build:tours` 和 `python scripts/capture-recaps.py --channel chrome` 刷新回看图。
- [tourReading.js](../../src/data/tourReading.js) 按幕和幕内步匹配正文要点，切换分支后仍按幕定位。主线实验按步骤匹配，其他独立实验从本章导读开始。多个步骤共用一个要点时，按原文的自然段分开。正文复用各阶段数据及五个手写章节的导读，代码可按需展开。独立 HTML 继续保留原有的原理与实验。
- [check-story.mjs](../../scripts/check-story.mjs) 检查路线、各选项的后果和关键数值。[check-story-ui.py](../../scripts/check-story-ui.py) 遍历主线、深入入口和支线，并检查内嵌与展开、跨阶段跳转和拒绝授权的分支。
- 站点章节顺序来自 [chapterGroups.js](../../src/data/chapterGroups.js)。[episodes.js](../../src/data/episodes.js) 只登记入口。分镜按课程路由名写在对应阶段的 JS 文件中，独立打包。
- 用 lesson 登记章节，用 exp 登记问题、步骤名、引导语、绘图函数和原理。绘图函数返回图形、结论及可选计算说明。可选的 dial 描述独立实验参数。例子见 [models.js](models.js) 的位置旋转与 [train.js](train.js) 的显存分片。
- 站内链接使用 `#/demo?episode=train&scene=train-memory&step=4`，离线使用 `train.html#train-memory/4`。步号从 1 开始。链接定位步骤，手动输入的实验值留在当前会话，在总览与展开之间共享。
- [check-course.mjs](../../scripts/check-course.mjs) 会核对逐章覆盖和关键数值。[check-course-ui.py](../../scripts/check-course-ui.py) 检查文字边界、手机布局、离线操作、参数与站内导航。
