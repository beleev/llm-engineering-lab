# 交互专题

每集围绕一个可操作的问题展开，同一组输入可以连续用于几幕。例如 KV Cache 第 7、8 幕都给 A、B、C 三条请求分配 32 格显存，只改变分配方式。读者切换条件后，画面和结论同步更新。

先让读者改变一个看得见的条件，用同一幅图对比前后。一次点击只走一步，读者可以停下来数格子或顺着箭头走。术语在例子里有了对应物再介绍，推导和公式放进「讲解」。

## 增加一集

1. 在 [episodes.js](../src/data/episodes.js) 登记集名、主题色、简图问题与分镜。`scene(id, title, chapter, entry)` 里的 `chapter` 是教程的路由名。每个相关章节选一幕设为 `entry = true`，在该章的 `ChapterTitle` 旁显示入口。集和幕的 ID 用在分享链接里，调整顺序时保持不变。
2. 在 `episodes/<集 ID>.js` 默认导出按幕 ID 排列的对象。参考 [KV Cache](episodes/kv.js) 的 `size` 和 `pages`。把数值计算放到 [calculations.js](calculations.js)，让图形和文字共用结果。
3. 为新计算补充 [数值检查](../scripts/check-tours.mjs)，在 [浏览器检查](../scripts/check-episodes-ui.py) 更新集名、入口和预期步数。

## 专题简图

每集从 `episodes/<集 ID>.js` 导出 `example`。用 `art` 给出一幅自带的 HTML 或 SVG 图，`actions` 和 `results` 分别提供两种状态下的按钮和结论，`questions` 可选。用 `.before`、`.after` 标记只在某种状态出现的部分。切换时只改变需要对照的内容。

专题直达链接（如 `#/demo?episode=kv`）和离线文件默认打开简图，`simple` 是简图保留的场景名。读者点击「分步看原理」才进入正文。原有章节链接仍直达相应分镜。

## 每幕的数据

| 字段 | 用法 |
| --- | --- |
| `hint`、`note` | 提示读者尝试一个动作，可用 `hint(i)` 逐步给出提示。讲稿解释示例假设 |
| `options`、`result(i)` | 按钮依次对应步骤，`result(i)` 解释这一步发生的变化。索引从 0 开始 |
| `draw({ i, from, u, v, t })` | 用 [绘图函数](draw.js) 画当前状态。`from` 是前一项，`u` 是过渡进度，`v` 是插值后的索引，`t` 是本次动作的线性进度，范围为 0 到 1。用 `target` 把画面区域关联到某个选项 |
| `transition`、`slider`、`detail` | 可选。设置单步过渡秒数、滑杆标签和竖屏图例。过渡结束后停止绘制 |
| `math(i)`、`drawAll` | 可选。提供当前步骤的公式说明，或在传数示例中补充四组同时传递的画法 |

[播放器](player.js) 负责步骤切换、键盘、触摸、讲稿与讲者台。开发预览和生产构建都使用 [同一套打包逻辑](../plugins/tours.js)，每集只嵌入自己需要的代码。原序章仍由独立的 [Loop.html](../src/assets/Loop.html) 提供。

在 `web` 目录运行 `npm run check:tours` 和 `npm run build:tours`。双击 `dist/tours/kv.html` 可离线检查整集，在文件地址末尾加 `#pages/2` 可直接进入分页演示的第二步。站内对应地址为 `#/demo?episode=kv&scene=pages&step=2`。浏览器回归步骤见 [验证指南](../../docs/validation.md)。

## 章节要点的回看图

在 `web` 目录运行 `npm run build`，再运行 `python scripts/capture-recaps.py --channel chrome`。脚本通过 Playwright 打开本地的离线演示，按 `scripts/recap-frames.mjs` 的分镜与章节映射截取 WebP 图片，生成 `src/data/recaps.json`。使用 Playwright 自带的 Chromium 时省略 `--channel chrome`。

修改分镜或实验后，重新截图并将变更的图片和索引一起提交。运行 `npm run check:tours` 检查章节归属、步号和资源完整性。再运行 `npm run build` 打包新图。
