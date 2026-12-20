# 交互专题

每集围绕一个可操作的问题展开，同一组输入可以连续用于几幕。例如 KV Cache 第 6、7 幕都给 A、B、C 三条请求分配 32 格显存，只改变分配方式。读者切换条件后，画面和结论同步更新。

## 增加一集

1. 在 [episodes.js](../src/data/episodes.js) 登记集名、主题色与分镜。`scene(id, title, seconds, chapter, entry)` 里的 `chapter` 是教程的路由名。每个相关章节选一幕设为 `entry = true`，在该章的 `ChapterTitle` 旁显示入口。集和幕的 ID 用在分享链接里，调整顺序时保持不变。
2. 在 `episodes/<集 ID>.js` 默认导出按幕 ID 排列的对象。参考 [KV Cache](episodes/kv.js) 的 `size` 和 `pages`。把数值计算放到 [calculations.js](calculations.js)，让图形和文字共用结果。
3. 在 [TourShelf.vue](../src/components/TourShelf.vue) 添加首页小图标。为新计算补充 [数值检查](../scripts/check-tours.mjs)，在 [浏览器检查](../scripts/check-episodes-ui.py) 更新集名、入口和预期幕数。

## 每幕的数据

| 字段 | 用法 |
| --- | --- |
| `hint`、`note` | 提示读者尝试一个动作，讲稿解释观察结果和示例假设 |
| `options`、`result(i)` | 按钮文字和第 `i` 个选项对应的结论，索引从 0 开始 |
| `draw({ i, from, u, v, t })` | 用 [绘图函数](draw.js) 画当前状态。`from` 是前一项，`u` 是过渡进度，`v` 是插值后的索引，`t` 是动画时间（秒）。用 `target` 把画面区域关联到某个选项 |
| `track`、`slider`、`detail` | 可选。自动演示默认依次展示所有选项，可用 `track` 指定顺序。提供 `slider` 标签时改用滑杆，`detail` 可指定竖屏说明 |

[播放器](player.js) 负责时间轴、键盘、触摸、讲稿与讲者台。开发预览和生产构建都使用 [同一套打包逻辑](../plugins/tours.js)，每集只嵌入自己需要的代码。原序章仍由独立的 [Loop.html](../src/assets/Loop.html) 提供。

在 `web` 目录运行 `npm run check:tours` 和 `npm run build:tours`。双击 `dist/tours/kv.html` 可离线检查整集，在文件地址末尾加 `#pages` 可直接进入分页演示。站内对应地址为 `#/demo?episode=kv&scene=pages`。浏览器回归步骤见 [验证指南](../../docs/validation.md)。
