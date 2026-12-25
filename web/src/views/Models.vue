<template>
  <div class="stage-overview">
    <StageTour stage="models">
      <h1 class="page-title"><span>2.0</span>常见模型结构 · 将主流模型拆解为四类组件</h1>
      <ChapterIntro class="lesson-intro"
        summary="移动桌上的书，跟着图块、查询、键和值算出哪盏灯更近，再单独清空一条线索验证结果。"
        tldr="主流模型的整体骨架基本一致, 架构差异主要集中在 4 个可插拔槽位上:
- Attention: 决定生成阶段每个 token 的 KV cache 大小, 历代变体都在压缩 K/V 缓存与注意力计算开销。
- FFN: 决定是否引入门控分支 (SwiGLU), 以及是否拆成多个专家并只激活其中少数几个 (MoE)。
- Norm: 决定归一化层放在子层输入端 (Pre-LN) 还是残差相加之后 (Post-LN)。
- 位置信息: 决定直接叠加在输入 embedding 上, 还是在注意力层内对 Q/K 做旋转变换 (RoPE)。"
        question="面对一个陌生的模型架构, 怎样快速定位它替换了哪几个核心槽位, 而不必从头通读整套代码?"
        :goals="[
          '用统一的四槽位对照表拆解 Transformer、LLaMA、Mixtral 与 DeepSeek 的结构差异',
          '把多模态与扩散模型纳入「先切成 token, 再送进 Transformer block 处理」的统一主线',
          '建立各架构分支与仓库源码目录之间的一一对应关系',
        ]"
        :codes="[
          { path: 'llm_models/layers/core/' },
          { path: 'llm_models/models/' },
          { path: 'llm_models/layers/sparse/' },
          { path: 'llm_models/models/generative/' },
        ]"
        :prereq="prevChapter"
        :next-step="nextChapter"
      >
        <div class="page-subtitle lead-group">
          <p>阶段 1 已在 <RepoLink path="llm_basic/" label="llm_basic/" tiny /> 中手写了全部算子的前向和反向梯度, 跑通了底层训练闭环。</p>
          <p>
            阶段 2 在 <RepoLink path="llm_models/" label="llm_models/" tiny /> 中切换到 PyTorch,
            把 attention、FFN、norm 与 position 四类组件装进统一的 Block, 再堆叠出 Transformer、MoE、多模态与扩散模型。
          </p>
          <p><strong>替换任意组件只需修改前向计算逻辑, 反向求导交由 PyTorch autograd 自动完成</strong>, 因此同一套代码骨架就能容纳二十多种主流架构。</p>
        </div>
      </ChapterIntro>
    </StageTour>

    <StageContents stage-id="models" />

    <EvolutionChain
      title="演进逻辑链 · 每一次架构演进都源于明确的成本瓶颈"
      subtitle="根问题: 在算力、显存与标注数据受限的前提下, 模型需要利用更大规模的语料、处理更长的上下文并提升生成吞吐"
      :steps="evoSteps"
    />

    <ModelArchitectureLab />
    <div class="lead-group" style="margin-top: 14px;">
      <p>
        图像与音频怎样切成连续或离散 token 并接入语言模型主干, 见独立章节:
        <router-link :to="{ name: 'models-multimodal' }">图像与音频怎样接入语言模型</router-link>。
      </p>
      <p>那一章配有覆盖 CLIP、Qwen2-VL、Whisper 与 Omni 四套架构的交互实验台。</p>
    </div>

    <section class="section">
      <h2>阶段 2 的阅读顺序</h2>
      <div class="lead-group">
        <ol class="pts">
          <li>
            <b>注意力机制:</b> 建议最先阅读, 因为注意力结构直接决定了长上下文推理的显存容量与访存带宽成本。
            <p style="margin-top: 4px;">自回归生成时要缓存历史 token 的 K 和 V 张量, 单个 token 跨全部层的 KV cache 大小在各代模型间差别明显:</p>
            <ul class="pts">
              <li>LLaMA-2-7B 采用标准多头注意力 (MHA), 单 token 占 512 KiB。</li>
              <li>LLaMA-3-8B 改用分组查询注意力 (GQA), 单 token 降到 128 KiB。</li>
              <li>DeepSeek-V3 引入多头潜在注意力 (MLA), 单 token 进一步压到 68.6 KiB。</li>
            </ul>
          </li>
          <li>
            <b>位置编码与 Block 组装:</b>
            <ul class="pts">
              <li><b>位置编码:</b> 为自注意力注入每个 token 的序列位置关系, 并直接决定超长上下文的外推表现。</li>
              <li><b>Block 组装:</b> 定义四种核心组件在单层内部的连接顺序与残差流向。</li>
            </ul>
          </li>
          <li>
            <b>两条扩展分支:</b>
            <ul class="pts">
              <li><b>MoE:</b> 把稠密 FFN 拆成多个独立专家网络, 每个 token 只路由激活其中少数专家, 让总参数容量与单步算力解耦。</li>
              <li><b>扩散模型:</b> 跳出「逐 token 串行生成」的自回归方式, 改为从随机噪声或全掩码序列出发多步迭代去噪。</li>
            </ul>
          </li>
        </ol>
        <p>本阶段各章都按同一条演进线索展开:</p>
        <ol class="pts">
          <li>上一代结构暴露出的建模或算力显存瓶颈。</li>
          <li>这一代针对该瓶颈提出的结构改动。</li>
          <li>新改法带来的代价与留给下一代的问题。</li>
        </ol>
      </div>
    </section>

    <section class="section">
      <h2>四个源码入口</h2>
      <div class="lead-group">
        <p>读具体模型前, 建议先对照下面四个源码文件看清共享组件的接口。</p>
        <p>把公共零件吃透之后, 单个模型的组装文件通常只剩几十行。</p>
      </div>
      <div class="card" style="padding: 0; overflow-x: auto;">
        <table class="models-table">
          <thead>
            <tr>
              <th>槽位</th>
              <th>解决的问题</th>
              <th>源码</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in sourceRows" :key="r.slot">
              <td class="slot">{{ r.slot }}</td>
              <td>{{ r.problem }}</td>
              <td><RepoLink :path="r.file" tiny /></td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="section">
      <h2>模型族谱</h2>
      <div class="lead-group">
        <p>时间线上的这 {{ timeline.length }} 个代表性模型共用同一套元数据定义, 右侧链接可直接跳到仓库源码。</p>
        <p>顺着年份往下看就会发现, 新架构很少推倒重来, 大多是在前代主干的某几个槽位上做针对性替换。</p>
      </div>
      <div class="card" style="padding: 0; overflow-x: auto;">
        <table class="models-table">
          <thead>
            <tr>
              <th>模型</th>
              <th>年份</th>
              <th>类型</th>
              <th>源码</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="m in sortedTimeline" :key="m.id">
              <td class="slot">{{ m.name }}</td>
              <td class="mono muted">{{ m.year }}</td>
              <td>{{ m.kind }}</td>
              <td><RepoLink :path="`llm_models/${m.file}`" tiny /></td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- 本章挂载的实验台 (data/labmap/*.js) 与章末自测 (data/quiz/*.js), 未配置时不渲染 -->

    <LabMount />

    <QuizCard />


    <ChapterNav
      :prev="{ ...prevChapter, hint: '从手写梯度的最小闭环过渡到现代模块化架构' }"
      :next="{ ...nextChapter, hint: '深入剖析决定长上下文 KV cache 成本的 attention 槽位' }"
    />
  </div>
</template>

<script setup>
import StageTour from '@/components/StageTour.vue'
import StageContents from '@/components/StageContents.vue'
import LabMount from '@/components/LabMount.vue'
import QuizCard from '@/components/QuizCard.vue'
import { computed } from 'vue'
import ChapterIntro from '@/components/ChapterIntro.vue'
import ChapterNav from '@/components/ChapterNav.vue'
import EvolutionChain from '@/components/EvolutionChain.vue'
import ModelArchitectureLab from '@/components/labs/ModelArchitectureLab.vue'
import RepoLink from '@/components/RepoLink.vue'
import { learningPath } from '@/data/models.js'
import { timeline } from '@/data/modules.js'

// 上一章 / 下一章从 learningPath 取, 不手写章名和编号 (与 Infer.vue 同一写法)
const at = learningPath.findIndex((x) => x.route === 'models')
const prevChapter = { name: learningPath[at - 1].route, label: `上一章 · ${learningPath[at - 1].label}` }
const nextChapter = { name: learningPath[at + 1].route, label: `下一章 · ${learningPath[at + 1].label}` }

// 演进逻辑链: 每步的 pain 对应上一步 fix 遗留的瓶颈
const evoSteps = [
  { name: 'Transformer', year: 2017, color: 'var(--text-muted)',
    pain: '(原点) RNN 按 token 逐步串行计算, 训练无法并行, 长距离信息经过多步传递容易衰减',
    fix: '全靠自注意力实现整段序列并行训练, 任意两个位置一步直达; 但早期 Encoder-Decoder 结构依赖成对平行语料' },
  { name: 'GPT', year: 2018, color: 'var(--accent)',
    pain: '成对平行语料规模有限, 难以直接利用海量无标注文本',
    fix: '只保留 Decoder 与因果 mask 做下一 token 预测: 任意连续文本都能直接用于训练, 能力随参数与数据规模持续扩展' },
  { name: 'MoE', year: 2024, color: 'var(--left)',
    pain: '稠密模型中每个 token 都要算遍全部参数, 扩充模型容量会让单步算力同步翻倍',
    fix: 'Mixtral 与 DeepSeek-V3 把 FFN 拆成 E 个专家, 每个 token 只激活其中 k 个: 总容量按 E 扩充, 单步算力只按 k 计算' },
  { name: 'SSM / 混合线性', year: '2023 / 2025', color: 'var(--right)',
    pain: '标准注意力的开销仍随上下文长度 T 增长: KV cache 线性变大, 注意力计算量为 $O(T^2)$',
    fix: 'Mamba 与 Qwen3-Next 用定长状态替代持续增长的 KV cache, 单步解码降至 $O(1)$; 常混合保留少数全注意力层补足精确检索' },
  { name: '非自回归', year: '2024 / 2025', color: 'var(--eye)',
    pain: '即便压小了 KV cache, 自回归解码每步仍只产出 1 个 token, 生成 N 个 token 要串行跑 N 步',
    fix: 'VAR 单步预测一整级分辨率的视觉 token, LLaDA 从全 [MASK] 序列逐步去噪: 单次前向即可并行确定一批 token' },
]

const sourceRows = [
  { slot: 'Attention', problem: '决定生成阶段每个 token 的 KV cache 规模: 从 MHA 到 GQA、MLA 与 DSA, 持续压缩缓存与带宽开销', file: 'llm_models/layers/core/attention.py' },
  { slot: 'Position', problem: '定义位置信息的注入方式: Sin / Learnable 直接叠加到 embedding, RoPE / M-RoPE 用旋转变换作用在 Q/K 上', file: 'llm_models/layers/core/position_encoding.py' },
  { slot: 'Block', problem: '把 attn、ffn、norm 与 pos 组装成统一模块: 承载各主流架构共享的单层前向控制流', file: 'llm_models/layers/core/blocks.py' },
  { slot: 'Sparse / Generative', problem: '承载稠密主干之外的扩展: MoE 稀疏化 FFN, SSM 用定长状态替代注意力, DiT / MM-DiT / VAR 改变生成方式', file: 'llm_models/layers/sparse/' },
]

const sortedTimeline = computed(() =>
  [...timeline].sort((a, b) => a.year - b.year || a.track.localeCompare(b.track))
)
</script>

<style scoped>
table.models-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
table.models-table th {
  text-align: left;
  padding: 12px 14px;
  background: var(--bg-elev);
  color: var(--text-muted);
  font-size: 11px;
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: 0.7px;
  border-bottom: 1px solid var(--border-strong);
}
table.models-table td {
  padding: 10px 14px;
  border-bottom: 1px solid var(--border);
}
table.models-table .slot {
  color: var(--text);
  font-weight: 600;
}
.muted { color: var(--text-muted); }
</style>
