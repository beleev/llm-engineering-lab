<!--
  微调方法选型计算器 (对应 llm_finetune/README.md 的 "各方法需要什么" 表)。
  只讲一件事: 16 种方法的差别不在 loss 好不好看, 在代价结构 ——
  要不要成对数据 / 要不要 verifier / 要不要在线采样 / 要不要常驻一份 ref 或 teacher / 落盘什么。
  所有字节数都是 llm_finetune 在 CPU 上实测的真实值 (基座 99,648 参数 = 389 KiB), 不是估算。
  模型合并不训练: 前向 0 次、常驻显存记 "—", 不参与 "最省显存" / "信号最密" 的比较。
-->
<template>
  <LabFrame
    title="选型计算器 — 16 种微调方法, 各自要你付什么"
    sub="- 模拟什么: 把本仓库实现的 16 种后训练方法按真实测得的资源开销并排对比 (基于 99,648 参数、单份 fp32 权重 389 KiB 的玩具基座), 按手头数据、在线采样能力与常驻显存预算筛选可行方案。
- 图上是什么: 表格每行对应一种方法, 不满足当前约束的行自动变暗并标出缺失条件:
  - 「前向/步」与「常驻显存」: 单步需跑几次模型前向, 以及按基座、ref/teacher、adapter、critic 与 Adam 状态分段着色的常驻字节数。
  - 「落盘」与「信号」: 训完需要保存哪部分权重, 以及单条样本提供的监督数字个数 (横条越长代表单样本监督信号越密)。
- 可以做什么: 组合调节三项工程约束:
  - 在「我手上有」按钮组中勾选当前具备的数据形态或打分组件, 并切换「能在线采样」开关。
  - 拖动「常驻显存预算」滑杆 (200~2800 KiB), 观察哪些多模型或全参方法因超预算被筛除。
  - 点击任意一行展开该方法的适用边界、实测读数与复现命令。
- 应该看到: 下调显存预算时, 常驻三份模型的 PPO 最先超限变暗, 接着是常驻双份模型的 DPO / KTO / RLAIF, 最后只剩单模型 PEFT (QLoRA 最低仅需 287 KiB)。
  关闭「能在线采样」后, 依赖自回归 rollout 的 GRPO、PPO 与 on-policy 蒸馏会被立即筛除。"
    module="llm_finetune/README.md"
    run="python -m llm_finetune.run_all"
    :challenge="{
      ask: '仅勾选「成对偏好 (x, y_w, y_l)」, 并将常驻显存预算从 1600 KiB 逐步往下调:\n1. 最先因超出显存预算而变暗的是哪两种方法? 预算降到 1200 KiB 时还剩哪些方法可用?\n2. 后者省掉的那份常驻权重原本承担哪两项职责?',
      answer: '结论: DPO 与 KTO 最先超限 (均占 1556 KiB); 预算降到 1200 KiB 时还剩 SimPO、ORPO 与 Reward Model 可用 (均占 1167 KiB); 省掉的是冻结参考模型 ref, 原本负责约束策略漂移并抵消序列长度偏置。\n- 双模型 vs 单模型显存构成: DPO 与 KTO 需常驻 policy + ref 两份权重 ($389 + 389 = 778$ KiB) 加全参 Adam 状态 (778 KiB), 共 1556 KiB (成对偏好拆开即成单边好坏标签, 因此 KTO 也可运行)。\n  SimPO、ORPO 与 RM 只需单份模型权重加 Adam 状态 ($389 + 778 = 1167$ KiB)。\n- 去掉 ref 后的替代机制: ref 在 DPO 中既限制策略偏离 SFT 起点, 又通过成对相减消去长句负偏置。\n  去掉 ref 后, SimPO 改用长度平均对数概率配目标间隔 $\\gamma$, ORPO 则加上好回复的 NLL 交叉熵项充当分布锚点 (本仓库同起点偏好训练留出集 EM: ORPO 0.543、DPO 0.121、SimPO 0.023)。',
    }"
  >
    <template #controls>
      <div class="row">
        <span class="lbl">我手上有:</span>
        <button
          v-for="h in HAVE" :key="h.id" type="button"
          :class="{ active: have[h.id] }" :aria-pressed="have[h.id]"
          @click="have[h.id] = !have[h.id]"
        >{{ have[h.id] ? '✓ ' : '' }}{{ h.label }}</button>
      </div>
      <div class="row">
        <span class="lbl">能在线采样 (每个 prompt 现采 G 条):</span>
        <button type="button" :class="{ active: online }" @click="online = true">能</button>
        <button type="button" :class="{ active: !online }" @click="online = false">不能 / 太贵</button>
      </div>
      <LabSlider
        v-model="budget" label="常驻显存预算" :min="200" :max="2800" :step="50"
        :format="(v) => fmtKB(v)"
      />
    </template>

    <table class="menu">
      <thead>
        <tr>
          <th>方法</th>
          <th class="num">前向/步</th>
          <th>常驻显存</th>
          <th>落盘</th>
          <th class="num">信号</th>
        </tr>
      </thead>
      <tbody>
        <template v-for="m in rows" :key="m.id">
          <tr :class="{ off: !m.ok, open: open === m.id }" @click="open = open === m.id ? '' : m.id">
            <td>
              <button type="button" class="name" :aria-expanded="open === m.id">{{ m.name }}</button>
              <span v-if="!m.ok" class="why">{{ m.why }}</span>
            </td>
            <td class="num mono fwd">{{ m.fwd }}</td>
            <td class="memcell">
              <div class="bar" :title="m.memText">
                <i v-for="(s, i) in m.segs" :key="i" :class="s.cls" :style="{ width: (s.kb / MAXKB) * 100 + '%' }" />
              </div>
              <span class="mono memv" :class="{ over: m.mem > budget }">{{ m.segs.length ? m.mem + ' KiB' : '— 不训练' }}</span>
            </td>
            <td class="small">{{ m.save }}</td>
            <td class="num mono sig">
              {{ m.signal || '—' }}
              <i v-if="m.signal" class="dens" :style="{ width: 4 + 30 * (Math.log2(m.signal) / Math.log2(112)) + 'px' }" />
            </td>
          </tr>
          <tr v-if="open === m.id" class="detail">
            <td colspan="5">
              <Prose :text="m.when" />
              <code class="inline">{{ m.run }}</code>
            </td>
          </tr>
        </template>
      </tbody>
    </table>
    <p class="legend">
      常驻显存条: <i class="sw base" />基座 <i class="sw ref" />ref / teacher <i class="sw ad" />adapter <i class="sw critic" />critic <i class="sw adam" />Adam 状态
    </p>

    <template #stats>
      <div class="kv"><span>现在能用 (亮着的行数)</span><b :class="okCount ? 'good' : 'bad'">{{ okCount }} / {{ METHODS.length }}</b></div>
      <div class="kv"><span>最省显存的可行方法</span><b>{{ cheapest }}</b></div>
      <div class="kv"><span>被显存卡掉 (超预算的行数)</span><b :class="overCount ? 'bad' : 'good'">{{ overCount }}</b></div>
      <div class="kv"><span>信号最密的可行方法</span><b>{{ densest }}</b></div>
      <div class="lab-note">
        <p>表中字节数基于本仓库玩具基座实测核算; 按相同比例换算至 7B 参数规模模型时:</p>
        <ul class="pts">
          <li><b>基座那一栏:</b> 按 fp32 算约 28 GB (bf16 约 14 GB)。</li>
          <li><b>adapter 那一栏:</b> 按 r·(d_in + d_out) 增长, 不和基座同比放大。</li>
        </ul>
      </div>
      <details class="more">
        <summary>字节数怎么来的</summary>
        <ul class="pts">
          <li><b>基座:</b> 99,648 个参数 = 389 KiB (fp32); NF4 基座 59 KiB。</li>
          <li><b>LoRA adapter:</b> 76 KiB。</li>
          <li><b>全参 Adam 状态:</b> 778 KiB。</li>
          <li><b>PPO 的 critic:</b> 同尺寸主干 + 64 个参数的标量头 = 390 KiB, 它的 Adam 状态 779 KiB。</li>
          <li><b>模型合并:</b> 不训练, 常驻显存记 "—"。输入是基座和两个微调模型共三份权重 (3 × 389 KiB), 在 CPU 上逐张量加减, 没有梯度也没有 Adam 状态。代价在前面那两次微调里。</li>
        </ul>
      </details>
      <details class="more">
        <summary>「信号」一列怎么数</summary>
        <p>一条样本给出多少个监督数字:</p>
        <ul class="pts">
          <li>偏好对: 1 个 bit</li>
          <li>GRPO / PPO: 一条回复 1 个标量</li>
          <li>KTO: 一条回复 1 个好 / 坏标签</li>
          <li>PRM: 每一步 1 个对 / 错标签 (K=4)</li>
          <li>SFT: 每个回复 token 1 个标签 (R=7)</li>
          <li>蒸馏: 每个 token 一个 16 维分布 (7×16=112)</li>
          <li>模型合并: 不看样本, 记 "—"</li>
        </ul>
      </details>
    </template>
  </LabFrame>
</template>

<script setup>
import { computed, reactive, ref } from 'vue'
import LabFrame from '@/components/lab/LabFrame.vue'
import Prose from '@/components/Prose.vue'
import LabSlider from '@/components/lab/LabSlider.vue'

const HAVE = [
  { id: 'demo', label: '示范回答 (x, y)' },
  { id: 'pref', label: '成对偏好 (x, y_w, y_l)' },
  { id: 'verify', label: '可编程验证器' },
  { id: 'teacher', label: '更强的 teacher' },
  { id: 'label', label: '单条 👍/👎 (x, y, 好/坏)' },
  { id: 'step', label: '逐步对错标签' },
  { id: 'judge', label: 'AI judge + 宪法' },
  { id: 'models', label: '同基座的多个微调模型' },
]
const have = reactive({ demo: true, pref: false, verify: false, teacher: false, label: false, step: false, judge: false, models: false })
const online = ref(true)
const budget = ref(1250)
const open = ref('')

// 全部数值都在 300~1600 KiB, 统一用 KiB 才好横着比
const fmtKB = (kb) => Math.round(kb) + ' KiB'

// 实测字节 (llm_finetune, CPU): 基座 99,648 参数 fp32 = 389 KiB; NF4 基座 59 KiB;
// LoRA adapter 19,456 参数 = 76 KiB; DoRA 20,736 = 81 KiB; student 26,256 = 103 KiB。
// Adam 状态 = 可训参数 × 8 B: 全参 778 KiB, LoRA 152 KiB, DoRA 162 KiB, student 205 KiB。
// PPO critic = RewardModel(同尺寸主干) 99,712 参数 = 390 KiB, Adam 779 KiB (train_ppo: 常驻 299,008 / 要训 199,360)。
const B = 389, NF4 = 59, LA = 76, DA = 81, STU = 103, CRITIC = 390
const ADAM_FULL = 778, ADAM_LORA = 152, ADAM_DORA = 162, ADAM_STU = 205, ADAM_CRITIC = 779
const MAXKB = 2800

// need: 需要手上有哪几样; sample: 是否必须在线采样
const METHODS = [
  { id: 'sft', name: 'SFT (全参)', need: ['demo'], fwd: '1', signal: 7,
    segs: [{ kb: B, cls: 'base' }, { kb: ADAM_FULL, cls: 'adam' }], save: '全量权重 389KiB',
    when: '手头是 (问, 答) 示范对且显存充裕, 追求最高拟合上限。\n同一基座训练 300 步实测: 全参留出集 EM 达 0.809, 同配置 LoRA 为 0.352; LoRA 省的是常驻显存而非收敛步数。',
    run: 'python -m llm_finetune.run_finetune.sft.train_sft' },
  { id: 'lora', name: 'LoRA', need: ['demo'], fwd: '1', signal: 7,
    segs: [{ kb: B, cls: 'base' }, { kb: LA, cls: 'ad' }, { kb: ADAM_LORA, cls: 'adam' }], save: 'adapter 76KiB',
    when: '显存放不下全参梯度与 Adam 状态, 或需要在同一份基座上挂载多个下游任务。\nadapter 可独立分发并按请求动态切换, 相同步数下的拟合上限不高于全参微调。',
    run: 'python -m llm_finetune.run_finetune.lora.train_lora' },
  { id: 'qlora', name: 'QLoRA', need: ['demo'], fwd: '1', signal: 7,
    segs: [{ kb: NF4, cls: 'base' }, { kb: LA, cls: 'ad' }, { kb: ADAM_LORA, cls: 'adam' }], save: 'adapter 76KiB + NF4 基座 59KiB',
    when: '单卡显存连冻结的浮点基座都放不下。\n整模型权重从 389 KiB 压至 59 KiB (6.57×), 基座原任务留出集 EM 仍为 1.000; 代价是每次前向计算都需按块反量化。',
    run: 'python -m llm_finetune.run_finetune.qlora.train_qlora' },
  { id: 'dora', name: 'DoRA', need: ['demo'], fwd: '1', signal: 7,
    segs: [{ kb: B, cls: 'base' }, { kb: DA, cls: 'ad' }, { kb: ADAM_DORA, cls: 'adam' }], save: 'adapter 81KiB',
    when: '固定秩 $r$ 不变、希望进一步逼近全参微调效果, 且能接受略高的单步训练耗时。\n3 种子平均留出集 EM 从 0.382 升至 0.522, 每层仅多出 $d_{\\text{out}}$ 个幅度参数, 但训练每步需显式构造完整权重 $W$。',
    run: 'python -m llm_finetune.run_finetune.dora.train_dora' },
  { id: 'rm', name: 'Reward Model', need: ['pref'], fwd: '1 (2B 条)', signal: 1,
    segs: [{ kb: B, cls: 'base' }, { kb: ADAM_FULL, cls: 'adam' }], save: '全量权重 + value head',
    when: '后续要跑在线 RL, 且任务无法由确定性程序判分。\nRM 把成对偏好转化为可随时调用的标量打分 (留出集准确率 0.549 → 0.930); 它只学相对分差, 整体平移常数不改变损失。',
    run: 'python -m llm_finetune.run_finetune.rm.train_rm' },
  { id: 'dpo', name: 'DPO', need: ['pref'], fwd: '2 (2B 条)', signal: 1,
    segs: [{ kb: B, cls: 'base' }, { kb: B, cls: 'ref' }, { kb: ADAM_FULL, cls: 'adam' }], save: '全量权重 389KiB',
    when: '具备成对偏好数据与 SFT 起点, 且显存放得下第二份参考权重。\n训练时需同步监控 $\\log\\pi(\\text{chosen})$: 实测 200 步偏好准确率 0.965 → 0.996, 但 $\\log\\pi(\\text{chosen})$ 从 −4.03 降至 −4.18, 贪心 EM 从 0.332 退化到 0.137。',
    run: 'python -m llm_finetune.run_finetune.dpo.train_dpo' },
  { id: 'simpo', name: 'SimPO', need: ['pref'], fwd: '1 (2B 条)', signal: 1,
    segs: [{ kb: B, cls: 'base' }, { kb: ADAM_FULL, cls: 'adam' }], save: '全量权重 389KiB',
    when: '有成对偏好数据, 但希望省掉冻结 ref 的显存与前向开销。\n用长度归一化替代 ref (200 步耗时 4.0 s vs DPO 5.4 s); 但缺乏正向似然锚点, 实测留出集 EM 降至 0.023, 需配合较小 lr 与短步数控制更新幅度。',
    run: 'python -m llm_finetune.run_finetune.simpo_orpo.train_simpo_orpo' },
  { id: 'orpo', name: 'ORPO', need: ['pref'], fwd: '1 (2B 条)', signal: 1,
    segs: [{ kb: B, cls: 'base' }, { kb: ADAM_FULL, cls: 'adam' }], save: '全量权重 389KiB',
    when: '既想省去参考模型显存, 又想把 SFT 与偏好对齐合并到单阶段完成。\n损失内置的 NLL 项同时充当 SFT 监督与防漂移锚点: 从零训 300 步留出集 EM 达 0.973 (与纯 SFT 持平), 同时将 rejected 压得更低 (−16.34 vs −14.85)。',
    run: 'python -m llm_finetune.run_finetune.simpo_orpo.train_simpo_orpo' },
  { id: 'grpo', name: 'GRPO 系 (DAPO · Dr.GRPO · GSPO)', need: ['verify'], sample: true, fwd: '采样 + 1 + μ', signal: 1,
    segs: [{ kb: B, cls: 'base' }, { kb: ADAM_FULL, cls: 'adam' }], save: '全量权重 389KiB',
    when: '结果可由程序自动判对错, 且算力预算支持在线自回归采样 ($\\beta=0$ 时连 ref 都无需常驻)。\n验收应看采样 pass@1 (0.186 → 0.287~0.326), 贪心 EM 基本不动; 四种变体在小模型上的分数差异落在随机噪声内, 核心区别在于消除各项归一化偏置。',
    run: 'python -m llm_finetune.run_finetune.grpo.train_grpo' },
  { id: 'kd', name: '离线蒸馏 (forward KL)', need: ['teacher'], fwd: '2', signal: 112,
    segs: [{ kb: STU, cls: 'base' }, { kb: B, cls: 'ref' }, { kb: ADAM_STU, cls: 'adam' }], save: 'student 权重 103KiB',
    when: '拥有更强的教师模型, 希望在有限离线样本上把能力压缩进轻量学生模型。\n128 条固定数据上软标签明显优于硬标签 (forward KL 2.293 → 1.860); 当训练样本无限充足时这一差距消失。',
    run: 'python -m llm_finetune.run_finetune.distill.train_distill' },
  { id: 'opd', name: 'on-policy 蒸馏 (reverse KL)', need: ['teacher'], sample: true, fwd: '采样 + 2', signal: 112,
    segs: [{ kb: STU, cls: 'base' }, { kb: B, cls: 'ref' }, { kb: ADAM_STU, cls: 'adam' }], save: 'student 权重 103KiB',
    when: '小容量学生在离线蒸馏后采样时容易在多峰答法间混杂出错。\n改为学生自采样、教师在学生轨迹上逐 token 打分并优化反向 KL: 采样合格率从 0.059 升至 0.402, 代价是放弃次要答法 ($\\log\\pi$ 从 −17 降至 −33), 启动前需先做少量监督预热。',
    run: 'python -m llm_finetune.run_finetune.on_policy_distill.train_on_policy_distill' },
  { id: 'ppo', name: 'PPO (带 critic)', need: ['verify'], sample: true, fwd: '采样 + 3 + 2μ', signal: 1,
    segs: [{ kb: B, cls: 'base' }, { kb: B, cls: 'ref' }, { kb: CRITIC, cls: 'critic' }, { kb: ADAM_FULL, cls: 'adam' }, { kb: ADAM_CRITIC, cls: 'adam' }],
    save: 'policy 全量 389KiB (critic 不留)',
    when: '具备验证器或 RM, 希望每道题只采 1 条回复并由 critic 给出逐 token 优势 $A_t$。\n- 资源代价: 可训参数翻倍 (199,360), 常驻三份模型 (policy + ref + critic), 60 步耗时 11.8 s (GRPO 为 6.1 s)。\n- 消融实测: pass@1 从 0.186 升至 0.381 (GRPO 为 0.287), 但冻结 critic 后仍有 0.389, 领先幅度来自单题单采的高题面覆盖而非 critic。',
    run: 'python -m llm_finetune.run_finetune.ppo.train_ppo' },
  { id: 'prm', name: 'PRM (过程奖励)', need: ['step'], fwd: '1', signal: 4,
    segs: [{ kb: B, cls: 'base' }, { kb: ADAM_FULL, cls: 'adam' }], save: '全量权重 + value head',
    when: '面向多步推理任务做候选解重排 (best-of-N) 或过程奖励引导, 且能获取步骤级对错标签。\n在 4 步算术链上同样训练 600 步: best-of-8 答对率从随机 0.473、ORM 0.488 升至 PRM 0.648, 并能以 0.575 的准确率定位首个错误步骤 (常数基线为 0.341)。',
    run: 'python -m llm_finetune.run_finetune.prm.train_prm' },
  { id: 'kto', name: 'KTO', need: ['label'], fwd: '2 (2B 条)', signal: 1,
    segs: [{ kb: B, cls: 'base' }, { kb: B, cls: 'ref' }, { kb: ADAM_FULL, cls: 'adam' }], save: '全量权重 389KiB',
    when: '线上日志只有单条回复的 👍 / 👎 反馈, 凑不出同题好坏配对 (成对偏好拆成单条也能直接输入)。\n显存与前向结构同 DPO, 其中一半前向花在估计参考点 $z_0$ 的错配样本上:\n- 好坏 1:1: 偏好准确率 0.965 → 0.992, 贪心 EM 保持 0.324 (同脚本对照 DPO 为 0.121)。\n- 好坏 1:9: 需令 $\\lambda_U = 1/9$ 配平权重 (EM 0.254); 不调权时 EM 会跌至 0.000。',
    run: 'python -m llm_finetune.run_finetune.kto.train_kto' },
  { id: 'rlaif', name: 'RLAIF (AI 反馈 + DPO)', need: ['judge'], fwd: '采 1 轮 + 2', signal: 1,
    segs: [{ kb: B, cls: 'base' }, { kb: B, cls: 'ref' }, { kb: ADAM_FULL, cls: 'adam' }], save: '全量权重 389KiB',
    when: '评判标准可写成明确条文, 由自动 judge 按条文检出违规并原地改写造出偏好对。\n训前先采样 1 轮 (4096 条产出 2539 对偏好样本), 随后直接进入标准 DPO 训练。\n已查违规率从 0.648 降至 0.031, 但 judge 漏查的变体 14 仅从 0.418 缓降至 0.320: 对齐上限严格受限于 judge 的实际检查覆盖面。',
    run: 'python -m llm_finetune.run_finetune.rlaif.train_rlaif' },
  { id: 'merge', name: '模型合并 (Task Arithmetic 等)', need: ['models'], fwd: '0', signal: null,
    segs: [], save: '合并后全量权重 389KiB',
    when: '同一基座已分别微调出多个专项模型, 希望在不重训、无原始训练数据的条件下合成多任务模型。\n合并阶段本身零梯度、零前向计算, 算力消耗在前置的各自 300 步全参微调中; 当两项任务功能互不冲突时, $\\theta_0 + 1\\cdot(\\tau_A+\\tau_B)$ 留出集双段全对 EM 达 1.000。',
    run: 'python -m llm_finetune.run_finetune.merge.train_merge' },
]

const LABEL = Object.fromEntries(HAVE.map((h) => [h.id, h.label.replace(/ \(.*/, '')]))
const SEG = { base: '基座', ref: 'ref/teacher', ad: 'adapter', critic: 'critic', adam: 'Adam 状态' }

const rows = computed(() => METHODS.map((m) => {
  const mem = m.segs.reduce((a, s) => a + s.kb, 0)
  // 成对偏好拆开就是一条好、一条坏, 所以有 pref 也算有单条标签 (KTO 能用)
  const missing = m.need.filter((k) => !have[k] && !(k === 'label' && have.pref))
  // ★ 可行性三连判: 数据够不够 → 能不能在线采样 → 显存装不装得下
  let why = ''
  if (missing.length) why = '缺 ' + missing.map((k) => LABEL[k]).join(' / ')
  else if (m.sample && !online.value) why = '必须在线采样'
  else if (mem > budget.value) why = '超预算 ' + fmtKB(mem - budget.value)
  return {
    ...m, mem, why, ok: !why,
    short: m.name.replace(/\s*\(.*/, ''),
    memText: m.segs.length ? m.segs.map((s) => SEG[s.cls] + ' ' + s.kb + ' KiB').join(' + ') + ' = ' + mem + ' KiB' : '不训练, 没有训练态显存',
  }
}))

const okRows = computed(() => rows.value.filter((r) => r.ok))
const okCount = computed(() => okRows.value.length)
const overCount = computed(() => rows.value.filter((r) => r.why.startsWith('超预算')).length)
const pick = (list, cmp) => (list.length ? list.reduce(cmp).short : '—')
// 模型合并不训练, 没有可比的显存和信号, 不参与这两项比较
const cheapest = computed(() => pick(okRows.value.filter((r) => r.segs.length), (a, b) => (b.mem < a.mem ? b : a)))
const densest = computed(() => pick(okRows.value.filter((r) => r.signal), (a, b) => (b.signal > a.signal ? b : a)))
</script>

<style scoped>
.lbl { font-size: 12px; color: var(--text-muted); }
table.menu { width: 100%; border-collapse: collapse; font-size: 11.5px; min-width: 540px; table-layout: fixed; }
.menu th {
  text-align: left; padding: 5px 6px; color: var(--text-dim); font-weight: 500;
  font-size: 10.5px; letter-spacing: 0.4px; border-bottom: 1px solid var(--border-strong);
}
.menu td { padding: 8px 6px; border-bottom: 1px solid var(--border); vertical-align: top; line-height: 1.5; }
.menu .num { text-align: right; white-space: nowrap; }
.menu th:nth-child(1) { width: 27%; }
.menu th:nth-child(2) { width: 15%; }
.menu th:nth-child(3) { width: 21%; }
.menu th:nth-child(4) { width: 25%; }
.menu th:nth-child(5) { width: 12%; }
.fwd { font-size: 10.5px; white-space: normal; }
.menu tbody tr { cursor: pointer; }
.menu tbody tr:hover:not(.detail) { background: var(--bg-elev); }
.menu tr.off { opacity: 0.38; }
.menu tr.open { background: var(--bg-elev); }
.name {
  background: none; border: none; padding: 0; font: inherit; color: var(--text);
  font-weight: 600; text-align: left; cursor: pointer;
}
tr.open .name { color: var(--accent); }
.why { display: block; font-size: 10.5px; color: var(--warn); margin-top: 2px; }
.small { color: var(--text-muted); }

/* 常驻显存: 一条横条按 base / ref / adapter / Adam 拆开 */
.bar { display: flex; height: 9px; border-radius: 3px; overflow: hidden; background: var(--bg-elev); }
.bar i { display: block; height: 100%; }
.bar i.base, .sw.base { background: var(--accent); }
.bar i.ref, .sw.ref { background: var(--danger); }
.bar i.ad, .sw.ad { background: var(--left); }
.bar i.critic, .sw.critic { background: var(--eye); }
.bar i.adam, .sw.adam { background: var(--border-strong); }
.memv { font-size: 10.5px; color: var(--text-muted); }
.memv.over { color: var(--danger); }
.legend { margin-top: 8px; font-size: 11px; color: var(--text-dim); }
.sw { display: inline-block; width: 10px; height: 8px; border-radius: 2px; margin: 0 3px 0 10px; vertical-align: baseline; }

.sig { line-height: 1.3; }
.dens { display: block; height: 6px; border-radius: 2px; background: var(--eye); margin-left: auto; margin-top: 2px; }

tr.detail td { background: var(--bg-elev); border-bottom: 1px solid var(--border-strong); cursor: default; }
tr.detail p { color: var(--text-muted); line-height: 1.7; margin-bottom: 6px; font-size: 12px; }
.more { font-size: 12px; color: var(--text-dim); line-height: 1.7; border-left: 2px solid var(--accent-soft); padding-left: 10px; }
.more summary { cursor: pointer; color: var(--text-muted); }
</style>
