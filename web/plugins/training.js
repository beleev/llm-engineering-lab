import { readFileSync } from 'node:fs'

// 用源码里的锚点定位摘录。移动函数后仍能显示正确的行号，改名时让构建明确报错。
export function trainingSources() {
  const files = new Map()
  function excerpt(file, anchor, count) {
    if (!files.has(file)) {
      const url = new URL(`../../llm_basic/${file}.py`, import.meta.url)
      files.set(file, readFileSync(url,'utf8').split(/\r?\n/))
    }
    const lines = files.get(file)
    const at = lines.findIndex(line => line.trimStart().startsWith(anchor))
    if (at < 0) throw new Error(`llm_basic/${file}.py 中找不到 ${anchor}`)
    const code = lines.slice(at,at+count)
    const indent = Math.min(...code.filter(Boolean).map(line=>line.search(/\S/)))
    return { path:`llm_basic/${file}.py · L${at+1}–${at+count}`, code:code.map(line=>line.slice(indent)).join('\n') }
  }
  const model = (anchor,count) => excerpt('model',anchor,count)
  return {
    loop: excerpt('train','x, y = get_batch(train_data',9),
    vocab: excerpt('prepare','chars = sorted(set(text))',9),
    bpe: excerpt('bpe','for step in range(num_merges)',9),
    batch: excerpt('train','x = np.stack(',3),
    embed: model('tok, tok_cache =',4),
    norm: model('rms = np.sqrt(',3),
    qkv: model('Q, q_cache =',3),
    scores: model('scale = 1.0 / np.sqrt(D)',2),
    mask: model('def causal_mask(',3),
    weights: model('mask = causal_mask(T)',4),
    context: model('attn = softmax(scores',5),
    skip: model('n1, n1_cache =',7),
    mlp: model('def mlp_forward(',10),
    head: model('logits, head_cache =',2),
    stack: model('blk_caches = []',8),
    cache: model('attn = softmax(scores',5),
    readout: model('def linear_backward(',12),
    mlpGrad: model('dn2, dW1,',7),
    paths: model('dx_q, dWq,',4),
    normGrad: model('x, g, rms = cache',7),
    schedule: excerpt('train','if args.grad_clip > 0:',4),
    loss: model('z = z - z.max(',3),
    gradient: model('dlogits = np.exp(',4),
    softmax: model('sum_term = (dattn',6),
    split: model('dn2, dW1,',7),
    scatter: model('def embedding_backward(',7),
    check: excerpt('gradcheck','orig = arr[idx]',7),
    adam: excerpt('optim','bc1 = ',14),
    sample: excerpt('sample','ctx = np.array(ids',8),
  }
}
