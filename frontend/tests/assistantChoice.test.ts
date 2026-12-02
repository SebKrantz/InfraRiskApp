// Choice validation and the AGUI handoff (src/lib/assistantChoice.ts). No test runner in
// this repo: Node runs it directly (type stripping), from frontend/:  node --test tests/
import assert from 'node:assert/strict'
import { test } from 'node:test'

// A browser stand-in, installed before the module loads: its HANDOFF is read at import.
const calls: string[] = []
const storage = new Map<string, string>()
const location = {
  href: 'http://localhost:9360/?assistant=1&ai_provider=gemini&ai_model=gemini-epsilon&ai_effort=high&ai_tier=flex&x=2#map',
  search: '?assistant=1&ai_provider=gemini&ai_model=gemini-epsilon&ai_effort=high&ai_tier=flex&x=2',
}
Object.assign(globalThis, {
  window: {
    location,
    history: { state: null, replaceState: (_s: unknown, _t: string, url: URL) => calls.push(String(url)) },
    localStorage: {
      getItem: (k: string) => storage.get(k) ?? null,
      setItem: (k: string, v: string) => void storage.set(k, v),
    },
  },
})

const {
  HANDOFF, applyHandoff, loadChoice, parseHandoff, resolveChoice, saveChoice, withModel, withProvider,
} = await import('../src/lib/assistantChoice.ts')

// A fixture, not the table (aei-models models.toml): fictional models; only gemini-eta takes `minimal`
const five = ['low', 'medium', 'high', 'xhigh', 'max']
const three = ['low', 'medium', 'high']
const provider = (id: string, label: string, available: boolean, models: string[], def: string,
  efforts: Record<string, string[]>, tiers: string[]) => ({
  id, label, available, models, default_model: def, efforts,
  effort_default: Object.fromEntries(models.map((m) => [m, efforts[m].length ? 'high' : null])),
  tiers,
})
const meta = (keyed: string[] = ['anthropic', 'gemini', 'openai']) => ({
  available: true,
  default_provider: keyed[0] ?? null,
  providers: [
    provider('anthropic', 'Claude', keyed.includes('anthropic'),
      ['claude-alpha', 'claude-beta', 'claude-gamma'], 'claude-beta',
      { 'claude-alpha': five, 'claude-beta': five, 'claude-gamma': five },
      ['standard']),
    provider('gemini', 'Gemini', keyed.includes('gemini'),
      ['gemini-delta', 'gemini-epsilon', 'gemini-zeta', 'gemini-eta'],
      'gemini-delta',
      { 'gemini-delta': three, 'gemini-epsilon': three, 'gemini-zeta': three,
        'gemini-eta': ['minimal', ...three] },
      ['standard', 'flex']),
    provider('openai', 'OpenAI', keyed.includes('openai'),
      ['gpt-theta', 'gpt-iota', 'gpt-kappa'], 'gpt-theta',
      { 'gpt-theta': five, 'gpt-iota': five, 'gpt-kappa': five }, ['standard', 'flex']),
  ],
})
const none = { provider: null, model: null, effort: null, tier: null }
const saved = { provider: 'openai', model: 'gpt-iota', effort: 'max', tier: 'flex' } as const

test('the ai_* parameters are taken off the address bar, the rest kept', () => {
  assert.deepEqual(HANDOFF, {
    provider: 'gemini', model: 'gemini-epsilon', effort: 'high', tier: 'flex',
  })
  assert.deepEqual(calls, ['http://localhost:9360/?assistant=1&x=2#map'])
})

test('parseHandoff', () => {
  assert.equal(parseHandoff('?assistant=1'), null)
  assert.deepEqual(parseHandoff('?ai_provider=openai&ai_tier=flex'), { ...none, provider: 'openai', tier: 'flex' })
})

test('resolveChoice: default, saved, and anything no longer on offer', () => {
  const m = meta()
  assert.deepEqual(resolveChoice(m, null),
    { provider: 'anthropic', model: 'claude-beta', effort: null, tier: 'standard' })
  assert.deepEqual(resolveChoice(m, saved),
    { provider: 'openai', model: 'gpt-iota', effort: 'max', tier: 'flex' })
  // an old model ID, an effort the model does not take, flex on Claude
  assert.deepEqual(resolveChoice(m, { provider: 'anthropic', model: 'claude-beta-old', effort: 'max', tier: 'flex' }),
    { provider: 'anthropic', model: 'claude-beta', effort: null, tier: 'standard' })
  // a model no longer offered: the provider's default model
  assert.deepEqual(resolveChoice(m, { provider: 'anthropic', model: 'claude-retired', effort: 'high', tier: 'standard' }),
    { provider: 'anthropic', model: 'claude-beta', effort: null, tier: 'standard' })
  assert.deepEqual(resolveChoice(m, { provider: 'openai', model: 'gpt-retired', effort: 'max', tier: 'flex' }),
    { provider: 'openai', model: 'gpt-theta', effort: null, tier: 'flex' })
  assert.deepEqual(resolveChoice(m, { provider: 'anthropic', model: 'claude-gamma', effort: 'high', tier: 'standard' }),
    { provider: 'anthropic', model: 'claude-gamma', effort: 'high', tier: 'standard' })
  // an unkeyed provider falls back to the default provider
  assert.deepEqual(resolveChoice(meta(['gemini']), saved),
    { provider: 'gemini', model: 'gemini-delta', effort: null, tier: 'standard' })
  // a missing provider likewise: nothing carried over
  assert.deepEqual(resolveChoice(m, { model: 'gpt-iota', effort: 'max', tier: 'flex' }),
    { provider: 'anthropic', model: 'claude-beta', effort: null, tier: 'standard' })
  // flex where the provider has none drops to Standard, the valid effort stays
  assert.deepEqual(resolveChoice(m, { provider: 'anthropic', model: 'claude-alpha', effort: 'high', tier: 'flex' }),
    { provider: 'anthropic', model: 'claude-alpha', effort: 'high', tier: 'standard' })
  // an unlisted saved model: the provider's default model and Default effort (flex is the provider's, kept)
  assert.deepEqual(resolveChoice(m, { provider: 'gemini', model: 'gemini-unlisted', effort: 'low', tier: 'flex' }),
    { provider: 'gemini', model: 'gemini-delta', effort: null, tier: 'flex' })
  // `minimal` is not a gemini-zeta or gemini-delta level; gemini-epsilon's medium is
  assert.equal(resolveChoice(m, { provider: 'gemini', model: 'gemini-zeta', effort: 'minimal', tier: 'standard' }).effort, null)
  assert.equal(resolveChoice(m, { provider: 'gemini', model: 'gemini-delta', effort: 'minimal', tier: 'standard' }).effort, null)
  assert.equal(resolveChoice(m, { provider: 'gemini', model: 'gemini-delta', effort: 'low', tier: 'standard' }).effort, 'low')
  assert.equal(resolveChoice(m, { provider: 'gemini', model: 'gemini-epsilon', effort: 'medium', tier: 'standard' }).effort, 'medium')
})

test('saved choice round-trips through localStorage', () => {
  const c = { provider: 'gemini', model: 'gemini-zeta', effort: 'low', tier: 'flex' } as const
  saveChoice(c)
  assert.deepEqual(loadChoice(), c)
})

test('changing provider and model', () => {
  const m = meta()
  const cur = { provider: 'openai', model: 'gpt-iota', effort: 'max', tier: 'flex' } as const
  assert.deepEqual(withProvider(m, cur, 'gemini'),
    { provider: 'gemini', model: 'gemini-delta', effort: null, tier: 'flex' })
  assert.deepEqual(withProvider(m, cur, 'anthropic'),
    { provider: 'anthropic', model: 'claude-beta', effort: null, tier: 'standard' })
  assert.deepEqual(withModel(m, cur, 'gpt-kappa'), { ...cur, model: 'gpt-kappa' })
  const gem = { provider: 'gemini', model: 'gemini-zeta', effort: 'medium', tier: 'standard' } as const
  assert.equal(withModel(m, gem, 'gemini-epsilon').effort, 'medium') // gemini-epsilon takes medium
  assert.equal(withModel(m, gem, 'gemini-eta').effort, 'medium')
  const lite = { ...gem, model: 'gemini-eta', effort: 'minimal' } as const
  assert.equal(withModel(m, lite, 'gemini-zeta').effort, null) // only gemini-eta takes minimal
  assert.equal(withModel(m, lite, 'gemini-epsilon').effort, null)
  assert.equal(withModel(m, lite, 'gemini-delta').effort, null)
})

test('handoff is a complete setting: saved effort and tier never survive', () => {
  const m = meta()
  const current = resolveChoice(m, saved) // openai / gpt-iota / max / flex
  // provider + model only: Default effort, Standard
  assert.deepEqual(applyHandoff(m, { ...none, provider: 'anthropic', model: 'claude-alpha' }, current),
    { provider: 'anthropic', model: 'claude-alpha', effort: null, tier: 'standard' })
  // with effort and flex
  assert.deepEqual(
    applyHandoff(m, { provider: 'gemini', model: 'gemini-zeta', effort: 'low', tier: 'flex' }, current),
    { provider: 'gemini', model: 'gemini-zeta', effort: 'low', tier: 'flex' })
  assert.deepEqual(
    applyHandoff(m, { provider: 'gemini', model: 'gemini-eta', effort: 'minimal', tier: 'flex' }, current),
    { provider: 'gemini', model: 'gemini-eta', effort: 'minimal', tier: 'flex' })
  // an effort the model does not take and flex the provider lacks are dropped
  assert.deepEqual(
    applyHandoff(m, { provider: 'gemini', model: 'gemini-epsilon', effort: 'minimal', tier: 'standard' }, current),
    { provider: 'gemini', model: 'gemini-epsilon', effort: null, tier: 'standard' })
  assert.deepEqual(
    applyHandoff(m, { provider: 'anthropic', model: 'claude-gamma', effort: 'minimal', tier: 'flex' }, current),
    { provider: 'anthropic', model: 'claude-gamma', effort: null, tier: 'standard' })
  // a provider alone: its default model
  assert.deepEqual(applyHandoff(m, { ...none, provider: 'gemini' }, current),
    { provider: 'gemini', model: 'gemini-delta', effort: null, tier: 'standard' })
  // a model alone names its provider
  assert.deepEqual(applyHandoff(m, { ...none, model: 'gpt-kappa' }, current),
    { provider: 'openai', model: 'gpt-kappa', effort: null, tier: 'standard' })
  // a model of another provider than the one named: the model is dropped for that provider's default
  assert.deepEqual(applyHandoff(m, { ...none, provider: 'gemini', model: 'gpt-theta' }, current),
    { provider: 'gemini', model: 'gemini-delta', effort: null, tier: 'standard' })
})

test('handoff: an unkeyed provider or unknown model is ignored', () => {
  const m = meta(['anthropic'])
  const current = resolveChoice(m, null)
  assert.equal(applyHandoff(m, { ...none, provider: 'openai', model: 'gpt-theta' }, current), null)
  assert.equal(applyHandoff(m, { ...none, provider: 'nope', model: 'nope' }, current), null)
  // an unusable provider, a usable model: the model's provider is used
  assert.deepEqual(applyHandoff(m, { ...none, provider: 'openai', model: 'claude-alpha', effort: 'low' }, current),
    { provider: 'anthropic', model: 'claude-alpha', effort: 'low', tier: 'standard' })
})

test('handoff with only ai_effort / ai_tier changes just those, when valid', () => {
  const m = meta()
  const current = { provider: 'gemini', model: 'gemini-zeta', effort: 'low', tier: 'standard' } as const
  assert.deepEqual(applyHandoff(m, { ...none, effort: 'high', tier: 'flex' }, current),
    { ...current, effort: 'high', tier: 'flex' })
  assert.equal(applyHandoff(m, { ...none, effort: 'max' }, current), null) // not a level of this model
  assert.equal(applyHandoff(m, { ...none, tier: 'flex' }, { ...current, provider: 'anthropic', model: 'claude-alpha' }), null)
})

// ---- review-fixes-spec H: the five cases, end to end ------------------------------------
// Each case loads a fresh copy of the module (its HANDOFF is read from the address bar at
// import), then does what Assistant.tsx does when /meta arrives.
let boots = 0
async function boot(url: string, savedChoice: Record<string, string | null> | null = null) {
  const u = new URL(url)
  const replaced: string[] = []
  Object.assign(globalThis, {
    window: {
      location: { href: u.href, search: u.search },
      history: { state: null, replaceState: (_s: unknown, _t: string, to: URL) => replaced.push(String(to)) },
      localStorage: { getItem: () => null, setItem: () => undefined },
    },
  })
  const mod = await import(`../src/lib/assistantChoice.ts?boot=${++boots}`)
  const m = meta()
  let choice = mod.resolveChoice(m, savedChoice)
  const handed = mod.HANDOFF && mod.applyHandoff(m, mod.HANDOFF, choice)
  if (handed) choice = handed
  return { choice, bar: replaced.at(-1) ?? null, replaced }
}
const at = 'http://127.0.0.1:8001/'

test('H1: provider, model, effort and flex; the bar keeps ?assistant=1', async () => {
  const r = await boot(`${at}?assistant=1&ai_provider=openai&ai_model=gpt-iota&ai_effort=xhigh&ai_tier=flex`)
  assert.deepEqual(r.choice, { provider: 'openai', model: 'gpt-iota', effort: 'xhigh', tier: 'flex' })
  assert.equal(r.bar, `${at}?assistant=1`)
})

test('H2: a handoff is a complete setting; what was saved does not survive', async () => {
  const r = await boot(`${at}?assistant=1&ai_provider=anthropic&ai_model=claude-beta`,
    { provider: 'gemini', model: 'gemini-epsilon', effort: 'low', tier: 'flex' })
  assert.deepEqual(r.choice, { provider: 'anthropic', model: 'claude-beta', effort: null, tier: 'standard' })
  assert.equal(r.bar, `${at}?assistant=1`)
})

test('H3: a model alone names its provider', async () => {
  const r = await boot(`${at}?ai_model=gpt-theta`)
  assert.deepEqual(r.choice, { provider: 'openai', model: 'gpt-theta', effort: null, tier: 'standard' })
  assert.equal(r.bar, at)
})

test('H4: minimal is not a gemini-zeta level', async () => {
  const r = await boot(`${at}?ai_provider=gemini&ai_model=gemini-zeta&ai_effort=minimal`)
  assert.deepEqual(r.choice, { provider: 'gemini', model: 'gemini-zeta', effort: null, tier: 'standard' })
})

test('H5: other parameters and the hash stay in the bar; gemini-epsilon takes medium', async () => {
  const r = await boot(`${at}?x=1&ai_provider=gemini&ai_model=gemini-epsilon&ai_effort=medium#h`)
  assert.deepEqual(r.choice, { provider: 'gemini', model: 'gemini-epsilon', effort: 'medium', tier: 'standard' })
  assert.equal(r.bar, `${at}?x=1#h`)
})

test('H: no ai_* parameters leaves the address bar alone', async () => {
  const r = await boot(`${at}?assistant=1`)
  assert.deepEqual(r.replaced, [])
})
