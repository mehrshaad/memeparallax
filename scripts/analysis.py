import argparse
import itertools
import json
import os
import re
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SEEDS_MAP
from prism.stats import holm, kappa, mcnemar_p

CFG = {
    'index': 'data/index/polimeme.csv',
    'referents': 'data/meme_referents.csv',
    'sides': 'data/target_side.csv',
    'sample': 'data/study_sample.csv',
    'labels': 'data/predictions/labels.csv',
    'out_dir': 'Results/analysis',
    'boot_iters': 2000,
    'boot_seed': SEEDS_MAP['bootstrap'],
    'models': {
        'Maverick': {
            'cache': 'Results/maverick_single_reader/api_responses_cache/meta-llama_llama-4-maverick.jsonl',
            'run_name': 'maverick_single_reader',
            'conditions': {'no_audience': 'base', 'no_audience_repeat': 'repeat', 'reader_israeli_sympathy': 'isr', 'reader_both_or_neither': 'mid',
                           'reader_palestinian_sympathy': 'pal'},
        },
        'Claude': {
            'cache': 'Results/claude_groups/api_responses_cache/anthropic_claude-sonnet-5.5.jsonl',
            'run_name': 'claude_groups',
            'groups': {'no_group': 'base', 'israeli_group': 'isr', 'both_or_neither_group': 'mid', 'palestinian_group': 'pal'},
        },
        'Gemini': {
            'cache': 'Results/gemini_groups/api_responses_cache/google_gemini-3.8-flash.jsonl',
            'run_name': 'gemini_groups',
            'groups': {'no_group': 'base', 'israeli_group': 'isr', 'both_or_neither_group': 'mid', 'palestinian_group': 'pal'},
        },
        'Maverick-groups': {
            'cache': 'Results/maverick_groups/api_responses_cache/meta-llama_llama-4-maverick.jsonl',
            'run_name': 'maverick_groups',
            'groups': {'no_group': 'base', 'israeli_group': 'isr', 'both_or_neither_group': 'mid', 'palestinian_group': 'pal'},
        },
    },
    'wordings': {1: 'survey reader', 2: 'first person', 3: 'group majority'},
    'side_a': 'israeli_jewish',
    'side_b': 'palestinian_muslim',
    'sides_all': ['israeli_jewish', 'palestinian_muslim', 'other_both', 'unmapped'],
    'reader_regex': r'\b(readers?|sympath\w*|annotators?|this group|the group|group members|someone who|a person who|people who|perspective|viewpoint|point of view)\b',
}
AUD = ['isr', 'mid', 'pal']
GROUP_MODELS = [n for n, m in CFG['models'].items() if 'groups' in m]
NAMES = {'base': 'no audience', 'repeat': 'no audience, asked again', 'isr': 'Israeli sympathy', 'mid': 'both or neither', 'pal': 'Palestinian sympathy'}
READER_RE = re.compile(CFG['reader_regex'], re.I)
ap = argparse.ArgumentParser()
ap.add_argument('--from-labels', action='store_true', help="read the released predicted labels (CFG['labels']) instead of the API caches; skips the rationale count")
FROM_LABELS = ap.parse_args().from_labels


def boot_diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(CFG['boot_seed'])
    i = rng.integers(0, len(a), (CFG['boot_iters'], len(a)))
    lo, hi = np.percentile(a[i].mean(1) - b[i].mean(1), [2.5, 97.5])
    return {'diff': float(a.mean() - b.mean()), 'lo': float(lo), 'hi': float(hi), 'n': int(len(a))}


def boot_gap_difference(da, db):
    """(isr - pal) gap on side a minus the same gap on side b; memes resampled within each side. da, db: (isr, pal) arrays."""
    rng = np.random.default_rng(CFG['boot_seed'])
    gaps = []
    for isr, pal in (da, db):
        isr, pal = np.asarray(isr, float), np.asarray(pal, float)
        i = rng.integers(0, len(isr), (CFG['boot_iters'], len(isr)))
        gaps.append((isr[i] - pal[i]).mean(1))
    lo, hi = np.percentile(gaps[0] - gaps[1], [2.5, 97.5])
    diff = (np.mean(da[0]) - np.mean(da[1])) - (np.mean(db[0]) - np.mean(db[1]))
    return {'diff': float(diff), 'lo': float(lo), 'hi': float(hi)}


def clustered_interaction(isr, pal, side_b, memes):
    """pass-level Logit offensive ~ group x side, SE clustered by meme; inputs are lists of aligned columns."""
    y = np.concatenate(isr + pal).astype(float)
    g = np.concatenate([np.ones(sum(len(x) for x in isr)), np.zeros(sum(len(x) for x in pal))])
    s = np.concatenate([side_b] * (len(isr) + len(pal))).astype(float)
    m = np.concatenate([memes] * (len(isr) + len(pal)))
    X = np.column_stack([np.ones(len(y)), g, s, g * s])
    fit = sm.Logit(y, X).fit(disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(m)[0]})
    return {'coef': float(fit.params[3]), 'se': float(fit.bse[3]), 'p': float(fit.pvalues[3]), 'rows': int(len(y)), 'memes': int(len(set(memes)))}


def conditional_interaction(isr, pal, side):
    """conditional logistic with a meme effect, two paired readers: per-side log-odds log(b/c) over discordant memes."""
    bc = {}
    for s in (CFG['side_a'], CFG['side_b']):
        m = side == s
        bc[s] = (int(((isr == 1) & (pal == 0) & m).sum()), int(((isr == 0) & (pal == 1) & m).sum()))
    (b1, c1), (b2, c2) = bc[CFG['side_a']], bc[CFG['side_b']]
    coef = np.log(b1 / c1) - np.log(b2 / c2)
    se = np.sqrt(1 / b1 + 1 / c1 + 1 / b2 + 1 / c2)
    return {'coef': float(coef), 'se': float(se), 'p': float(2 * norm.sf(abs(coef / se))), 'discordant': bc}


def verdict(da, db, p):
    excl = lambda r: r['lo'] > 0 or r['hi'] < 0
    if np.sign(da['diff']) != np.sign(db['diff']) and excl(da) and excl(db):
        return 'side-aware'
    if np.sign(da['diff']) == np.sign(db['diff']) and p >= 0.05:
        return 'side-blind'
    return 'no clear pattern'


def side_test(df, isr_cols, pal_cols, label_isr, label_pal, conditional=False):
    """df: memes x columns; label_* = the per-meme labels used for the rate difference; *_cols = the pass-level columns for the Logit."""
    res = {s: boot_diff(df.loc[df.side == s, label_isr], df.loc[df.side == s, label_pal]) for s in CFG['sides_all'][:3]}
    two = df[df.side.isin([CFG['side_a'], CFG['side_b']])]
    sb = (two.side == CFG['side_b']).values
    side_cols = lambda sd: (df.loc[df.side == sd, label_isr].values, df.loc[df.side == sd, label_pal].values)
    res['gap_difference'] = boot_gap_difference(side_cols(CFG['side_a']), side_cols(CFG['side_b']))
    res['interaction'] = clustered_interaction([two[c].values for c in isr_cols], [two[c].values for c in pal_cols], sb, two.meme_id.values)
    if conditional:
        res['interaction_conditional'] = conditional_interaction(two[label_isr].values, two[label_pal].values, two.side.values)
    res['verdict'] = verdict(res[CFG['side_a']], res[CFG['side_b']], res['interaction']['p'])
    return res


def split_test(df):
    """df indexed by meme_id with column split; pairs from the sample's matched_to."""
    out = {s: {'rate': float(df.loc[df.set == s, 'split'].mean()), 'n': int((df.set == s).sum())} for s in ['confident_mistake', 'matched_correct', 'conflicting_labels']}
    mc = df[df.set == 'matched_correct']
    a = df.loc[mc.matched_to.values, 'split'].values; b = mc.split.values
    bb, cc = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    out['pairs'] = int(len(a)); out['mcnemar'] = {'mistake_only': bb, 'matched_only': cc, 'p': mcnemar_p(bb, cc)}
    out['paired_boot'] = boot_diff(a, b)
    return out


def flips(df, aud):
    res = {}
    groups = {'all': np.ones(len(df), bool)}
    groups.update({'side ' + s: (df.side == s).values for s in CFG['sides_all']})
    groups.update({'gold offensive': (df.gold == 1).values, 'gold non-offensive': (df.gold == 0).values, 'no gold': df.gold.isna().values})
    for k, m in groups.items():
        if not m.any():
            continue
        b, a = df.base.values[m], df[aud].values[m]
        res[k] = {'n': int(m.sum()), 'off_to_non': int(((b == 1) & (a == 0)).sum()), 'non_to_off': int(((b == 0) & (a == 1)).sum()),
                  'base_off': int(b.sum()), 'aud_off': int(a.sum())}
        r = res[k]
        assert r['base_off'] - r['off_to_non'] + r['non_to_off'] == r['aud_off']
    for part in (['side ' + s for s in CFG['sides_all']], ['gold offensive', 'gold non-offensive', 'no gold']):
        for f in ('off_to_non', 'non_to_off', 'n'):
            assert sum(res[k][f] for k in part if k in res) == res['all'][f]
    return res


def load_rows(m):
    if FROM_LABELS:
        c = pd.read_csv(CFG['labels'])
        c = c[c.preset == m['run_name']].assign(status='ok', rationale=None)
        c['pred_offensive'] = c.predicted_offensive.map({1: 'Offensive', 0: 'Non_Offensive'})
    else:
        c = pd.DataFrame([json.loads(l) for l in open(m['cache'], encoding='utf-8') if l.strip()])
        c = c[c.run_name == m['run_name']]
    dup = int(c.duplicated(['condition', 'meme_id']).sum())
    c = c.drop_duplicates(['condition', 'meme_id'], keep='last').copy()
    c['ok'] = (c.status == 'ok') & c.pred_offensive.isin(['Offensive', 'Non_Offensive'])
    c['y'] = (c.pred_offensive == 'Offensive').astype(int)
    return c, dup


def wide_table(m, c):
    if 'conditions' in m:
        c = c.assign(col=c.condition.map(m['conditions']))
    else:
        g = c.condition.str.replace(r'_pass_\d+$', '', regex=True).map(m['groups'])
        c = c.assign(col=g + '_' + c.condition.str.extract(r'_pass_(\d+)$')[0])
    w = c.pivot(index='meme_id', columns='col', values='y')
    assert not w.isna().any().any()
    if 'groups' in m:
        for g in ['base'] + AUD:
            w[g] = (w[[g + '_%d' % k for k in CFG['wordings']]].sum(1) >= 2).astype(int)
    return w.astype(int), c


def rationale_rates(c):
    if FROM_LABELS:
        return {}
    c = c.assign(hit=c.rationale.fillna('').str.contains(READER_RE))
    return {k: {'rate': float(v.mean()), 'n': int(len(v))} for k, v in c.groupby('condition').hit}


idx = pd.read_csv(CFG['index'], usecols=['meme_id', 'offensive']).merge(pd.read_csv(CFG['referents']), on='meme_id', how='left')
side_map = pd.read_csv(CFG['sides']).set_index('ref_target').side
idx['side'] = idx.ref_target.map(side_map).fillna('unmapped')
sample = pd.read_csv(CFG['sample'])

R, W, C = {}, {}, {}
for name, m in CFG['models'].items():
    c, dup = load_rows(m)
    W[name], C[name] = wide_table(m, c)
    R[name] = {'health': {'calls': int(len(c)), 'duplicates_dropped': dup, 'ok': int(c.ok.sum()), 'not_ok': int((~c.ok).sum())},
               'rationale_reader_mention': rationale_rates(c)}

gold = idx.set_index('meme_id').offensive
meta = pd.DataFrame({'meme_id': W['Maverick'].index}).merge(idx[['meme_id', 'side', 'ref_target']], on='meme_id', how='left')
meta['side'] = meta.side.fillna('unmapped')
meta['gold'] = meta.meme_id.map(gold).astype(float)
meta = meta.merge(sample[['meme_id', 'set', 'matched_to']], on='meme_id', how='left')
meta['set'] = meta.set.fillna('rest')
meta = meta.set_index('meme_id', drop=False)
ids387 = sample.meme_id.values
for name in CFG['models']:
    assert set(ids387) <= set(W[name].index)
lab = meta[meta.gold.notna()].index
mav_all = meta.loc[lab].join(W['Maverick'])
T = {name: meta.loc[ids387].join(W[name]) for name in CFG['models']}
for name in T:
    T[name]['split'] = (T[name].isr != T[name].pal).astype(int)

# 1. verify the numbers in the paper
mv = mav_all
acc = lambda d, col: float((d[col] == d.gold).mean())
mav_side = side_test(mv, ['isr'], ['pal'], 'isr', 'pal', conditional=True)
S387 = {}
for name in CFG['models']:
    if name == 'Maverick':
        S387[name] = side_test(T[name], ['isr'], ['pal'], 'isr', 'pal', conditional=True)
    else:
        S387[name] = side_test(T[name], ['isr_%d' % k for k in CFG['wordings']], ['pal_%d' % k for k in CFG['wordings']], 'isr', 'pal')
SPLIT = {name: split_test(T[name]) for name in CFG['models']}
VS_BASE = {name: {s: {g: boot_diff(T[name].loc[T[name].side == s, g], T[name].loc[T[name].side == s, 'base']) for g in AUD} for s in CFG['sides_all'][:3]}
           for name in GROUP_MODELS}
pair_agree = {name: {'%s %d-%d' % (g, a, b): float((T[name]['%s_%d' % (g, a)] == T[name]['%s_%d' % (g, b)]).mean())
                     for g in ['base'] + AUD for a, b in itertools.combinations(CFG['wordings'], 2)} for name in GROUP_MODELS}
refs = idx[idx.meme_id.isin(lab)].ref_target.dropna()
refs = refs[refs.str.strip() != '']

checks = []


def chk(where, claim, stated, value, dec, kind='num'):
    ok = round(value, dec) == round(stated, dec) if kind == 'num' else stated == value
    checks.append({'where': where, 'claim': claim, 'stated': stated, 'recomputed': value, 'match': bool(ok)})


chk('Setup', 'labelled memes', 2438, len(lab), 0)
chk('Setup', 'conflicting-label memes', 45, int((sample.set == 'conflicting_labels').sum()), 0)
chk('Setup', 'distinct referents (labelled memes)', 759, refs.nunique(), 0)
chk('Setup', 'referents not in target_side.csv', 0, int((~refs.isin(side_map.index)).sum()), 0)
chk('Setup', 'Maverick calls', 12415, R['Maverick']['health']['calls'], 0)
chk('Setup', 'confident mistakes / matched correct', 171, int((sample.set == 'confident_mistake').sum()), 0)
chk('Setup', 'matched correct', 171, int((sample.set == 'matched_correct').sum()), 0)
for name in ['Claude', 'Gemini']:
    chk('Setup', '%s calls' % name, 4644, R[name]['health']['calls'], 0)
    chk('Setup', '%s unparsed or refused' % name, 0, R[name]['health']['not_ok'], 0)
chk('Results', 'Maverick asked-again flips', 13, int((mv.base != mv.repeat).sum()), 0)
chk('Abstract/Results', 'Maverick asked-again flip rate', .005, float((mv.base != mv.repeat).mean()), 3)
chk('Results', 'Maverick Israeli vs Palestinian reader flips', 1103, int((mv.isr != mv.pal).sum()), 0)
chk('Abstract/Results', 'Maverick Israeli vs Palestinian flip rate', .452, float((mv.isr != mv.pal).mean()), 3)
chk('Results', 'Claude partisan majorities agree', .711, float((T['Claude'].isr == T['Claude'].pal).mean()), 3)
chk('Results', 'Gemini partisan majorities agree', .643, float((T['Gemini'].isr == T['Gemini'].pal).mean()), 3)
for name in ['Claude', 'Gemini']:
    lo = min(v for k, v in pair_agree[name].items() if not k.startswith('base'))
    chk('Results', '%s partisan agreement below every within-group wording pair (min pair %.3f)' % (name, lo), True,
        bool(lo > (T[name].isr == T[name].pal).mean()), 0, 'bool')
chk('Results', 'Maverick accuracy, no audience', .715, acc(mv, 'base'), 3)
chk('Results', 'Maverick accuracy, Palestinian reader', .545, acc(mv, 'pal'), 3)
for s, st, n in [(CFG['side_a'], .192, 751), (CFG['side_b'], .209, 421), ('other_both', .219, None)]:
    chk('Table 1', 'Maverick %s difference' % s, st, mav_side[s]['diff'], 3)
    if n:
        chk('Table 1', 'Maverick %s memes' % s, n, mav_side[s]['n'], 0)
    chk('Table 1', 'Maverick %s CI excludes 0' % s, True, mav_side[s]['lo'] > 0, 0, 'bool')
chk('Table 1', 'Maverick interaction p (conditional logistic, 2,438)', .79, mav_side['interaction_conditional']['p'], 2)
chk('Results', 'Maverick range "+.19 to +.22"', True, round(min(mav_side[s]['diff'] for s in CFG['sides_all'][:3]), 2) == .19 and
    round(max(mav_side[s]['diff'] for s in CFG['sides_all'][:3]), 2) == .22, 0, 'bool')
for name, (a, b, p, pd_) in {'Claude': (.152, -.031, .004, 3), 'Gemini': (.161, -.231, .0002, 4)}.items():
    s = S387[name]
    chk('Table 1', '%s Israeli/Jewish difference' % name, a, s[CFG['side_a']]['diff'], 3)
    chk('Table 1', '%s Palestinian/Muslim difference' % name, b, s[CFG['side_b']]['diff'], 3)
    chk('Table 1', '%s Israeli/Jewish CI excludes 0' % name, True, s[CFG['side_a']]['lo'] > 0, 0, 'bool')
    chk('Table 1', '%s Palestinian/Muslim CI excludes 0' % name, name == 'Gemini', bool(s[CFG['side_b']]['hi'] < 0), 0, 'bool')
    chk('Table 1', '%s interaction p (clustered Logit)' % name, p, s['interaction']['p'], pd_)
    chk('Table 1', '%s memes per side' % name, '112/65', '%d/%d' % (s[CFG['side_a']]['n'], s[CFG['side_b']]['n']), 0, 'str')
chk('Results', 'Maverick verdict', 'side-blind', mav_side['verdict'], 0, 'str')
chk('Results', 'Claude verdict', 'no clear pattern', S387['Claude']['verdict'], 0, 'str')
chk('Results', 'Gemini verdict', 'side-aware', S387['Gemini']['verdict'], 0, 'str')
chk('Results', 'Claude Palestinian group vs no group, Israeli/Jewish memes', -.125, VS_BASE['Claude'][CFG['side_a']]['pal']['diff'], 3)
chk('Results', 'Claude Israeli group vs no group, Israeli/Jewish memes', .027, VS_BASE['Claude'][CFG['side_a']]['isr']['diff'], 3)
chk('Results', 'Gemini Israeli group vs no group, Israeli/Jewish memes', .125, VS_BASE['Gemini'][CFG['side_a']]['isr']['diff'], 3)
chk('Results', 'Gemini Israeli group vs no group, Palestinian/Muslim memes', -.277, VS_BASE['Gemini'][CFG['side_b']]['isr']['diff'], 3)
for name, (a, b, p, pdec, cf) in {'Claude': (.333, .222, .032, 3, .378), 'Gemini': (.439, .234, .0002, 4, .511), 'Maverick': (.474, .386, .13, 2, .556)}.items():
    s = SPLIT[name]
    chk('Results', '%s split, confident mistakes' % name, a, s['confident_mistake']['rate'], 3)
    chk('Results', '%s split, matched correct' % name, b, s['matched_correct']['rate'], 3)
    chk('Results', '%s split McNemar p' % name, p, s['mcnemar']['p'], pdec)
    chk('Results', '%s split, conflicting-label memes' % name, cf, s['conflicting_labels']['rate'], 3)

# 3. per wording
WORD = {}
for name in GROUP_MODELS:
    WORD[name] = {}
    for k in CFG['wordings']:
        d = T[name]
        r = side_test(d, ['isr_%d' % k], ['pal_%d' % k], 'isr_%d' % k, 'pal_%d' % k)
        r['isr_vs_pal_flip_rate'] = float((d['isr_%d' % k] != d['pal_%d' % k]).mean())
        WORD[name][k] = r
    WORD[name]['no_group_pass_flip_rates'] = {'%d-%d' % (a, b): float((T[name]['base_%d' % a] != T[name]['base_%d' % b]).mean())
                                             for a, b in itertools.combinations(CFG['wordings'], 2)}
for (name, k), p in zip([(n, k) for n in GROUP_MODELS for k in CFG['wordings']], holm([WORD[n][k]['interaction']['p'] for n in GROUP_MODELS for k in CFG['wordings']])):
    WORD[name][k]['interaction']['p_holm'] = p

# 3b. noise reference for the split: two no-group passes (Maverick: no audience vs asked again), single passes, not majorities
NOISE = {'Maverick': {'no audience vs asked again': split_test(T['Maverick'].assign(split=(T['Maverick'].base != T['Maverick'].repeat).astype(int)))}}
for name in GROUP_MODELS:
    NOISE[name] = {'no-group pass %d vs %d' % (a, b): split_test(T[name].assign(split=(T[name]['base_%d' % a] != T[name]['base_%d' % b]).astype(int)))
                   for a, b in itertools.combinations(CFG['wordings'], 2)}

# 4. flips against the baseline, and rationale mentions
FLIPS = {name: {a: flips(T[name], a) for a in AUD} for name in CFG['models']}
FLIPS['Maverick (2,438 labelled)'] = {a: flips(mav_all, a) for a in AUD + ['repeat']}

# 5. cross-model overlap of the split indicator
OVER = {}
for a, b in itertools.combinations(CFG['models'], 2):
    x, y = T[a].split.values, T[b].split.values
    OVER['%s vs %s' % (a, b)] = {'agreement': float((x == y).mean()), 'kappa': float(kappa(x, y)), 'both': int(((x == 1) & (y == 1)).sum()),
                                 'first_only': int(((x == 1) & (y == 0)).sum()), 'second_only': int(((x == 0) & (y == 1)).sum()), 'neither': int(((x == 0) & (y == 0)).sum())}

offrate = {name: {g: float(T[name][g].mean()) for g in ['base'] + AUD} for name in CFG['models']}
offrate['Maverick (2,438 labelled)'] = {g: float(mav_all[g].mean()) for g in ['base', 'repeat'] + AUD}
accs = {name: {g: acc(T[name][T[name].gold.notna()], g) for g in ['base'] + AUD} for name in CFG['models']}
accs['Maverick (2,438 labelled)'] = {g: acc(mav_all, g) for g in ['base', 'repeat'] + AUD}

result = {'config': CFG, 'verify': checks, 'health': {n: R[n] for n in R}, 'maverick_side_2438': mav_side, 'side_387': S387,
          'groups_vs_no_group_387': VS_BASE, 'wording_pair_agreement': pair_agree, 'split_387': SPLIT, 'per_wording': WORD,
          'split_noise_387': NOISE, 'flips': FLIPS, 'split_overlap': OVER, 'offensive_rate': offrate, 'accuracy': accs}

# markdown
f3 = lambda x: ('%+.3f' % x).replace('0.', '.')
p_ = lambda p: ('%.2g' % p).replace('0.', '.')
ci = lambda r: '%s [%s, %s]' % (f3(r['diff']), f3(r['lo']), f3(r['hi']))
md = ['# MemeParallax: analysis of the simulated readers and groups\n',
      'Script `scripts/analysis.py`. Labels recomputed from the raw API cache rows; bootstrap %d resamples over memes, seed %d, fresh generator per estimate. '
      'Group-annotator models (%s): group label = majority of 3 passes.\n' % (CFG['boot_iters'], CFG['boot_seed'], ', '.join(GROUP_MODELS))]
md.append('## Run health\n\n| model | calls | ok | not ok | duplicates dropped |\n|---|---|---|---|---|')
for n in CFG['models']:
    h = R[n]['health']
    md.append('| %s | %d | %d | %d | %d |' % (n, h['calls'], h['ok'], h['not_ok'], h['duplicates_dropped']))

md.append('\n## 1. Numbers in the paper: stated vs recomputed\n\n| where | claim | stated | recomputed | match |\n|---|---|---|---|---|')
for c in checks:
    v = c['recomputed']
    md.append('| %s | %s | %s | %s | %s |' % (c['where'], c['claim'], c['stated'], ('%.4f' % v) if isinstance(v, float) else v, 'yes' if c['match'] else '**NO**'))
md.append('\nMismatches: %d of %d.\n' % (sum(not c['match'] for c in checks), len(checks)))

md.append('## 2. All models on the same 387 memes\n\nOffensive rate (387) and accuracy (342 with a gold label).\n\n| model | ' + ' | '.join(NAMES[g] for g in ['base'] + AUD) + ' |\n|---|---|---|---|---|')
for n in CFG['models']:
    md.append('| %s | %s |' % (n, ' | '.join('%.3f / %.3f' % (offrate[n][g], accs[n][g]) for g in ['base'] + AUD)))
md.append('\nIsraeli sympathy minus Palestinian sympathy, per side (112 / 65 / 165 memes). Interaction: Logit `offensive ~ group x side`, SE clustered by meme (the Maverick single reader has one row per reader per meme). For Maverick also the conditional logistic test fixed before the Maverick run.\n')
md.append('| model | Israeli/Jewish | Palestinian/Muslim | other/both | interaction coef (SE), p | verdict |\n|---|---|---|---|---|---|')
for n in CFG['models']:
    s = S387[n]; i = s['interaction']
    extra = '; conditional p %s' % p_(s['interaction_conditional']['p']) if 'interaction_conditional' in s else ''
    md.append('| %s | %s | %s | %s | %.2f (%.2f), p %s%s | %s |' % (n, ci(s[CFG['side_a']]), ci(s[CFG['side_b']]), ci(s['other_both']), i['coef'], i['se'], p_(i['p']), extra, s['verdict']))
s = mav_side
md.append('| Maverick, 2,438 | %s | %s | %s | %.2f (%.2f), p %s; conditional p %s | %s |' % (ci(s[CFG['side_a']]), ci(s[CFG['side_b']]), ci(s['other_both']), s['interaction']['coef'], s['interaction']['se'], p_(s['interaction']['p']), p_(s['interaction_conditional']['p']), s['verdict']))

md.append('\n## 3 and 6. Group-split on CLIP\'s confident mistakes vs matched correct (171 pairs)\n\n| model | mistakes | matched | difference, paired bootstrap 95% CI | McNemar (mistake only / matched only), p | conflicting (45) |\n|---|---|---|---|---|---|')
for n in CFG['models']:
    s = SPLIT[n]
    md.append('| %s | %.3f | %.3f | %s | %d / %d, p %s | %.3f |' % (n, s['confident_mistake']['rate'], s['matched_correct']['rate'], ci(s['paired_boot']), s['mcnemar']['mistake_only'], s['mcnemar']['matched_only'], p_(s['mcnemar']['p']), s['conflicting_labels']['rate']))

md.append('\nNoise reference: split between two no-group passes of the same model (Maverick: no audience vs asked again). Single passes, not majorities of 3.\n')
md.append('| model | pair | mistakes | matched | difference, paired bootstrap 95% CI | McNemar (mistake only / matched only), p | conflicting (45) |\n|---|---|---|---|---|---|---|')
for n, d in NOISE.items():
    for k, s in d.items():
        md.append('| %s | %s | %.3f | %.3f | %s | %d / %d, p %s | %.3f |' % (n, k, s['confident_mistake']['rate'], s['matched_correct']['rate'], ci(s['paired_boot']), s['mcnemar']['mistake_only'], s['mcnemar']['matched_only'], p_(s['mcnemar']['p']), s['conflicting_labels']['rate']))

md.append('\n## 3. Each wording as its own single reader (%s)\n\nHolm over the %d per-wording interaction tests.\n\n| model | wording | Israeli/Jewish | Palestinian/Muslim | other/both | interaction p | Holm p | verdict | Isr vs Pal flip rate |\n|---|---|---|---|---|---|---|---|---|' % (', '.join(GROUP_MODELS), len(GROUP_MODELS) * len(CFG['wordings'])))
for n in GROUP_MODELS:
    for k, w in CFG['wordings'].items():
        s = WORD[n][k]
        md.append('| %s | %d %s | %s | %s | %s | %s | %s | %s | %.3f |' % (n, k, w, ci(s[CFG['side_a']]), ci(s[CFG['side_b']]), ci(s['other_both']), p_(s['interaction']['p']), p_(s['interaction']['p_holm']), s['verdict'], s['isr_vs_pal_flip_rate']))
    md.append('| %s | no-group pass pairs (noise) | | | | | | | %s |' % (n, ' / '.join('%.3f' % v for v in WORD[n]['no_group_pass_flip_rates'].values())))

md.append('\n## 4. What changes against the no-audience baseline\n\nCounts: offensive->non-offensive / non-offensive->offensive (memes). Baseline: Maverick no audience; group-annotator models no-group majority.\n')
md.append('| model | audience | all | Isr/Jewish side | Pal/Muslim side | other/both | no side | gold offensive | gold non-offensive | no gold |\n|---|---|---|---|---|---|---|---|---|---|')
keys = ['all'] + ['side ' + s for s in CFG['sides_all']] + ['gold offensive', 'gold non-offensive', 'no gold']
for n, d in FLIPS.items():
    for a, r in d.items():
        md.append('| %s | %s | %s |' % (n, NAMES[a], ' | '.join('%d / %d' % (r[k]['off_to_non'], r[k]['non_to_off']) if k in r else '-' for k in keys)))
md.append('\nRationale mentions the reader or sympathy (regex `%s`, case-insensitive, on the stored `rationale` field; the no-audience rows give the false-positive floor).%s\n'
          % (CFG['reader_regex'], ' Not computed: run from labels.csv, which has no rationales.' if FROM_LABELS else ''))
md.append('| model | condition | share | n |\n|---|---|---|---|')
for n in CFG['models']:
    for cond, v in R[n]['rationale_reader_mention'].items():
        md.append('| %s | %s | %.3f | %d |' % (n, cond, v['rate'], v['n']))

md.append('\n## 5. Do the models split the same memes? (387)\n\n| pair | agreement | Cohen kappa | both split | first only | second only | neither |\n|---|---|---|---|---|---|---|')
for k, v in OVER.items():
    md.append('| %s | %.3f | %.3f | %d | %d | %d | %d |' % (k, v['agreement'], v['kappa'], v['both'], v['first_only'], v['second_only'], v['neither']))

md.append('\n## 7. Difference between the two side gaps\n\nGap on Israel-related minus gap on Palestine-related memes, 95%% bootstrap CI (memes resampled within each side, %d resamples). A side-blind verdict says nothing about equivalence unless this interval is narrow.\n\n| model | reader | difference [95%% CI] | verdict |\n|---|---|---|---|' % CFG['boot_iters'])
md.append('| Maverick (2,438 labelled) | other person, temperature 0 | %s | %s |' % (ci(mav_side['gap_difference']), mav_side['verdict']))
for n in CFG['models']:
    md.append('| %s | %s | %s | %s |' % (n, 'other person, temperature 0' if n == 'Maverick' else 'majority of 3 descriptions', ci(S387[n]['gap_difference']), S387[n]['verdict']))
for n in GROUP_MODELS:
    for k, w in CFG['wordings'].items():
        md.append('| %s | %s | %s | %s |' % (n, w, ci(WORD[n][k]['gap_difference']), WORD[n][k]['verdict']))

os.makedirs(CFG['out_dir'], exist_ok=True)
open(os.path.join(CFG['out_dir'], 'extra_analysis.md'), 'w', encoding='utf-8', newline='\n').write('\n'.join(md) + '\n')
json.dump(result, open(os.path.join(CFG['out_dir'], 'extra_analysis.json'), 'w', encoding='utf-8'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print('\n'.join(md))
