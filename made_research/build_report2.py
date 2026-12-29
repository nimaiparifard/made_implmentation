"""Persian report: ensemble ideas, diversity map and the new method (MAD-E / GLIDE).
python -m made_research.build_report2  ->  made_research/ensemble_innovation_report_fa.pdf
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'report', 'full_report'))
import h  # noqa: E402
from made_research.analyze_glide import summarize as glide_sum  # noqa: E402
from made_research.analyze_axes import summarize as axes_sum  # noqa: E402

R = os.path.join(HERE, 'results')
LLMS = [('llama_3.2_1B', 'llama-3.2-1B'), ('gemma2_2B', 'gemma-2-2B'), ('smollm2_1.7B', 'smollm2-1.7B')]
LLMS = [(k, n) for k, n in LLMS if os.path.exists(os.path.join(R, f'glide_{k}.csv')) and os.path.exists(os.path.join(R, f'axes_{k}.csv'))
        and len(pd.read_csv(os.path.join(R, f'glide_{k}.csv'))[['dataset', 'seed']].drop_duplicates()) == 8
        and len(pd.read_csv(os.path.join(R, f'axes_{k}.csv'))[['dataset', 'seed']].drop_duplicates()) == 8]


def n(x, d=2):
    return '—' if pd.isna(x) else f'{x:.{d}f}'


def sg(x, d=2):
    return '—' if pd.isna(x) else f'{x:+.{d}f}'


G = {k: glide_sum(k) for k, _ in LLMS}
A = {k: axes_sum(k) for k, _ in LLMS}
NAME = dict(LLMS)

# ---------------------------------------------------------------- literature
NOTE1 = '<p class="small"><b>دیتاست:</b> میانگین Cora و CiteSeer؛ پروتکل supervised با تقسیم ۶۰/۲۰/۲۰ (۶۰٪ گره‌ها آموزش، ۲۰٪ validation، ۲۰٪ تست)؛ ۴ seed (۴۲ تا ۴۵). «ثبت میانگین ۸ جفت» = میانگین روی ۲ دیتاست × ۴ seed. مدل: llama-3.2-1B.</p>'
NOTE2 = '<p class="small"><b>دیتاست:</b> میانگین Cora و CiteSeer؛ پروتکل supervised با تقسیم ۶۰/۲۰/۲۰ (۶۰٪ گره‌ها آموزش، ۲۰٪ validation، ۲۰٪ تست)؛ ۴ seed (۴۲ تا ۴۵). «ثبت میانگین ۸ جفت» = میانگین روی ۲ دیتاست × ۴ seed. سه مدل (llama، gemma، smollm) جدا در ستون‌ها.</p>'
NOTE3 = '<p class="small"><b>دیتاست:</b> میانگین Cora و CiteSeer؛ پروتکل supervised با تقسیم ۶۰/۲۰/۲۰ (۶۰٪ گره‌ها آموزش، ۲۰٪ validation، ۲۰٪ تست)؛ ۴ seed (۴۲ تا ۴۵). «ثبت میانگین ۸ جفت» = میانگین روی ۲ دیتاست × ۴ seed. سه مدل جدا در ستون‌ها.</p>'
NOTE4 = '<p class="small"><b>دیتاست:</b> میانگین Cora و CiteSeer؛ پروتکل supervised با تقسیم ۶۰/۲۰/۲۰ (۶۰٪ گره‌ها آموزش، ۲۰٪ validation، ۲۰٪ تست)؛ ۴ seed (۴۲ تا ۴۵). «ثبت میانگین ۸ جفت» = میانگین روی ۲ دیتاست × ۴ seed. هر سه مدل؛ ماسک‌ها و برچسب‌ها یکی است.</p>'
lit = [
    ('Bagging / Random subspace', 'Breiman 1996؛ Ho 1998 (از حافظه)', 'داده (نمونه‌برداری) / ویژگی', 'در گراف: زیرگراف/زیرویژگی نمونه‌گیری شود. در DIVERGE embedding ثابت است.', 'تا حدی (init، encoder)'),
    ('Boosting', 'Freund & Schapire (از حافظه)؛ AdaGCN — Sun و همکاران، ICLR 2021', 'وزن نمونه‌ها', 'با ۶۰٪ برچسب و آموزش تقریباً کامل، سیگنال وزن‌دهی مجدد کم است.', 'خیر'),
    ('Stacking / meta-learner', 'Wolpert 1992 (از حافظه)', 'ترکیب یادگرفته‌شده', 'همان «learnable head» DIVERGE؛ در آزمایش‌های ما از میانگین ساده بهتر نبود.', 'بله (قبلاً)'),
    ('Mixture of Experts', 'Jacobs 1991 (از حافظه)؛ GMoE — Wang و همکاران 2023؛ Mowst — Zeng و همکاران، ICLR 2024؛ SAGMM', 'گیت per-node', 'دروازه تصمیم می‌گیرد هر گره به کدام متخصص برود (GNN ضعیف/قوی، عمق‌های مختلف).', 'نسخهٔ بدون پارامتر (GLIDE)'),
    ('Dynamic Ensemble Selection', 'KNORA، META-DES — Cruz، Sabourin، Cavalcanti؛ مرور Information Fusion 2018', 'انتخاب per-query بر پایهٔ ناحیهٔ صلاحیت', 'ناحیه با kNN در فضای ویژگی است؛ در گراف می‌توان از همسایگی گراف استفاده کرد. در جست‌وجو مرجع استانداردی برای «ناحیهٔ صلاحیت روی گراف با انتشار صحت» پیدا نشد (یک مقالهٔ نیمه‌نظارتی نزدیک وجود دارد).', 'بله (GLIDE)'),
    ('Negative Correlation Learning', 'Liu & Yao 1999؛ Chen & Yao 2009', 'هدف آموزش', 'جریمهٔ شباهت اعضا در همان آموزش.', 'بله (محور objective)'),
    ('Adaptive Diversity Promoting', 'Pang، Xu، Du، Chen، Zhu — ICML 2019', 'هدف آموزش (روی پیش‌بینی‌های غیرحداکثر)', 'تنوع روی خروجی‌های غیر از کلاس درست؛ مناسب مقاوم‌سازی. پیاده نشد.', 'خیر'),
    ('ECOC', 'Dietterich & Bakiri — JAIR 1995', 'نمایش برچسب', 'هر عضو یک تقسیم دوتایی کلاس‌ها را یاد می‌گیرد؛ تنوع در سطح خروجی. با ۶ تا ۷ کلاس ممکن است؛ پیاده نشد.', 'خیر (پیشنهاد)'),
    ('Deep / Hyper-deep ensembles', 'Lakshminarayanan 2017؛ Wenzel و همکاران، NeurIPS 2020', 'init + هایپرپارامتر', 'تنوع هایپرپارامتر کنار init؛ ما فقط init/encoder را آزموده‌ایم.', 'بخشی'),
    ('BatchEnsemble، MIMO', 'Wen 2020؛ Havasi و همکاران 2021', 'کارایی (وزن مشترک)', 'ارزان‌سازی ensemble؛ دقت را به‌خودی‌خود بالا نمی‌برد.', 'خیر'),
    ('Snapshot ensembles', 'Huang 2017', 'مسیر آموزش', 'اعضا از یک آموزش؛ تنوع کم.', 'خیر'),
    ('Ensemble selection', 'Caruana و همکاران، ICML 2004 (از حافظه)', 'انتخاب اعضا', 'با validation کوچک بیش‌برازش می‌کند (دیدیم).', 'بله'),
    ('مطالعهٔ ۲۰ راهبرد تنوع در GNN', 'arXiv 2510.18370 (۲۰۲۵)', 'init، هایپرپارامتر، معماری، جهت‌دهی، افراز داده', 'مرور تجربی روی ۱۴ مجموعه‌داده؛ دقیقاً سؤال ما در سطح GNN.', 'مرجع مقایسه'),
    ('STAGE، LensGNN', 'Li و همکاران 2024؛ arXiv 2410.16822', 'ensemble GNNها روی embedding LLM / ensemble با LLM', 'STAGE: GNNهای متفاوت روی embedding LLM بدون prompt؛ LensGNN: LLM به‌عنوان ترکیب‌کنندهٔ GNNها.', 'مرتبط مستقیم'),
    ('سنجه‌های تنوع', 'Kuncheva & Whitaker — Machine Learning 2003', 'اندازه‌گیری', 'نویسندگان خودشان در دنیای واقعی ارتباط روشن بین سنجه‌های تنوع و دقت نیافتند؛ در داده‌های ما هم (جدول ۳) همین دیده می‌شود.', 'بله (اندازه‌گیری)'),
]
t_lit = h.table(['روش', 'منبع', 'منبع تنوع', 'نکته برای گراف/DIVERGE', 'آزمایش در این پوشه'], [list(r) for r in lit], rtl_cols=(0, 1, 2, 3, 4))

# ---------------------------------------------------------------- diversity map (llama detail)
AXN = {'init': 'init LoRA (D1)', 'encoder': 'encoder (S2)', 'view': 'گراف/رابطه (S3+S4)', 'propagation': 'انتشار (APPNP/SIGN)', 'input': 'ورودی (ادغام/ABTT)', 'objective': 'هدف آموزش (NCL/تقطیر)'}
llama_key = LLMS[0][0]
o, desc = A[llama_key]
rows = []
for axn, pool in [('init', 'D1'), ('encoder', 'encoder alone'), ('view', 'view alone'), ('propagation', 'propagation alone'), ('input', 'input alone'), ('objective', 'objective alone')]:
    r = desc.loc[pool]
    rows.append([AXN[axn], int(r.n), n(r.mean_member), n(r.test), n(r.oracle), n(r.disagreement), n(r.q_stat, 2)])
rows.append(['همهٔ محورها (کتابخانه)', int(desc.loc['library (all axes)', 'n']), n(desc.loc['library (all axes)', 'mean_member']), n(desc.loc['library (all axes)', 'test']),
             n(desc.loc['library (all axes)', 'oracle']), n(desc.loc['library (all axes)', 'disagreement']), n(desc.loc['library (all axes)', 'q_stat'], 2)])
t_map = h.table(['محور تنوع (فقط همان اعضا)', 'تعداد', 'دقت میانگین عضو', 'دقت ensemble', 'oracle', 'اختلاف‌نظر ٪', 'Q'], rows, rtl_cols=(0,))

# axis effects, all LLMs
ax_rows = []
for axn in ['encoder', 'view', 'propagation', 'input', 'objective']:
    r = [AXN[axn]]
    for k, _ in LLMS:
        o_, d_ = A[k]
        ctrl = o_[o_.kind.str.startswith(f'D1+{axn} vs')].iloc[0]
        drop = o_[o_.kind.str.startswith(f'library minus {axn} vs')].iloc[0]
        r += [f'{sg(ctrl["mean"])} ({ctrl.wins}/8)', f'{sg(drop["mean"])} ({drop.wins}/8)']
    ax_rows.append(r)
hdr = ['محور']
for _, nm in LLMS:
    hdr += [f'افزودن به D1، کنترل هم‌اندازه — {nm}', f'حذف از کتابخانه — {nm}']
t_axes = h.table(hdr, ax_rows, rtl_cols=(0,))

# LLM axis
from scipy import stats as _st
_d = pd.read_csv(os.path.join(R, 'llm_axis.csv'))
_p = _d.pivot_table(index=['dataset', 'seed'], columns='pool', values='test')
def _c(a, b):
    x = _p[a] - _p[b]
    return f'{sg(x.mean())} ({int((x > 0).sum())}/8، p={_st.ttest_1samp(x, 0).pvalue:.2f})'
_rows = [[nm, n(_p[f'D1 {k}'].mean()), n(_p[f'library {k}'].mean()), _c('D1 of 3 LLMs', f'D1 {k}'), _c('union of 3 libraries', f'library {k}')] for k, nm in
         [('llama_3.2_1B', 'llama-3.2-1B'), ('gemma2_2B', 'gemma-2-2B'), ('smollm2_1.7B', 'smollm2-1.7B')]]
t_llm = h.table(['مدل پایه', 'D1 خودش', 'کتابخانهٔ ۶۸‌عضوی خودش', 'D1 سه مدل (۱۵ عضو) − D1 خودش', 'اجتماع سه کتابخانه (۲۰۴ عضو) − کتابخانهٔ خودش'], _rows, rtl_cols=(0,))
# low-label + prompt axis
_l = pd.read_csv(os.path.join(R, 'lowlabel_llama_3.2_1B.csv'))
_q = _l.pivot_table(index=['pct', 'dataset', 'seed'], columns='method', values='test')
_lm = [('D1 uniform', 'D1 uniform'), ('library uniform (MAD-E)', 'MAD-E (کتابخانهٔ چندمحوره)'), ('GLIDE (graph+feature)', 'GLIDE'), ('D1 + Correct&Smooth', 'D1 + Correct&Smooth'), ('library + Correct&Smooth', 'MAD-E + Correct&Smooth')]
_rows = []
for k, nm in _lm:
    r = [nm]
    for pct in (2, 5):
        for ds in ('cora', 'citeseer'):
            r.append(n(_q.loc[(pct, ds)][k].mean()))
    _rows.append(r)
t_low = h.table(['روش', 'Cora ۲٪', 'CiteSeer ۲٪', 'Cora ۵٪', 'CiteSeer ۵٪'], _rows, rtl_cols=(0,))
_pa = pd.read_csv(os.path.join(R, 'prompt_axis_llama_3.2_1B.csv'))
_pp = _pa.pivot_table(index=['dataset', 'seed'], columns='pool', values='test')
def _pc(a, b):
    x = _pp[a] - _pp[b]
    return f'{sg(x.mean())} ({int((x > 0).sum())}/8، p={_st.ttest_1samp(x, 0).pvalue:.2f})'
t_pr = h.table(['مقایسه', 'تفاوت دقت (برد از ۸، p اسمی)'], [['D1 + ۵ عضو prompt A − D1', _pc('D1 + prompt A', 'D1')], ['D1 + ۵ عضو prompt A − D1 + ۵ عضو همگن', _pc('D1 + prompt A', 'D1 + 5 homogeneous')],
        ['کتابخانه + prompt A − کتابخانه', _pc('library + prompt A', 'library')], ['کتابخانه + prompt A − کتابخانه + ۱۰ همگن', _pc('library + prompt A', 'library + 10 homogeneous')]], rtl_cols=(0,))
# main table all LLMs
def main_rows():
    methods = ['D1 learnable', 'library uniform', 'GLIDE (all axes, graph+feature)', 'GLIDE graph-only region', 'KNORA-like feature-only region', 'global top-k by val', 'Caruana selection']
    fa_ = {'D1 learnable': 'D1 با سر learnable', 'library uniform': 'MAD-E: کتابخانهٔ چندمحوره + میانگین ساده',
           'GLIDE (all axes, graph+feature)': 'GLIDE: ناحیهٔ صلاحیت گراف+ویژگی', 'GLIDE graph-only region': 'GLIDE فقط گراف',
           'KNORA-like feature-only region': 'KNORA-مانند (فقط ویژگی)', 'global top-k by val': 'بهترین‌ها بر پایهٔ validation (سراسری)', 'Caruana selection': 'انتخاب Caruana'}
    rows = []
    for m in methods:
        r = [fa_[m]]
        for k, _ in LLMS:
            o_, base, _orc = G[k]
            x = o_[(o_.method == m) & (o_.ref == 'D1 uniform')]
            if x.empty:
                r += ['—', '—']; continue
            x = x.iloc[0]
            r += [f'{n(x.test)} ({sg(x["mean"])})', f'{x.wins}/8 · p={x.p_t:.3f} · Holm {x.p_holm:.2f}']
        rows.append(r)
    return rows


hdr = ['روش']
for _, nm in LLMS:
    hdr += [f'دقت (Δ با D1) — {nm}', f'برد · p · Holm — {nm}']
t_main = h.table(hdr, main_rows(), rtl_cols=(0,))
base_rows = [['D1 uniform'] + [n(G[k][1]['D1 uniform']) for k, _ in LLMS], ['D1 learnable'] + [n(G[k][1]['D1 learnable']) for k, _ in LLMS],
             ['oracle (حد بالای نظری)'] + [n(G[k][2]) for k, _ in LLMS]]
t_base = h.table(['مرجع (میانگین ۸ جفت)'] + [nm for _, nm in LLMS], base_rows, rtl_cols=(0,))

# size-controlled library vs homogeneous
cr = []
for k, nm in LLMS:
    o_, d_ = A[k]
    a = o_[o_.kind == 'library vs D1'].iloc[0]
    b = o_[o_.kind == 'library vs size-matched homogeneous'].iloc[0]
    c = o_[o_.kind == 'size-matched homogeneous vs D1'].iloc[0]
    cr.append([nm, f'{sg(a["mean"])} ({a.wins}/8، p={a.p:.3f})', f'{sg(c["mean"])} ({c.wins}/8، p={c.p:.2f})', f'{sg(b["mean"])} ({b.wins}/8، p={b.p:.3f})'])
t_ctl = h.table(['مدل', 'کتابخانهٔ ۶۸‌عضوی − D1', '۶۸ عضو همگن (فقط seed) − D1', 'کتابخانه − ۶۸ عضو همگن (اثر تنوع)'], cr, rtl_cols=(0,))

llama_lib = A[llama_key][0]
lib_vs_d1 = llama_lib[llama_lib.kind == 'library vs D1'].iloc[0]
cnt = ' و '.join(f'{nm}: {sg(A[k][0][A[k][0].kind == "library vs D1"].iloc[0]["mean"])}' for k, nm in LLMS)

body = f"""
<div style="text-align:center;margin:30px 0 10px"><h1>ensemble روی گراف‌های متن‌دار: نقشهٔ تنوع و یک روش جدید</h1>
<div class="sub">مرور روش‌های ensemble، اندازه‌گیری اینکه تنوع از کجا می‌آید، و معرفی MAD-E / GLIDE — Cora و CiteSeer، ۴ seed، {len(LLMS)} مدل زبانی</div></div>
<div class="box"><b>دیتاست همهٔ عددها:</b> Cora (۲۷۰۸ گره، ۷ کلاس) و CiteSeer (۳۱۸۶ گره، ۶ کلاس) با پروتکل <b>supervised ۶۰/۲۰/۲۰</b>، ۴ seed (۴۲ تا ۴۵)؛ هر عدد «میانگین ۸ جفت (۲ دیتاست × ۴ seed)» است مگر اینکه ستون «Cora» / «CiteSeer» جدا آمده باشد. این با آزمایش semi-supervised گزارش جداگانهٔ داده‌افزایی (public split) فرق دارد.</div>
<h2>خلاصه</h2>
<div class="ok"><ul>
<li><b>پرسش:</b> تنوع را از چه محورهایی بسازیم و چطور ترکیب کنیم تا ensemble روی گراف‌های متن‌دار بهتر شود؟</li>
<li><b>کار:</b> ۱۵ خانواده روش ensemble مرور شد و یک «کتابخانهٔ تنوع» با ۶ محور و ۶۸ عضو ساخته شد: init، encoder، گراف/رابطه، انتشار، ورودی، و هدف آموزش.</li>
<li><b>یافتهٔ اصلی:</b> کتابخانهٔ کامل با میانگین ساده (<b>MAD-E</b>) از DIVERGE-1 بهتر است ({cnt} نقطه؛ ۸ جفت هر مدل). در llama با تصحیح Holm هم معنادار است (p={lib_vs_d1.p:.4f}، Holm {lib_vs_d1.p_holm:.3f}). ۶۸ عضو همگن (فقط seed دیگر) تقریباً هیچ سودی ندارد؛ پس سود از «تنوع محورها» است نه «تعداد اعضا». محور گراف/رابطه (اعضای مراحل ۳ و ۴) در هر سه مدل نقش پایدارتری دارد: حذفش ۰٫۵ تا ۰٫۶ نقطه ضرر دارد. در gemma و smollm سود کتابخانه معنادار نیست (p=۰٫۰۹ و ۰٫۳۲)، پس تکرارپذیری فقط از نظر جهت است.</li>
<li><b>یافتهٔ منفی (مهم):</b> انتخاب پویای اعضا با «ناحیهٔ صلاحیت روی گراف» (GLIDE) چیزی به میانگین ساده اضافه نکرد. انتخاب محور بر پایهٔ validation هم بدتر از «همهٔ محورها» بود.</li>
<li><b>هشدار:</b> این یک روش ترکیبی از اجزای شناخته‌شده است؛ نوآوری ادعاشده «طراحی چندمحوره و اندازه‌گیری اثر هر محور با کنترل هم‌اندازه روی TAG» است، نه یک الگوریتم کاملاً تازه. در جست‌وجو مقاله‌ای که دقیقاً همین را روی embedding LLM انجام دهد پیدا نکردم، ولی جست‌وجو جامع نبود.</li>
</ul></div>
<h2>بخش ۱: مرور روش‌های ensemble (ایده‌ها و منبع تنوع)</h2>
{t_lit}
<p class="small">منابعی که با «از حافظه» علامت خورده‌اند در جست‌وجوی وب تأیید نشدند. مقالات بقیه با جست‌وجو تأیید شدند.</p>
<h2>بخش ۲: تنوع را از کجا بسازیم؟ (نقشهٔ تنوع)</h2>
<p>هر عضو یکی از این محورها را تغییر می‌دهد. همهٔ اعضا روی همان embeddingهای LoRA و همان تقسیم ۶۰/۲۰/۲۰ آموزش دیده‌اند.</p>
<ul>
<li><b>init:</b> ۵ مقداردهی LoRA (pissa، orthogonal، gaussian، loftq، eva) با SAGE (= DIVERGE-1).</li>
<li><b>encoder:</b> GCN، GAT، GIN، TransformerConv، MLP روی هر init (۲۵ عضو).</li>
<li><b>گراف/رابطه:</b> SAGE روی گراف پالایش‌شده و RGCN روی گراف چندرابطه‌ای (۱۰ عضو).</li>
<li><b>انتشار:</b> APPNP و SIGN (۱۰ عضو).</li>
<li><b>ورودی:</b> ادغام زودهنگام ۵ embedding (۳ عضو) و embedding با حذف ۲ مؤلفهٔ اصلی (۵ عضو).</li>
<li><b>هدف آموزش:</b> آموزش با همبستگی منفی (۵ عضو) و تقطیر از ensemble (۵ عضو).</li>
</ul>
<h3>جدول ۱ — هر محور به‌تنهایی ({NAME[llama_key]}، میانگین ۸ جفت، میانگین ساده)</h3>{NOTE1}{t_map}
<p class="small">اختلاف‌نظر = درصد گره‌های تست که دو عضو متفاوت می‌گویند (میانگین زوجی). Q نزدیک ۱ یعنی خطاهای یکسان. oracle = درصد گره‌هایی که حداقل یک عضو درست می‌گوید.</p>
<div class="learn"><b>چه فهمیدیم؟</b><ul>
<li>محور encoder بیشترین اختلاف‌نظر و oracle را دارد ولی دقت ensemble آن از D1 کمتر است؛ <b>تنوع بدون دقت عضو کافی سودی ندارد</b>.</li>
<li>در llama محورهای گراف/رابطه و ورودی کمترین تنوع ولی بالاترین دقت میانگین عضو و ensemble را دارند (این الگو در gemma و smollm برای محور ورودی برقرار نبود؛ جدول ۲).</li>
<li>سنجه‌های تنوع به‌تنهایی پیش‌بینی‌کنندهٔ دقت نیستند (همان نتیجهٔ Kuncheva و Whitaker).</li>
</ul></div>
<h3>جدول ۲ — اثر هر محور با کنترل هم‌اندازه، و اثر حذف آن (تفاوت میانگین؛ داخل پرانتز: برد از ۸)</h3>{NOTE2}{t_axes}
<p class="small">«کنترل هم‌اندازه»: D1 + n عضو SAGE همگن (seed دیگر) به‌جای n عضو آن محور؛ عدد = دقت (D1 + محور) − دقت (D1 + عضو همگن). «حذف»: دقت (کتابخانه بدون آن محور) − دقت (کتابخانهٔ کامل)؛ منفی یعنی حذف ضرر دارد.</p>
<h3>جدول ۳ — اثر کل کتابخانه با کنترل تعداد</h3>{NOTE2}{t_ctl}
<div class="learn"><b>چه فهمیدیم؟</b><ul>
<li>اضافه کردن ۶۳ عضو همگن (seed دیگر) تقریباً چیزی نمی‌دهد (+۰٫۱۳ تا +۰٫۱۷)؛ ۶۳ عضو از محورهای متفاوت در هر سه مدل جلوتر است (+۰٫۴ تا +۰٫۶۵ نسبت به همگن)، ولی این اختلاف فقط در llama با p اسمی زیر ۰٫۰۱ است.</li>
<li>سود به یک محور خاص محدود نیست؛ حذف هر محور تکی اثر کوچک و ناپایدار دارد، به‌جز گراف/رابطه که حذفش در هر سه مدل ضرر دارد (‑۰٫۶۰، ‑۰٫۵۱، ‑۰٫۵۳؛ p اسمی ۰٫۰۳، ۰٫۰۱، ۰٫۰۷ — بدون تصحیح چندگانه). محور ورودی در smollm برعکس عمل کرد (‑۰٫۹۷ نسبت به کنترل).</li>
<li>مراحل ۳ و ۴ MAD-E به‌تنهایی معنادار نبودند، ولی داخل یک کتابخانهٔ بزرگ‌تر سهم دارند؛ این نکتهٔ جدیدی است که در E01/E02 دیده نمی‌شد (آن‌جا فقط جایگزین D1 بودند، نه افزودنی).</li>
</ul></div>
<h2>بخش ۳: روش پیشنهادی</h2>
<h3>MAD-E — Multi-Axis Diversity Ensemble</h3>
<ol>
<li><b>ساخت کتابخانه:</b> برای هر init، اعضا را از ۶ محور تنوع بساز (بخش ۲). هزینه: حدود ۶۸ آموزش کوچک روی embedding کش‌شده (هر کدام ثانیه‌ها) و بدون آموزش LLM اضافی.</li>
<li><b>ترکیب:</b> میانگین ساده logitها روی همهٔ اعضا (بدون سر learnable).</li>
</ol>
<p>انتخاب ساده عمدی است: سر learnable و انتخاب‌های مبتنی بر validation (Caruana، top-k، انتخاب حریصانهٔ محور) در این داده‌ها از میانگین ساده بهتر نبودند، چون validation فقط حدود ۲۰٪ گره‌هاست.</p>
<h3>GLIDE — Graph-Local Dynamic Ensemble (افزونهٔ اختیاری)</h3>
<ol>
<li>برای هر عضو، صحت پیش‌بینی روی گره‌های validation را می‌سازیم.</li>
<li>آن را با هستهٔ PageRank شخصی‌سازی‌شده روی گراف پخش می‌کنیم تا «صلاحیت عضو m در گرهٔ v» به‌دست آید؛ با انقباض به سمت صحت سراسری عضو. اختیاری: ترکیب با هستهٔ kNN در فضای embedding (همان KNORA).</li>
<li>هر گره با وزن‌های خودش ترکیب می‌شود (top-k یا softmax صلاحیت).</li>
<li>هایپرپارامترها با دقت validation به روش leave-one-out انتخاب می‌شوند (گرهٔ validation در صلاحیت خودش شرکت ندارد). برچسب تست هرگز استفاده نمی‌شود.</li>
</ol>
<h2>بخش ۴: نتایج</h2>
<div class="q"><b>روش:</b> ۲ دیتاست × ۴ seed = ۸ جفت برای هر مدل. Δ تفاوت زوجی با D1 با میانگین ساده (uniform) و همان seed است. p از t-test زوجی (اسمی) و «Holm» پس از تصحیح روی همهٔ روش‌های همان مدل.</div>
<h3>جدول ۴ — مرجع‌ها</h3>{NOTE3}{t_base}
<h3>جدول ۵ — روش‌ها در برابر D1 uniform</h3>{NOTE3}{t_main}
<div class="learn"><b>چه فهمیدیم؟</b><ul>
<li><b>MAD-E</b> در هر سه مدل مثبت است (+۰٫۷۹، +۰٫۷۷، +۰٫۵۷) ولی فقط در llama معنادار است و با Holm هم می‌ماند؛ در gemma (۵ برد از ۸، p=۰٫۰۹) و smollm (۴ از ۸، p=۰٫۳۲) معنادار نیست.</li>
<li><b>GLIDE</b> با همهٔ محورها تقریباً با MAD-E برابر است (۸۴٫۵۱ در برابر ۸۴٫۴۴ در llama، ۸۴٫۵۳ در برابر ۸۴٫۴۳ در gemma، ۸۳٫۸۶ در برابر ۸۳٫۸۷ در smollm). ناحیهٔ گراف در هر سه مدل از ناحیهٔ ویژگی (KNORA-مانند) بالاتر است (+۰٫۱۳، +۰٫۴۰، +۰٫۴۱ نقطه؛ آزمون آماری نشده). پس «صلاحیت محلی» روی این داده‌ها ارزش اضافه‌ای بر میانگین ساده ندارد؛ علت محتمل: اعضا خطاهای مشترک دارند و validation کوچک است (فرضیه).</li>
<li>انتخاب Caruana و top-k سراسری بدتر یا برابر میانگین ساده‌اند (بیش‌برازش روی validation).</li>
<li>oracle بسیار بالاتر از همه است (جدول ۴)؛ هنوز فضای زیادی برای انتخاب بهتر هست ولی انتخاب‌کنندهٔ ما آن را پیدا نکرد.</li>
</ul></div>
<h2>بخش ۵: محور LLM (embedding مدل‌های دیگر)</h2>
<p>سه مدل برای هر seed روی همان تقسیم ۶۰/۲۰/۲۰ آموزش دیده‌اند (در کد بررسی شد که ماسک‌ها و برچسب‌ها یکی‌اند)، پس می‌توان اعضای ساخته‌شده روی embedding هر مدل را در یک ensemble گذاشت.</p>
{NOTE4}{t_llm}
<div class="learn"><b>چه فهمیدیم؟</b><ul>
<li>اجتماع سه کتابخانه از کتابخانهٔ llama یا gemma بهتر نیست (+۰٫۰۰ و +۰٫۰۲)؛ فقط برای smollm، که ضعیف‌ترین است، +۰٫۵۷ می‌دهد (p=۰٫۱۱، غیرمعنادار). یعنی ترکیب مدل‌ها بیشتر «به سطح بهترین مدل نزدیک می‌شود» تا از آن بالاتر برود.</li>
<li>۱۵ عضو D1 سه مدل از D1 تک‌مدل +۰٫۱۹ تا +۰٫۵۴ بالاتر است (همه غیرمعنادار). برای مقایسه، ۱۰ عضو همگن در llama فقط +۰٫۰۳ داد (جدول ۲ و E04)، پس محور LLM در سطح D1 کمی بیشتر از «عضو بیشتر» است، ولی اثر کوچک و آزمون‌نشده است.</li>
<li>نتیجه: محور LLM ارزش اضافه‌ای بر کتابخانهٔ چندمحوره نیاورد. محور prompt (تنوع داخل یک LLM) هنوز آزمون نشده است.</li>
</ul></div>
<h2>بخش ۶: رژیم کم‌برچسب</h2>
<p class="small"><b>دیتاست:</b> Cora و CiteSeer (ستون‌های جدا)، مدل llama-3.2-1B، ۴ seed برای هر خانه؛ فقط ۲٪ و ۵٪ گره‌ها (حدود ۵۴ و ۱۳۵ در Cora) برای آموزش GNN و همان تعداد برای validation؛ تست همان ۲۰٪ قبلی.</p>
<div class="box"><b>هشدار مهم:</b> LoRA ها با ۶۰٪ برچسب fine-tune شده‌اند و embeddingها از قبل اطلاعات آن برچسب‌ها را دارند. فقط مرحلهٔ GNN و ensemble محدود شده؛ این یک خط لولهٔ کم‌برچسب واقعی نیست.</div>
{t_low}
<div class="learn"><b>چه فهمیدیم؟</b><ul>
<li>هرچه برچسب کمتر، سود کتابخانه بیشتر است: در ۲٪ میانگین دو دیتاست از D1 ‏۷۸٫۲۶ به MAD-E ‏۸۰٫۷۸ و GLIDE ‏۸۱٫۰۹ می‌رسد (حدود +۲٫۵ تا +۲٫۸)؛ در ۵٪ از ۸۱٫۱۳ به ۸۲٫۴۵ و ۸۲٫۵۹ (حدود +۱٫۳ تا +۱٫۵). این بیشترین فاصله‌ای است که تا اینجا بین روش‌های ما و D1 دیده شد.</li>
<li>GLIDE (به‌ویژه ناحیهٔ گراف) در ۲٪ از MAD-E کمی بهتر است (+۰٫۳) و در ۵٪ برابر است؛ هنوز غیرمعنادار و آزمون‌نشده.</li>
<li>Correct &amp; Smooth در این تنظیم سودی نداشت (حتی کمی بدتر از میانگین ساده).</li>
<li>آزمون آماری رسمی نشده؛ ۴ seed برای هر دیتاست.</li>
</ul></div>
<h2>بخش ۷: محور prompt (تنوع داخل یک LLM)</h2>
<p class="small"><b>دیتاست:</b> میانگین Cora و CiteSeer، supervised ۶۰/۲۰/۲۰، ۴ seed (۸ جفت)، فقط llama-3.2-1B. هر متن گره با یک قالب prompt (طبقه‌بندی موضوع مقاله) از همان adapterهای fine-tune‌شده عبور داده شد؛ ۵ عضو SAGE (یکی برای هر init). فقط یک prompt (A) اجرا شد؛ prompt دوم اجرا نشد.</p>
{t_pr}
<div class="learn"><b>چه فهمیدیم؟</b><ul>
<li>به D1 اضافه شود، ۵ عضو prompt +۰٫۳۶ می‌دهد (۶ از ۸، p اسمی ۰٫۰۲)، ولی نسبت به ۵ عضو همگن فقط +۰٫۳۲ (p=۰٫۱۳) است؛ یعنی بیشتر اثر «عضو بیشتر».</li>
<li>به کتابخانهٔ ۶۸‌عضوی اضافه شود، سودی ندارد (‑۰٫۰۹). پس محور prompt هم مثل محور LLM چیزی به MAD-E اضافه نکرد.</li>
</ul></div>
<h2>محدودیت‌ها و گام بعد</h2>
<ul>
<li>۸ جفت به ازای هر مدل؛ اعداد Holm فقط در برخی مدل‌ها معنادارند و جفت‌های بین مدل‌ها مستقل نیستند.</li>
<li>کتابخانه و روش‌ها با پروتکل ۶۰/۲۰/۲۰ و فقط Cora/CiteSeer آزمایش شدند؛ نتیجه برای رژیم کم‌برچسب یا گراف‌های بزرگ‌تر (Arxiv) معلوم نیست.</li>
<li>سر learnable و انتخاب‌های validation با ۲۰٪ گره ضعیف‌اند؛ یک چارچوب cross-fitted (OOF روی گره‌های آموزش) ممکن است GLIDE را نجات دهد؛ آزمون نشده.</li>
<li>محورهای مطرح‌شده ولی آزمون‌نشده: ECOC، تنوع هایپرپارامتر (hyper-deep ensembles)، prompt متفاوت، زیرگراف‌نمونه‌گیری‌شده.</li>
<li>مقایسه با روش‌های چاپ‌شده (STAGE و دیگر) انجام نشده؛ عدد مطلق ۸۴٪ با ادبیات قابل مقایسه نیست.</li>
<li>پیشنهاد گام بعد: آزمون رژیم کم‌برچسب واقعی (fine-tune LoRA با همان تعداد برچسب کم)؛ محورهای LLM (بخش ۵) و prompt (بخش ۷) سودی بر کتابخانه نداشتند.</li>
</ul>
<h2>فایل‌ها</h2>
<ul class="small"><li>run_llm_axis.py (محور LLM)، library.py (کتابخانهٔ ۶۸‌عضوی)، glide.py (GLIDE)، run_glide.py، run_axes.py (تحلیل محورها با کنترل هم‌اندازه)، run_glide2.py (GLIDE روی گروه‌های محور)، run_axis_select.py، analyze_glide.py، analyze_axes.py، build_report2.py.</li></ul>
"""
doc = f'<!doctype html><html lang="fa" dir="rtl"><head><meta charset="utf-8"><title>ensemble innovation</title><style>{h.CSS}</style></head><body>{body}</body></html>'
hp = os.path.join(HERE, 'ensemble_innovation_report_fa.html')
open(hp, 'w', encoding='utf-8').write(doc)
h.to_pdf(hp, os.path.join(HERE, 'ensemble_innovation_report_fa.pdf'))
print('done', [k for k, _ in LLMS])
