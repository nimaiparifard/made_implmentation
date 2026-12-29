"""Build made_research/made_research_report_fa.pdf (Persian) from the result CSVs.
python -m made_research.build_report
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'report', 'full_report'))
import h  # noqa: E402  (CSS / table / to_pdf helpers of the full report)
from made_research.analyze import summarize  # noqa: E402

R = os.path.join(HERE, 'results')
fa = h.f2


def n(x, d=2):
    return '—' if pd.isna(x) else f'{x:.{d}f}'


def sg(x, d=2):
    return '—' if pd.isna(x) else f'{x:+.{d}f}'


# ----------------------------------------------------------------------------- diagnostics from existing results
E03 = pd.read_csv(os.path.join(ROOT, 'made/results/E03_diversity_sources.csv'))
E02 = pd.read_csv(os.path.join(ROOT, 'made/results/E02_factorial.csv'))
E04 = pd.read_csv(os.path.join(ROOT, 'made/results/E04_member_count.csv'))
E01 = pd.read_csv(os.path.join(ROOT, 'made/results/E01_main.csv'))
ctl = pd.read_csv(os.path.join(R, 'control_collapse.csv'))

u3 = E03[E03.ensemble == 'uniform'].groupby('pool')[['mean_member', 'test_acc', 'oracle', 'disagreement', 'q_stat']].mean()
names = {'init': 'init (D1)', 'gnn_seed': 'seed GNN', 'encoder': 'encoder (S2)', 'refinement': 'پالایش (S3)', 'relation': 'رابطه (S4)', 'mixed': 'ترکیب همه'}
t_div = h.table(['منبع تنوع (۵ عضو)', 'دقت میانگین عضو', 'دقت ensemble', 'oracle', 'اختلاف‌نظر ٪', 'Q (۱ = خطاهای یکسان)'],
                [[names[k], n(r.mean_member), n(r.test_acc), n(r.oracle), n(r.disagreement), n(r.q_stat)] for k, r in u3.loc[list(names)].iterrows()],
                rtl_cols=(0,))
u2 = E02[E02.ensemble == 'uniform'].groupby('pool')[['n_members', 'mean_member', 'test_acc', 'disagreement']].mean()
t_fac = h.table(['pool', 'تعداد عضو', 'دقت میانگین عضو', 'دقت ensemble', 'تفاوت با D1', 'اختلاف‌نظر ٪'],
                [[k, int(r.n_members), n(r.mean_member), n(r.test_acc), sg(r.test_acc - u2.loc['D1', 'test_acc']), n(r.disagreement)]
                 for k, r in u2.loc[['D1', 'S2', 'S3', 'S4', 'S2+S3', 'S2+S4', 'S3+S4', 'S2+S3+S4']].iterrows()], rtl_cols=(0,), left_cols=(0,))
e4 = E04[E04.ensemble == 'uniform'].groupby(['pool', 'm']).test_acc.mean()
hom = {m: e4[('homogeneous', m)] for m in (1, 3, 5, 10, 15)}
t_cnt = h.table(['تعداد عضو'] + [str(m) for m in hom], [['D1-مانند (SAGE همگن)'] + [n(v) for v in hom.values()]], rtl_cols=(0,))
d_pair = (E01[(E01.pool == 'D2') & (E01.ensemble == 'uniform')].set_index(['dataset', 'seed']).test_acc
          - E01[(E01.pool == 'D1') & (E01.ensemble == 'uniform')].set_index(['dataset', 'seed']).test_acc)
d_pair_l = (E01[(E01.pool == 'D2') & (E01.ensemble == 'learnable')].set_index(['dataset', 'seed']).test_acc
            - E01[(E01.pool == 'D1') & (E01.ensemble == 'learnable')].set_index(['dataset', 'seed']).test_acc)
mde_u, mde_l = 2.8 * d_pair.std() / np.sqrt(len(d_pair)), 2.8 * d_pair_l.std() / np.sqrt(len(d_pair_l))
ctl_m = ctl.groupby('pool')[['test', 'min_member_test']].mean()

reasons = [
    ('۱. سقف دقت نزدیک است و اعضای بیشتر اشباع می‌شوند',
     f'ensemble پنج‌عضوی DIVERGE-1 روی Cora ≈ {E01[(E01.pool=="D1")&(E01.ensemble=="uniform")&(E01.dataset=="cora")].test_acc.mean():.1f} و روی CiteSeer ≈ {E01[(E01.pool=="D1")&(E01.ensemble=="uniform")&(E01.dataset=="citeseer")].test_acc.mean():.1f} است. با افزودن اعضای همگن، دقت از {hom[5]:.2f} (۵ عضو) فقط تا {hom[15]:.2f} (۱۵ عضو) بالا می‌رود (E04). پس راه «عضو بیشتر» تقریباً بسته است و هر مرحلهٔ جدید باید اطلاعات واقعاً تازه بیاورد.',
     'اندازه‌گیری‌شده'),
    ('۲. مراحل ۲ تا ۴ همه بعد از همان embedding کار می‌کنند، پس خطاها هم‌بسته می‌مانند',
     f'تنوع محور init (اختلاف‌نظر {u3.loc["init","disagreement"]:.1f}٪، Q={u3.loc["init","q_stat"]:.2f}) از تنوع encoder ({u3.loc["encoder","disagreement"]:.1f}٪، Q={u3.loc["encoder","q_stat"]:.2f})، پالایش ({u3.loc["refinement","disagreement"]:.1f}٪، Q={u3.loc["refinement","q_stat"]:.2f}) و رابطه ({u3.loc["relation","disagreement"]:.1f}٪، Q={u3.loc["relation","q_stat"]:.2f}) بیشتر است. یعنی سه مرحله فقط «نحوهٔ خواندن» یک متن/embedding را عوض می‌کنند؛ اطلاعات تازه به آن‌ها نمی‌رسد. (توجه: بخشی از اختلاف‌نظر محور init مربوط به یک عضو خراب است، دلیل ۸.)',
     'اندازه‌گیری‌شده'),
    ('۳. تنوع بیشتر به‌تنهایی دقت نمی‌دهد: تنوع از اعضای ضعیف‌تر می‌آید',
     f'S2 (هر init با یک encoder متفاوت) اختلاف‌نظر را به {u2.loc["S2","disagreement"]:.1f}٪ می‌رساند ولی میانگین دقت اعضا {u2.loc["S2","mean_member"]:.1f} (در برابر {u2.loc["D1","mean_member"]:.1f}) و دقت ensemble {sg(u2.loc["S2","test_acc"]-u2.loc["D1","test_acc"])} نقطه نسبت به D1 است. GAT/GIN/Transformer روی embedding ثابت از SAGE ضعیف‌ترند و میانگین ساده آن‌ها را نمی‌شناسد.',
     'اندازه‌گیری‌شده'),
    ('۴. مرحلهٔ ۳ تقریباً کاری ندارد: گراف تمیز است',
     'همگنی یال Cora برابر ۰٫۸۱ و CiteSeer ۰٫۷۴ است و در tune، هر سه مدل «حذف ۰٪» را انتخاب کردند. برای پالایش باید نویز واقعی زیاد باشد؛ فقط در نویز مصنوعی ۴۰٪ سود کوچک دیده شد. یال‌های بین‌کلاسی واقعی (۱۹٪ و ۲۶٪) اغلب «نویز» نیستند، بلکه ساختار طبیعی دادهٔ استناد هستند.',
     'اندازه‌گیری‌شده (اثر p=۰) + استدلال'),
    ('۵. مرحلهٔ ۴: رابطه‌ها از همان embedding/متن ساخته می‌شوند',
     'kNN، PPR و tfidf همان اطلاعات را بازنویسی می‌کنند. نوع رابطه کمی اطلاعات دارد (Δ_shuffle مثبت) ولی در دقت ensemble گم می‌شود؛ رابطهٔ واقعاً تازه (مثلاً از یک منبع بیرونی یا یک LLM دیگر) بررسی نشده است.',
     'اندازه‌گیری‌شده + فرضیه'),
    ('۶. توان آماری کم است',
     f'فقط ۸ جفت (۲ دیتاست × ۴ seed) داریم. انحراف معیار تفاوت‌های جفتی ‏{d_pair.std():.2f} (uniform) و {d_pair_l.std():.2f} (learnable) است؛ کوچک‌ترین اثری که با توان ۸۰٪ دیده می‌شود حدود {mde_u:.2f} و {mde_l:.2f} نقطه است. اثرهای واقعی نیم‌نقطه‌ای با این حجم معنادار نمی‌شوند، حتی اگر درست باشند.',
     'اندازه‌گیری‌شده'),
    ('۷. ۶۰٪ گره‌ها برچسب دارند و سر learnable خودش نوسان دارد',
     'در این تنظیم (supervised) شبکه‌ها روی گره‌های آموزش تقریباً کامل می‌شوند؛ هر روشی که از «خطای آموزش» می‌آموزد (مثل مرحلهٔ Correct در C&S) سیگنال کم دارد. سر learnable هم با داده‌ای کم تنظیم می‌شود و ‑۰٫۳۴ تا +۰٫۳۶ بین مدل‌ها نوسان دارد (E01).',
     'فرضیه (بخشی اندازه‌گیری‌شده)'),
    ('۸. یک عضو خراب (orthogonal در llama/CiteSeer) آمار را آلوده می‌کند',
     f'در llama/CiteSeer عضو orthogonal به حدود ۴۸٪ سقوط می‌کند. حذف اعضای خراب بر پایهٔ validation (کنترل در این پوشه) دقت D1 را فقط از {ctl_m.loc["D1","test"]:.2f} به {ctl_m.loc["D1 filtered","test"]:.2f} می‌برد، پس اثر آن روی دقت ensemble ناچیز است ولی میانگین دقت عضو و اختلاف‌نظر محور init را مصنوعی تغییر می‌دهد.',
     'اندازه‌گیری‌شده'),
    ('۹. فاصلهٔ oracle با ensemble بزرگ است، ولی این «گره‌های سخت» مشترک‌اند',
     f'oracle در D1 ‏{u3.loc["init","oracle"]:.1f} در برابر ensemble ‏{u3.loc["init","test_acc"]:.1f} است. این فاصله می‌گوید «گاهی یک عضو درست می‌گوید»، نه اینکه می‌توان آن عضو را شناسایی کرد؛ با learnable (که سعی در شناسایی دارد) سودی دیده نشد.',
     'اندازه‌گیری‌شده + استدلال'),
]
R_html = ''.join(f'<div class="card"><h3>{a}</h3><p>{b}</p><p class="small">وضعیت شواهد: {c}</p></div>' for a, b, c in reasons)

# ----------------------------------------------------------------------------- literature
lit = [
    ('I1', 'Correct & Smooth', 'Huang، He، Singh، Lim، Benson — ICLR 2021', 'پیش‌بینی را با برچسب گره‌های آموزش روی گراف پخش می‌کند (خطای آموزش را «اصلاح» و پیش‌بینی را «هموار» می‌کند). در تنظیم ما ۶۰٪ گره‌ها برچسب دارند، پس ساختار برچسب خیلی قوی است.', 'بله'),
    ('I2', 'وزن‌دهی ensemble با اطمینان هر عضو (per-node)', 'الهام: Mowst — Zeng و همکاران، ICLR 2024 (دروازهٔ مبتنی بر پراکندگی logit)؛ GMoE — Wang و همکاران 2023', 'وزن هر عضو برای هر گره از آنتروپی خودش می‌آید؛ بدون پارامتر یادگرفتنی، پس سریع و کم‌خطر.', 'بله (نسخهٔ ساده، بدون MLP دروازه)'),
    ('I3', 'ادغام زودهنگام embeddingها', 'ایدهٔ استاندارد fusion چندنما؛ مقایسه با ensemble دیرهنگام', 'اگر هر init اطلاعات مکمل دارد، یک GNN روی همهٔ embeddingهای چسبیده شاید روابط بین آن‌ها را ببیند.', 'بله'),
    ('I4', 'پس‌پردازش embedding (حذف مؤلفه‌های اصلی غالب)', 'Mu & Viswanath — ICLR 2018 (All-but-the-Top)؛ Su و همکاران 2021 (whitening)', 'embedding LLM ناهمسانگرد است (همه در یک مخروط)؛ حذف جهت‌های غالب شاید نشانهٔ مفید را برجسته کند و ورودی GNN را متنوع‌تر کند.', 'بله (۲ و ۵ مؤلفه)'),
    ('I5', 'اعضای با انتشار جداشده: APPNP و SIGN', 'Gasteiger و همکاران — ICLR 2019 (APPNP)؛ Frasca و همکاران 2020 (SIGN؛ این مورد در جست‌وجو تأیید نشد و از حافظه است)', 'برد دریافت اطلاعات را بدون پارامتر اضافه زیاد می‌کند؛ بایاس القایی متفاوت از SAGE.', 'بله'),
    ('I6', 'آموزش مشترک با همبستگی منفی (NCL)', 'Liu & Yao — 1999؛ Chen & Yao 2009 (نسخهٔ منظم‌شده)', 'در همان آموزش اعضا را وادار می‌کند با میانگین گروه فاصله بگیرند؛ تنوع را مستقیم و در سطح خطا می‌سازد.', 'بله'),
    ('I7', 'تقطیر خودی ensemble (student از ensemble)', 'Hinton و همکاران 2015؛ GLNN — Zhang و همکاران، ICLR 2022؛ GLEM — Zhao و همکاران، ICLR 2023 (آموزش با pseudo-label روی گره‌های بدون برچسب)', 'ensemble را به اعضای تازه تقطیر می‌کند و روی همهٔ گره‌ها (از جمله تست، بدون برچسب) هموار می‌شود؛ مثل self-training بدون استفاده از برچسب تست.', 'بله'),
    ('I8', 'انتخاب حریصانهٔ ensemble (Caruana)', 'Caruana و همکاران — ICML 2004 (از حافظه، جست‌وجو نشد)', 'از یک کتابخانهٔ بزرگ مدل، زیرمجموعهٔ سودمند را بر پایهٔ validation انتخاب می‌کند.', 'بله (روی ۵۸ عضو)'),
    ('I9/I10', 'استخر بزرگ و استخر بزرگ + C&S', 'ترکیب ایده‌های بالا', 'همهٔ اعضای ساخته‌شده (۵۸ عضو) با میانگین ساده؛ بعد C&S.', 'بله'),
]
notimpl = [
    ('Boosting (AdaGCN)', 'Sun و همکاران، ICLR 2021', 'هر عضو روی خطاهای قبلی تمرکز کند. با ۶۰٪ برچسب و آموزش تقریباً کامل، وزن‌دهی مجدد گره‌های آموزش سیگنال کمی دارد؛ پیاده‌سازی نشد.'),
    ('Self-training چندمرحله‌ای (M3S)', 'Sun و همکاران، AAAI 2020', 'سود در برچسب بسیار کم است؛ در ۶۰٪ برچسب اثر ناچیز گزارش شده؛ تقطیر I7 نسخهٔ نزدیک آن را پوشش می‌دهد.'),
    ('GLEM (EM بین LM و GNN)', 'Zhao و همکاران، ICLR 2023', 'نیاز به آموزش مشترک LM و GNN دارد؛ برای این پوشه «سریع» نبود. پیشنهاد برای مرحلهٔ بعد.'),
    ('یادگیری ساختار گراف (IDGL، SLAPS)', 'Chen 2020؛ Fatemi 2021', 'مرحلهٔ ۴ ما از kNN/PPR ثابت استفاده می‌کند. یادگیری مشترک ساختار و طبقه‌بندی هنوز آزمایش نشده است. در گزارش SLAPS روی Cora/CiteSeer، kNN-GCN ضعیف بود (۶۶٫۵ و ۶۸٫۳ در تقسیم استاندارد)، پس انتظار زیادی نیست.'),
    ('GraphMix / تنظیم‌گر سازگاری', 'Verma و همکاران، AAAI 2021', 'تنظیم‌گر آموزش GNN، نه ensemble؛ بعد از این مرحله ارزش دارد.'),
    ('Deep Ensembles / Snapshot', 'Lakshminarayanan 2017؛ Huang 2017', 'پایهٔ نظری DIVERGE-1؛ ایدهٔ جدید اضافه نمی‌کند.'),
]

t_lit = h.table(['شناسه', 'ایده', 'منبع', 'چرا ممکن است به DIVERGE کمک کند', 'پیاده‌سازی'], [list(r) for r in lit], rtl_cols=(1, 2, 3, 4))
t_not = h.table(['ایده', 'منبع', 'چرا (هنوز) پیاده نشد'], [list(r) for r in notimpl], rtl_cols=(0, 1, 2))


# ----------------------------------------------------------------------------- results
def result_tables(llm, label):
    path = os.path.join(R, f'ideas_all_{llm}.csv')
    if not os.path.exists(path) or pd.read_csv(path)[['dataset', 'seed']].drop_duplicates().shape[0] < 8:
        return '', None
    s = summarize(llm)
    full = pd.read_csv(path)
    base = full[full.idea == 'D1']
    bu, bl = base.test.mean(), base.learnable_test.mean()
    rows = []
    for _, r in s.iterrows():
        rows.append([r.idea, r['head'], sg(r.cora), sg(r.citeseer), sg(r['mean']), f'{r.wins}/{r.n}', f'{r.p_t:.3f}', f'{r.p_holm:.2f}'])
    t = h.table(['ایده', 'سر ensemble', 'Cora Δ', 'CiteSeer Δ', 'میانگین Δ', 'برد', 'p (t زوجی)', 'p با Holm'], rows, rtl_cols=(0,), left_cols=(1,))
    hd = (f'<h3>{label}</h3><p class="small"><b>دیتاست:</b> Cora و CiteSeer (ستون‌های جدا و میانگین)، supervised ۶۰/۲۰/۲۰، ۴ seed = ۸ جفت. دقت پایه (D1): uniform ‏{bu:.2f}، learnable ‏{bl:.2f} (میانگین ۸ جفت). Δ = تفاوت با D1 با همان seed و همان سر ensemble. پیکربندی هر ایده فقط با validation انتخاب شده است.</p>')
    return hd + t, s


res_llama, s_llama = result_tables('llama_3.2_1B', 'llama-3.2-1B (اجرای اصلی)')
res_gemma, s_gemma = result_tables('gemma2_2B', 'gemma-2-2B (تکرار)')

best = s_llama[s_llama.p_t == s_llama.p_t.min()].iloc[0] if s_llama is not None else None
rep_txt = ''
if s_gemma is not None:
    m = s_llama.merge(s_gemma, on=['idea', 'head'], suffixes=('_l', '_g'))
    rows = [[r.idea, r['head'], sg(r.mean_l), sg(r.mean_g), f'{r.wins_l}/{r.n_l} و {r.wins_g}/{r.n_g}', 'بله' if np.sign(r.mean_l) == np.sign(r.mean_g) and abs(r.mean_l) > .1 and abs(r.mean_g) > .1 else 'خیر'] for _, r in m.iterrows()]
    rep_txt = '<h3>تکرارپذیری بین دو مدل</h3>' + h.table(['ایده', 'سر', 'Δ llama', 'Δ gemma', 'برد', 'هم‌جهت و >۰٫۱؟'], rows, rtl_cols=(0,), left_cols=(1,))

ctl_rows = [[k, n(r.test), n(r.min_member_test)] for k, r in ctl_m.iterrows()]
t_ctl = h.table(['pool (llama، ۸ جفت)', 'دقت ensemble', 'کمترین دقت یک عضو'], ctl_rows, rtl_cols=(0,), left_cols=(0,))

body = f"""
<div style="text-align:center;margin:30px 0 10px"><h1>پژوهش ایده‌های جدید برای بهتر شدن DIVERGE</h1>
<div class="sub">چرا مراحل ۲ تا ۴ بهبود معنادار نداد؟ مرور مقالات قدیمی و جدید؛ پیاده‌سازی سریع ده ایده و آزمون روی Cora و CiteSeer</div></div>
<div class="box"><b>دیتاست همهٔ عددها:</b> Cora و CiteSeer، پروتکل <b>supervised ۶۰/۲۰/۲۰</b>، ۴ seed (۴۲ تا ۴۵)، میانگین ۸ جفت (۲ دیتاست × ۴ seed) مگر ستون جدا باشد. جدول‌های بخش ۱ (تنوع، E01 تا E04) روی llama و میانگین دو دیتاست‌اند.</div>
<h2>خلاصه</h2>
<div class="ok"><ul>
<li><b>چرا مراحل ۲ تا ۴ معنادار نشدند:</b> سقف دقت نزدیک است (اعضای بیشتر اشباع می‌شوند)، هر سه مرحله بعد از همان embedding کار می‌کنند و خطاهایشان هم‌بسته می‌ماند، تنوع S2 از اعضای ضعیف‌تر می‌آید، گراف تمیز است (S3)، و با ۸ جفت فقط اثرهای بالاتر از حدود ۰٫۷ نقطه دیده می‌شود.</li>
<li><b>مرور ادبیات:</b> ۱۵ ایده/روش بررسی شد؛ ۱۰ مورد (I1 تا I10) روی ۸ جفت (۲ دیتاست × ۴ seed) با llama پیاده و آزمون شد.</li>
<li><b>نتیجهٔ صادقانه:</b> هیچ ایده‌ای پس از تصحیح Holm معنادار نشد. در llama تقطیر خودی با سر learnable (+۰٫۵۴) و استخر بزرگ (+۰٫۳) نشانهٔ اسمی داشتند، ولی در gemma تکرار نشدند (تقطیر ‑۰٫۲۵). تنها ایده‌ای که در هر دو مدل مثبت ماند «استخر بزرگ + C&S» است (+۰٫۳۰ و +۰٫۴۱ نقطه، ۷ و ۶ برد از ۸، اسمی). هیچ‌کدام از سقف حدود ۸۴٪ دور نمی‌شود.</li>
</ul></div>
<h2>بخش ۱: چرا مراحل ۲، ۳ و ۴ بهبود معنادار نداد؟</h2>
<p>پاسخ از داده‌های همین پروژه (آزمایش‌های E01 تا E04 و کنترل جدید این پوشه) گرفته شده. هر دلیل با وضعیت شواهد برچسب خورده؛ «فرضیه» یعنی هنوز مستقیم آزمون نشده است.</p>
{R_html}
<h3>جدول ۱ — تنوع و دقت به تفکیک منبع تنوع (میانگین هر دو دیتاست و ۴ seed، llama، uniform)</h3>{t_div}
<h3>جدول ۲ — اثر هر مرحله (E02، llama، uniform)</h3>{t_fac}
<p class="small">S2 یعنی انتخاب encoder متفاوت برای هر init؛ S3 پالایش گراف؛ S4 یک عضو رابطه‌ای برای هر init (پس ۱۰ عضو).</p>
<h3>جدول ۳ — اشباع با تعداد اعضا (E04، SAGE همگن، uniform)</h3>{t_cnt}
<h3>جدول ۴ — کنترل عضو خراب (این پوشه)</h3>{t_ctl}
<p class="small">D1 filtered یعنی اعضایی که validationشان ۱۰ نقطه پایین‌تر از بهترین است حذف شوند. حذف عضو خراب دقت ensemble را تقریباً عوض نمی‌کند.</p>
<h2>بخش ۲: مرور ادبیات و ایده‌ها</h2>
<p>جست‌وجو به مقالات جدید و TAG محدود نشد؛ بیشتر ایده‌ها از مقالات قدیمی‌تر یادگیری گروهی و گراف می‌آیند. ایده‌ها بر اساس یک سؤال انتخاب شدند: <b>اطلاعات تازه از کجا می‌آید که اعضای DIVERGE نداشته‌اند؟</b> (برچسب‌های همسایه، تنظیم embedding، تقطیر روی گره‌های بدون برچسب، برد انتشار متفاوت، تنوع مستقیم در آموزش.)</p>
<h3>ایده‌های پیاده‌شده</h3>{t_lit}
<h3>ایده‌هایی که بررسی شد ولی پیاده نشد</h3>{t_not}
<p class="small">مقالاتی که ذکر شده با جست‌وجوی وب تأیید شدند، به‌جز موارد با برچسب «از حافظه». جزئیات عددی هر مقاله (مثلاً دقت‌های گزارش‌شده) در این گزارش استفاده نشده، چون تقسیم داده‌های آن‌ها با تقسیم ۶۰/۲۰/۲۰ ما متفاوت است.</p>
<h2>بخش ۳: پیاده‌سازی سریع و نتایج</h2>
<div class="q"><b>روش:</b> همهٔ ایده‌ها روی embeddingهای LoRA کش‌شدهٔ llama و روی همان اعضای D1 (۵ عضو SAGE، یکی برای هر init) ساخته شدند. فقط برچسب‌های آموزش برای یادگیری استفاده شد. هر ایده چند پیکربندی دارد (مثلاً T در وزن‌دهی با آنتروپی)؛ پیکربندی بر اساس دقت validation ensemble انتخاب شد، نه test. «Δ» تفاوت زوجی با D1 با همان seed است. با ۸ جفت و ۱۰ ایده برای هر سر، تصحیح Holm انجام شد.</div>
{res_llama}
{res_gemma}
{rep_txt}
<h3>خواندن نتایج</h3>
<ul>
<li>در هیچ‌کدام از دو جدول (llama و gemma) ایده‌ای با p تصحیح‌شده زیر ۰٫۰۵ نیست.</li>
<li>تقطیر خودی با learnable در llama بهترین بود (+۰٫۵۴، p اسمی ۰٫۰۳۵) ولی در gemma منفی شد (‑۰٫۲۵)؛ یعنی تکرار نشد و احتمالاً نوسان انتخاب است. تنها ایدهٔ هم‌جهت در هر دو مدل «استخر بزرگ + C&S» (+۰٫۳۰ و +۰٫۴۱) است که از استخر ۵۸ عضوی می‌آید؛ در E04 هم اعضای بیشتر اندکی کمک می‌کرد، پس نمی‌توان سهم C&S را جدا کرد (بدون کنترل جداگانه).</li>
<li>ABTT به‌تنهایی (۵ عضو) از D1 بدتر بود (ستون «pool ABTT2» در جدول ۴: {n(ctl_m.loc['ABTT2','test'])} در برابر {n(ctl_m.loc['D1','test'])}). سود ظاهری فقط وقتی دیده می‌شود که ۵ عضو ABTT به D1 <i>اضافه</i> شوند، یعنی بیشتر اثر «۱۰ عضو» است نه ABTT؛ در E04 هم اعضای همگن اضافه حدود +۰٫۲ می‌دهند.</li>
<li>انتخاب حریصانهٔ Caruana روی ۵۸ عضو در llama بدتر شد (‑۰٫۸۱، ۰ برد از ۸) ولی در gemma اندکی مثبت (+۰٫۱۶)؛ ناپایدار است و احتمالاً روی validation (≈۲۰٪ گره‌ها) بیش‌برازش می‌کند.</li>
<li>C&S به‌تنهایی در llama (+۰٫۰۳) و gemma (‑۰٫۲۰) سودی نداشت؛ دلیل محتمل: شبکه‌ها روی گره‌های آموزش تقریباً کامل‌اند، پس مرحلهٔ «Correct» سیگنال ندارد(این توضیح آزمون نشده و فرضیه است).</li>
</ul>
<h2>بخش ۴: جمع‌بندی و پیشنهاد</h2>
<ol>
<li><b>ادعای مقاله:</b> هیچ‌کدام از این ده ایده هم «بهبود معنادار» نشان نمی‌دهد. این با تصویر مراحل ۲ تا ۴ سازگار است: روی این دیتاست‌ها و این پروتکل ۶۰/۲۰/۲۰، سقف حدود ۸۴٪ با اعضای گرفته‌شده از همان embedding است.</li>
<li><b>جهت‌های واقعاً متفاوت (پیشنهاد):</b> (الف) اطلاعات تازه در سطح <i>LLM/متن</i> (مثلاً LLM دیگر، یا prompt متفاوت) نه فقط init LoRA؛ (ب) رژیم کم‌برچسب (۱ تا ۵٪)، جایی که C&S، self-training و تقطیر در ادبیات بیشترین سود را دارند و DIVERGE هنوز آزمایش نشده؛ (پ) دیتاست‌های بزرگ‌تر و ناهمگن‌تر (Arxiv، Products) که گراف نویزی‌تر و باقی‌ماندهٔ خطا بیشتر است؛ (ت) افزایش تعداد seed تا ۱۰ تا ۲۰ برای رسیدن به توان آماری کافی.</li>
<li><b>خوش‌بینانه‌ترین ادعای قابل‌دفاع فعلی:</b> هیچ ایده‌ای هنوز ادعا نمی‌شود. «استخر بزرگ + C&S» فقط یک نشانهٔ اسمی (+۰٫۳ تا +۰٫۴) دارد و باید با کنترل هم‌تعداد (۵۸ عضو بدون C&S در برابر با C&S) و seed بیشتر آزمون شود.</li>
</ol>
<h2>محدودیت‌ها</h2>
<ul>
<li>۸ جفت؛ بسیاری از Δها در حد نوسان‌اند. p ها اسمی هستند مگر ستون Holm.</li>
<li>فقط llama و gemma اجرا شد؛ smollm اجرا نشد.</li>
<li>پیکربندی‌ها با validation انتخاب شدند ولی کوچک بودن validation (≈۲۰٪) نوسان انتخاب را زیاد می‌کند.</li>
<li>ایدهٔ I2 فقط نسخهٔ بدون پارامتر است؛ دروازهٔ یادگرفتنی (Mowst/GMoE) پیاده نشد.</li>
<li>تقطیر I7 از ensemble D1 که روی همان تقسیم آموزش دیده استفاده می‌کند؛ هیچ برچسب validation/test استفاده نشده.</li>
<li>تقسیم ۶۰/۲۰/۲۰ پروژه است و با تقسیم‌های استاندارد ادبیات (مثلاً ۱۴۰ گرهٔ آموزش) فرق دارد؛ پس سطح مطلق ۸۴٪ با اعداد چاپ‌شده قابل مقایسه نیست.</li>
</ul>
<h2>فایل‌ها (همهٔ تغییرات فقط در این پوشه)</h2>
<ul class="small">
<li>ideas.py — پیاده‌سازی ایده‌ها (I1 تا I8)</li><li>run_ideas.py — اجرا، خروجی results/ideas_all_&lt;llm&gt;.csv</li><li>analyze.py — مقایسهٔ زوجی و Holm</li>
<li>control_collapse.py — کنترل عضو خراب / ABTT</li><li>build_report.py — ساخت همین گزارش</li>
</ul>
"""
doc = f'<!doctype html><html lang="fa" dir="rtl"><head><meta charset="utf-8"><title>DIVERGE research ideas</title><style>{h.CSS}</style></head><body>{body}</body></html>'
hp = os.path.join(HERE, 'made_research_report_fa.html')
open(hp, 'w', encoding='utf-8').write(doc)
h.to_pdf(hp, os.path.join(HERE, 'made_research_report_fa.pdf'))
print('done')
