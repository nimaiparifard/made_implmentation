"""HTML helpers for the full Persian report (RTL page, tables, cards, figures)."""
import html
import os
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PAL = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#7A7A7A']
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .3})

CSS = """
@page { size: A4; margin: 15mm 13mm; }
body { font-family: 'Vazirmatn','Segoe UI','Tahoma',sans-serif; direction: rtl; text-align: right; line-height: 1.8; font-size: 11pt; color: #1b1b1b; }
h1 { font-size: 21pt; margin: 0 0 4px; }
h2 { font-size: 15pt; margin: 26px 0 6px; border-bottom: 2px solid #0072B2; padding-bottom: 3px; page-break-after: avoid; }
h3 { font-size: 12.5pt; margin: 18px 0 4px; color: #0b4f86; page-break-after: avoid; }
h4 { font-size: 11pt; margin: 12px 0 2px; page-break-after: avoid; }
.sub { color: #555; font-size: 10.5pt; margin-bottom: 8px; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 10px; font-size: 9pt; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #c9c9c9; padding: 2px 5px; }
th { background: #eef3f8; }
td.n, th.n { direction: ltr; text-align: center; }
td.r { direction: rtl; text-align: right; }
td.l { direction: ltr; text-align: left; font-family: Consolas, monospace; }
tr.best td { background: #e3f4e8; font-weight: 600; }
.box { border: 1px solid #d9a441; background: #fff7e6; padding: 6px 10px; margin: 8px 0; }
.ok { border: 1px solid #5aa36a; background: #eef8f0; padding: 6px 10px; margin: 8px 0; }
.learn { border-right: 4px solid #009E73; background: #eef8f4; padding: 6px 12px; margin: 8px 0; }
.q { border-right: 4px solid #0072B2; background: #eef3f8; padding: 4px 12px; margin: 8px 0; }
.card { page-break-inside: auto; margin-top: 14px; }
img { max-width: 100%; display: block; margin: 6px auto; }
.cap { font-size: 9.5pt; color: #444; text-align: center; margin-top: -2px; }
ul { margin: 3px 0; padding-right: 22px; } li { margin: 2px 0; }
span.en { direction: ltr; unicode-bidi: embed; font-family: Consolas, monospace; font-size: 9.5pt; }
.toc li { margin: 1px 0; } .toc a { text-decoration: none; color: #0b4f86; }
.small { font-size: 9pt; color: #444; }
"""


def en(s):
    return f'<span class="en">{html.escape(str(s))}</span>'


def sg(x, d=2):
    """signed number string for use inside RTL text/cells."""
    return '–' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:+.{d}f}'


def f2(x, d=2):
    return '–' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{d}f}'


def table(headers, rows, rtl_cols=(0,), left_cols=(), best=None, best_high=True):
    """best: (col index) -> highlight the row with the max/min numeric value in that column."""
    bi = None
    if best is not None:
        vals = []
        for r in rows:
            try:
                vals.append(float(str(r[best]).split('±')[0].replace('+', '')))
            except ValueError:
                vals.append(np.nan)
        if np.isfinite(vals).any():
            bi = int(np.nanargmax(vals) if best_high else np.nanargmin(vals))
    h = ''.join(f'<th class="{"" if i in rtl_cols else "n"}">{x}</th>' for i, x in enumerate(headers))
    body = ''
    for k, r in enumerate(rows):
        c = ''
        for i, x in enumerate(r):
            cls = 'r' if i in rtl_cols else ('l' if i in left_cols else 'n')
            c += f'<td class="{cls}">{x}</td>'
        body += f'<tr class="{"best" if k == bi else ""}">{c}</tr>'
    return f'<table><tr>{h}</tr>{body}</table>'


def card(anchor, title, question, design, tables_html, learned, extra=''):
    """One experiment: question, short design, tables, what we learned."""
    L = ''.join(f'<li>{x}</li>' for x in learned)
    return (f'<div class="card"><h3 id="{anchor}">{title}</h3>'
            f'<div class="q"><b>سؤال:</b> {question}</div>'
            f'<p><b>روش اجرا:</b> {design}</p>{tables_html}{extra}'
            f'<div class="learn"><b>چه فهمیدیم؟</b><ul>{L}</ul></div></div>')


def savefig(name, fig):
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'figs', name + '.png'), dpi=165)
    plt.close(fig)
    return f'<img src="figs/{name}.png">'


def to_pdf(html_path, pdf_path):
    exe = next(p for p in (r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe', r'C:\Program Files\Google\Chrome\Application\chrome.exe') if os.path.exists(p))
    subprocess.run([exe, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={pdf_path}',
                    'file:///' + html_path.replace('\\', '/')], check=True, timeout=600, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
