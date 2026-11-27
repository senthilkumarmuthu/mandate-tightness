import pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
T = pd.read_csv('results/summary.csv')
doms = [('marketplace','Marketplace (Amazon, 2020–2022)'), ('grocery','Grocery (Complete Journey, 2017)'), ('apparel','Apparel (H&M, 2019–2020)')]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
col = {'D0':'#1f4e79','D1':'#2e75b6','D2':'#c55a11','D3':'#bf9000','D4':'#548235','D5':'#7030a0'}
for ax, (d, title) in zip(axes, doms):
    t = T[T.domain == d]
    ax.fill_between([0, .10], .5, 1.0, color='#e2efda', zorder=0)
    ax.text(.005, .97, 'usable zone', fontsize=8, color='#375623', va='top')
    ax.plot([0, 1], [0, 1], ls=':', color='grey', lw=1)
    for _, r in t.iterrows():
        base, _, ren = r.design.partition('@')
        if ren and ren != 'day':
            continue
        mk = 'o' if not ren else 's'
        ax.errorbar(r.fb, r['catch'], xerr=[[r.fb - r.fb_lo], [r.fb_hi - r.fb]], yerr=[[r['catch'] - r.catch_lo], [r.catch_hi - r['catch']]],
                    fmt=mk, color=col[base], mfc=col[base] if not ren else 'white', ms=7, capsize=0, lw=1)
        ax.annotate(r.design.replace('@day', ' daily'), (r.fb, r['catch']), textcoords='offset points',
                    xytext=((-22, -12) if base == 'D0' else (6, -10 if ren else 4)), fontsize=8, color=col[base])
    ax.set_title(title, fontsize=10); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel('False-block rate (share of real purchases refused)')
    ax.grid(alpha=.25)
axes[0].set_ylabel('Catch rate (share of agent mistakes refused)')
fig.text(.5, -.03, 'Filled circles: mandate fixed for the test window. Open squares: scope renewed daily. Dotted line: catching no more than you block. 95% bootstrap intervals are smaller than the markers.', ha='center', fontsize=8)
fig.tight_layout(); fig.savefig('results/fig1_frontier.png', dpi=200, bbox_inches='tight'); fig.savefig('results/Figure_1.pdf', bbox_inches='tight'); fig.savefig('results/Figure_1.png', dpi=600, bbox_inches='tight')
