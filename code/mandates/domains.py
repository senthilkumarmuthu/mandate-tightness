from mandates.data import load_marketplace, load_grocery, load_apparel
import os
UP = os.environ.get('MANDATE_DATA', 'data')
DOMAINS = {
  'marketplace': dict(load=lambda: load_marketplace(f'{UP}/amazon-purchases.csv'), train_months=12, test_months=6,
                      ends=['2020-06-30','2020-12-31','2021-06-30','2021-12-31','2022-06-30'],
                      scope=['D2','D3','D5'], grocery=False),
  'grocery': dict(load=lambda: load_grocery(f'{UP}/cj_compact'), train_months=6, test_months=2,
                  ends=['2017-06-30','2017-07-31','2017-08-31','2017-09-30','2017-10-31'],
                  scope=['D2','D3','D4','D5'], grocery=True),
  'grocery_coarse': dict(load=lambda: load_grocery(f'{UP}/cj_compact', level='category'), train_months=6, test_months=2,
                  ends=['2017-06-30','2017-07-31','2017-08-31','2017-09-30','2017-10-31'],
                  scope=['D2','D3','D4'], grocery=True),
  'apparel': dict(load=lambda: load_apparel(f'{UP}/hm_compact'), train_months=6, test_months=6,
                  ends=['2019-03-31','2019-06-30','2019-09-30','2019-12-31','2020-03-22'],
                  scope=['D2','D3'], grocery=False),
}
def designs(scope):
    out = ['D0','D1'] + list(scope)
    for r in ['month','week','day']:
        out += [f'{s}@{r}' for s in scope]
    return out
