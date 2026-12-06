import glob, os, pandas as pd, json, re

def clean(t):
    t = re.sub(r'\s+', ' ', str(t)).strip()
    return t

DATA_PATH = '/Users/zhonghuzuo/Documents/qwen-esci-sft-dpo/esci'

files = sorted(glob.glob(f'{DATA_PATH}/*.parquet', recursive=True))
files = [f for f in files if 'test' not in os.path.basename(f).lower()]
COLS = ['query', 'product_title', 'esci_label', 'product_locale']
df_all = pd.concat([pd.read_parquet(f, columns=COLS) for f in files], ignore_index=True)

LABEL_MAP = {'Exact': 'E', 'Substitute': 'S', 'Irrelevant': 'I',
             'Complement': 'C', 'E': 'E', 'S': 'S', 'I': 'I', 'C': 'C'}
df_all['esci_label'] = df_all['esci_label'].map(LABEL_MAP)
assert df_all['esci_label'].notna().all, '出现未识别的label取值'

df_all['product_title'] = df_all['product_title'].map(clean)
df_all = df_all[df_all['product_title'].str.len().between(8, 120)]

if 'product_locale' in df_all.columns:
    df_all = df_all[df_all['product_locale'] == 'us']

df_pos = df_all[df_all['esci_label'] == 'E'].groupby('query').head(5)
df_neg = df_all[df_all['esci_label'] == 'I'].groupby('query').head(5)

pos = df_pos.groupby('query')['product_title'].apply(list).to_dict()
neg = df_neg.groupby('query')['product_title'].apply(list).to_dict()

INSTRUCTION = "You are a search suggest engine. Give a user query, output one relevant product title."

pairs = []
for q, good in pos.items():
    if q in neg and good and neg[q]:
        pairs.append({
            'instruction': INSTRUCTION,
            'input': f'User query: {q}',
            'chosen': good[0],
            'rejected': neg[q][0],
        })

pd.DataFrame(pairs).sample(min(10000, len(pairs)), random_state=42) \
    .to_json(f'{DATA_PATH}/esci_dpo.json', orient='records', force_ascii=False, indent=1)

print(len(pairs))