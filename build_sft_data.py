import glob, os, pandas as pd, json, re

DATA_PATH = '/Users/zhonghuzuo/Documents/qwen-esci-sft-dpo/esci'

files = sorted(glob.glob('{}/*.parquet'.format(DATA_PATH), recursive=True))
files = [f for f in files if 'test' not in os.path.basename(f).lower()]

COLS = ['query', 'product_title', 'esci_label', 'product_locale']
df = pd.concat([pd.read_parquet(f, columns=COLS) for f in files], ignore_index=True)

print(df.columns.tolist(), len(df))
print(df['esci_label'].value_counts())

LABEL_MAP = {'Exact': 'E', 'Substitute': 'S', 'Irrelevant': 'I',
             'Complement': 'C', 'E': 'E', 'S': 'S', 'I': 'I', 'C': 'C'}
df['esci_label'] = df['esci_label'].map(LABEL_MAP)

assert df['esci_label'].notna().all() , "出现未识别的 label 取值，先核对上面的 value_counts"

if 'product_locale' in df.columns:
    df = df[df['product_locale'] == 'us']

df = df[df['esci_label'].isin(['E', 'S'])]

assert len(df) > 0, "过滤后为空——检查 label 归一化与 locale 取值"
print('可用样本数: ', len(df), 'query 去重数: ', df['query'].nunique())

def clean(t):
    t = re.sub(r'\s+', ' ', str(t).strip())
    return t

df['product_title'] = df['product_title'].map(clean)
df = df[df['product_title'].str.len().between(8, 120)]

df = df.groupby('query').head(5)
df = df.sample(min(30000, len(df)), random_state=42)

INSTRUCTION = "You are a search suggest engine. Give a user query, output one relevant product title."

samples = [
    {"instruction": INSTRUCTION, 'input': f'User query: {r.query}', 'output': r.product_title} for r in df.itertuples()
]

with open(f'{DATA_PATH}/esci_sft.json', 'w') as f:
    json.dump(samples, f , ensure_ascii=False, indent=1)

print(len(samples))