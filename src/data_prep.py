import json
import pathlib
import pandas as pd
from sklearn.model_selection import train_test_split

RAW = 'data/raw/complaints.csv'
OUT = pathlib.Path('data/processed')
OUT.mkdir(parents=True, exist_ok=True)

N_CLASSES = 6
PER_CLASS = 5000
SEED = 42

MERGE = {
    'Credit reporting or other personal consumer reports': 'Credit reporting',
    'Credit reporting, credit repair services, or other personal consumer reports': 'Credit reporting',
    'Credit card or prepaid card': 'Credit or prepaid card',
    'Credit card': 'Credit or prepaid card',
    'Prepaid card': 'Credit or prepaid card',
    'Bank account or service': 'Bank account',
    'Checking or savings account': 'Bank account',
    'Money transfers': 'Money transfer',
    'Money transfer, virtual currency, or money service': 'Money transfer',
    'Virtual currency': 'Money transfer',
    'Payday loan': 'Payday or personal loan',
    'Payday loan, title loan, or personal loan': 'Payday or personal loan',
    'Payday loan, title loan, personal loan, or advance loan': 'Payday or personal loan',
}


def main():
    df = pd.read_csv(RAW, usecols=['Product', 'Consumer complaint narrative'])
    df = df.dropna().rename(columns={'Product': 'label',
                                     'Consumer complaint narrative': 'text'})
    df['label'] = df['label'].replace(MERGE)

    # remove the XXXX redaction markers and extra whitespace
    df['text'] = (df['text']
              .str.replace(r'\{\$[\d,\.]+\}', ' AMOUNT ', regex=True)
              .str.replace(r'X{2,}', ' ', regex=True)
              .str.split().str.join(' '))
    df = df[df['text'].str.len() > 30]
    df = df.drop_duplicates(subset='text')

    print('Counts after merging:')
    print(df['label'].value_counts(), '\n')

    top = df['label'].value_counts().nlargest(N_CLASSES).index
    df = df[df['label'].isin(top)]
    parts = [g.sample(min(len(g), PER_CLASS), random_state=SEED) for _, g in df.groupby('label')]
    df = pd.concat(parts).reset_index(drop=True)

    labels = sorted(df['label'].unique())
    label2id = {l: i for i, l in enumerate(labels)}
    df['y'] = df['label'].map(label2id)

    train, temp = train_test_split(df, test_size=0.3, stratify=df['y'], random_state=SEED)
    val, test = train_test_split(temp, test_size=0.5, stratify=temp['y'], random_state=SEED)

    for name, part in [('train', train), ('val', val), ('test', test)]:
        part.to_csv(OUT / f'{name}.csv', index=False)
    (OUT / 'labels.json').write_text(json.dumps(labels, indent=2))

    print('Selected classes:')
    print(df['label'].value_counts(), '\n')
    print('train / val / test sizes:', len(train), len(val), len(test))


if __name__ == '__main__':
    main()