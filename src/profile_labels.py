import pandas as pd

df = pd.read_csv('data/raw/complaints.csv', usecols=['Product', 'Consumer complaint narrative'])
print('total rows:', len(df))
df = df.dropna()
print('rows with narrative:', len(df))
print(df['Product'].value_counts())