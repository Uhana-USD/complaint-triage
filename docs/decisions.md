# Project decisions

## Data

- Source: CFPB Consumer Complaint Database Narratives Archive, export
  May 2021 through October 2022 (accessed Nov 2026). The live database no
  longer includes narratives, so the archive is the source.
- 977,426 complaints in the export, 408,046 with a narrative.
- Merged near-duplicate product labels: credit card and prepaid card,
  checking or savings and bank account, money transfer variants, payday and
  personal loan variants, and the two credit reporting labels.
- Kept the 6 largest classes after merging: Credit reporting, Debt collection,
  Credit or prepaid card, Bank account, Mortgage, Money transfer. Dropped
  Vehicle loan, Student loan and Payday or personal loan (too small).
- Removed exact duplicate narratives (Credit reporting dropped from 260,873 to
  167,387) to prevent train/test leakage.
- Cleaning: removed XXXX redaction markers, normalised whitespace, dropped
  narratives of 30 characters or fewer.
- Sampled 5,000 per class (30,000 total), stratified 70/15/15 split,
  seed 42.
- Final split sizes: 21,000 train / 4,500 validation / 4,500 test.

## Limitations noted so far

- Credit reporting is the majority class in the real data. The balanced
  sample does not reflect the natural distribution, so macro-F1 on the
  balanced test set will not match real-world performance.
- One export window only (May 2021 to October 2022); wording and product
  labels change over time.
