import numpy as np
import pandas as pd

df1 = pd.read_csv('data_decay_states (1).csv', header=None, skiprows=2)
df1 = df1.dropna(subset=[0])
df1[0] = pd.to_numeric(df1[0], errors='coerce')
df1 = df1.dropna(subset=[0])

print('=== Decay States ===')
for col, name in [(1, 'new'), (2, 'decay1'), (3, 'decay2'), (4, 'decay3')]:
    mask = df1[col].notna()
    t = df1.loc[mask, col].astype(float).values
    V = df1.loc[mask, 0].values
    print(f'{name}: {len(t)} pts, time=[{t.min():.1f},{t.max():.1f}], V=[{V.min():.3f},{V.max():.3f}]')

# Check paper numbers
mask_new = df1[1].notna()
t_new = df1.loc[mask_new, 1].astype(float).values
print(f'\nNew battery total time: {t_new.max():.1f} min (paper: 1281.1)')

mask_d3 = df1[4].notna()
t_d3 = df1.loc[mask_d3, 4].astype(float).values
V_d3 = df1.loc[mask_d3, 0].values
print(f'Decay3 total time: {t_d3.max():.1f} min (paper: 596.2)')
print(f'Decay3 min V: {V_d3.min():.3f} V (paper: 9.765)')
print(f'Decay3 points: {len(t_d3)} (paper: 148)')

# Check data_2nd.csv
print('\n=== Data_2nd.csv ===')
df2 = pd.read_csv('data_2nd.csv', header=None, skiprows=2)
df2 = df2.dropna(subset=[0])
df2[0] = pd.to_numeric(df2[0], errors='coerce')
df2 = df2.dropna(subset=[0])
print(f'Rows: {len(df2)}, Cols: {df2.shape[1]}')
for col in range(df2.shape[1]):
    non_null = df2[col].notna().sum()
    if non_null > 0:
        vals = df2.loc[df2[col].notna(), col].astype(float)
        print(f'Col {col}: {non_null} pts, [{vals.min():.3f}, {vals.max():.3f}]')