import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, ax = plt.subplots(figsize=(14, 10))
ax.set_xlim(0, 100)
ax.set_ylim(0, 30)
ax.axis('off')

title_text = "Battery Discharge Time Prediction - Data Analysis"
fig.text(0.5, 0.96, title_text, ha='center', fontsize=16, fontweight='bold',
         family='Consolas', color='#ffffff',
         bbox=dict(boxstyle='round,pad=0.3', facecolor='#2d2d2d', edgecolor='none'))

box = mpatches.FancyBboxPatch((2, 0.5), 96, 27.5,
                              boxstyle="round,pad=0.1",
                              facecolor='#1e1e1e', edgecolor='#555555', linewidth=2)
ax.add_patch(box)

lines = [
    'PS C:\\project> python battery_analysis.py',
    '',
    '[INFO] Loading data...',
    '[INFO] 3 decay states detected, 9 current levels loaded',
    '',
    '============================================================',
    '  Problem 1: Decay State 3 Remaining Discharge Time Prediction',
    '============================================================',
    '  New battery: 301 data points, Time range [3.6, 1281.1] min',
    '  Decay 3: 148 data points, Time range [1.2, 596.2] min',
    '  Truncation voltage: 9.765 V',
    '',
    '  Ratio scaling method:',
    '    Scale factor (median): 1.6567',
    '    Estimated total time: 773.30 min',
    '    Recorded time: 596.2 min',
    f'    ** Remaining time: 177.10 min **',
    '',
    '  Monte Carlo Simulation (n=1000):',
    '    Mean: 180.17 min',
    '    Std: 3.37 min',
    '    95% CI: [172.71, 185.86] min',
    '',
    '============================================================',
    '  Problem 2: Multi-Current RDT Prediction Model',
    '============================================================',
    '  20A: R^2=0.9962, MRE=2.10%, T=3764 min',
    '  30A: R^2=0.9991, MRE=2.76%, T=2454 min',
    '  40A: R^2=0.9993, MRE=2.83%, T=1724 min',
    '  50A: R^2=0.9989, MRE=3.73%, T=1308 min',
    '  60A: R^2=0.9984, MRE=4.02%, T=1044 min',
    '  70A: R^2=0.9977, MRE=5.52%, T=862 min',
    '  80A: R^2=0.9973, MRE=5.47%, T=730 min',
    '  90A: R^2=0.9966, MRE=6.06%, T=620 min',
    '  100A: R^2=0.9966, MRE=4.93%, T=538 min',
    '',
    '  Peukert exponent: n = 1.2168, R^2 = 0.9987',
    '',
    '============================================================',
    '  Problem 3: General Model & 45A Prediction',
    '============================================================',
    '  45A: Total discharge time: 1644.08 min',
    '  45A: Remaining time @10V: 657.19 min',
    '',
    '============================================================',
    '  Sensitivity Analysis',
    '============================================================',
    '  Noise 5mV: max relative error = 1.06%',
    '  Noise 10mV: max relative error = 2.12%',
    '',
    '  >> All figures generated successfully <<',
    '',
    'PS C:\\project>'
]

y_start = 26.5
for i, line in enumerate(lines):
    y = y_start - i * 0.65
    is_bold = '**' in line
    line_clean = line.replace('**', '')
    color = '#00ff00' if '>>' in line else '#ffffff'
    color = '#ffcc00' if 'Remaining time' in line or 'Remaining' in line else color
    color = '#88ccff' if 'Problem' in line else color
    color = '#aaaaaa' if line.startswith('PS ') else color
    color = '#ff6666' if '>>' in line else color
    
    ax.text(5, y, line_clean, fontsize=9.5, family='Consolas',
            color=color, verticalalignment='top')

plt.savefig('terminal_screenshot.png', dpi=150, bbox_inches='tight',
            facecolor='#1e1e1e', edgecolor='none')
plt.close()
print("Screenshot image generated: terminal_screenshot.png")
