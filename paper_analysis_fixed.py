import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.interpolate import interp1d
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ==================== 全局配置 ====================
# 尝试使用中文字体，优先 SimSun（宋体），其次 SimHei（黑体）
import matplotlib.font_manager as fm
import os

# 检测可用中文字体
_cn_fonts = ['SimSun', 'SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei',
             'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'Noto Serif CJK SC',
             'Source Han Sans SC', 'AR PL UMing CN', 'DejaVu Sans']
_available_font = None
for f in _cn_fonts:
    try:
        fp = fm.findfont(f, fallback_to_default=False)
        if fp and 'DejaVu' not in fp:
            _available_font = f
            break
    except:
        continue

if _available_font:
    plt.rcParams['font.sans-serif'] = [_available_font, 'DejaVu Sans']
    USE_CN = True
    print(f"[INFO] 使用中文字体: {_available_font}")
else:
    # 如果没有中文字体，尝试下载
    print("[INFO] 未检测到中文字体，尝试安装...")
    os.system("apt-get update -qq && apt-get install -y -qq fonts-wqy-zenhei fonts-wqy-microhei 2>/dev/null")
    fm._load_fontmanager(try_read_cache=False)
    for f in ['WenQuanYi Zen Hei', 'WenQuanYi Micro Hei']:
        try:
            fp = fm.findfont(f, fallback_to_default=False)
            if fp and 'DejaVu' not in fp:
                _available_font = f
                break
        except:
            continue
    if _available_font:
        plt.rcParams['font.sans-serif'] = [_available_font, 'DejaVu Sans']
        USE_CN = True
        print(f"[INFO] 安装后使用中文字体: {_available_font}")
    else:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        USE_CN = False
        print("[WARN] 无法安装中文字体，使用英文标签")

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['figure.figsize'] = (10, 6)

def label(cn, en):
    """根据字体可用性选择中文或英文标签"""
    return cn if USE_CN else en

# ==================== 数据加载 ====================
def load_decay_data():
    """从CSV加载衰减状态数据（附件1）"""
    df = pd.read_csv(r'data_decay_states (1).csv', header=None, skiprows=2)
    df = df.dropna(subset=[0])
    df[0] = pd.to_numeric(df[0], errors='coerce')
    df = df.dropna(subset=[0])
    
    data = {}
    for col, name in [(1, 'new'), (2, 'decay1'), (3, 'decay2'), (4, 'decay3')]:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        mask = df[col].notna()
        t = df.loc[mask, col].values
        V = df.loc[mask, 0].values
        data[name] = {'t': t, 'V': V}
    return data

def load_current_data():
    """从CSV加载多电流放电数据（附件2）"""
    df = pd.read_csv(r'data_multi_current (1).csv', header=None, skiprows=2)
    df = df.dropna(subset=[0])
    df[0] = pd.to_numeric(df[0], errors='coerce')
    df = df.dropna(subset=[0])
    
    currents = [20, 30, 40, 50, 60, 70, 80, 90, 100]
    data = {}
    for idx, I in enumerate(currents):
        col = idx + 1
        df[col] = pd.to_numeric(df[col], errors='coerce')
        mask = df[col].notna()
        t = df.loc[mask, 0].values
        V = df.loc[mask, col].values
        data[I] = {'t': t, 'V': V}
    return data

# ==================== 模型定义 ====================
def quadratic_rem(V, a, b):
    """二次剩余时间模型: t_rem = a*(V-9)^2 + b*(V-9)"""
    x = V - 9.0
    return a * x**2 + b * x

def double_exp(t, m, n, k, q):
    """双指数模型: V(t) = m*exp(n*t) + k*exp(q*t)"""
    return m * np.exp(n * t) + k * np.exp(q * t)

def get_general_params(I):
    """通用模型参数: 根据电流I计算a和b"""
    a = -603.69 * np.log(I) + 2919.53
    b = 62.98 * np.log(I) - 204.04
    return a, b

# ==================== 问题1: 衰减状态3预测 ====================
def solve_problem1(decay_data):
    print("=" * 60)
    print("问题1: 衰减状态3剩余放电时间预测")
    print("=" * 60)
    
    V_new = decay_data['new']['V']
    t_new = decay_data['new']['t']
    V_d3 = decay_data['decay3']['V']
    t_d3 = decay_data['decay3']['t']
    
    print(f"新电池: {len(t_new)}个数据点, 时间范围 [{t_new.min():.1f}, {t_new.max():.1f}] min")
    print(f"衰减3: {len(t_d3)}个数据点, 时间范围 [{t_d3.min():.1f}, {t_d3.max():.1f}] min")
    print(f"衰减3截断电压: {V_d3.min():.3f} V")
    
    # ========== 方法: 曲线相似性比例缩放法 ==========
    V_min_sample = max(V_d3.min(), 9.8)
    V_max_sample = min(V_d3.max(), V_new.max()) - 0.05
    Vs = np.arange(V_min_sample, V_max_sample, 0.05)
    
    f_new = interp1d(V_new[::-1], t_new[::-1], kind='linear', fill_value='extrapolate')
    f_d3 = interp1d(V_d3[::-1], t_d3[::-1], kind='linear', fill_value='extrapolate')
    
    ratios = []
    for V in Vs:
        t_n = f_new(V)
        t_d = f_d3(V)
        if t_n > 0 and t_d > 0:
            ratios.append(t_n / t_d)
    
    ratios = np.array(ratios)
    scale_factor = np.median(ratios)
    
    T_new_total = t_new.max()
    T_total_d3_est = T_new_total / scale_factor
    t_rem_d3 = T_total_d3_est - t_d3.max()
    
    print(f"\n比例缩放法结果:")
    print(f"  采样电压范围: [{Vs.min():.2f}, {Vs.max():.2f}] V")
    print(f"  采样点数: {len(ratios)}")
    print(f"  缩放因子(中位数): {scale_factor:.4f}")
    print(f"  新电池总时间: {T_new_total:.1f} min")
    print(f"  估计衰减3总时间: {T_total_d3_est:.2f} min")
    print(f"  衰减3已记录时间: {t_d3.max():.1f} min")
    print(f"  剩余放电时间: {t_rem_d3:.2f} min")
    
    # ========== 二次逆函数模型拟合 ==========
    mask_new = V_new >= 9.0
    popt_new, _ = curve_fit(quadratic_rem, V_new[mask_new], t_new.max() - t_new[mask_new], maxfev=50000)
    a_new, b_new = popt_new
    
    t_pred_new = quadratic_rem(V_new[mask_new], a_new, b_new)
    t_actual_new = t_new.max() - t_new[mask_new]
    r2 = r2_score(t_actual_new, t_pred_new)
    
    print(f"\n二次模型拟合(新电池数据):")
    print(f"  a = {a_new:.2f}, b = {b_new:.2f}")
    print(f"  R^2 = {r2:.4f}")
    
    # ========== Monte Carlo不确定性分析 ==========
    np.random.seed(42)
    n_sim = 1000
    mc_results = []
    
    for _ in range(n_sim):
        V_noisy = V_d3 + np.random.normal(0, 0.005, len(V_d3))
        f_d3_noisy = interp1d(V_noisy[::-1], t_d3[::-1], kind='linear', fill_value='extrapolate')
        
        ratios_mc = []
        for V in Vs:
            try:
                t_n = f_new(V)
                t_d = f_d3_noisy(V)
                if t_n > 0 and t_d > 0:
                    ratios_mc.append(t_n / t_d)
            except:
                continue
        
        if len(ratios_mc) > 5:
            sf_mc = np.median(ratios_mc)
            T_mc = T_new_total / sf_mc
            t_rem_mc = T_mc - t_d3.max()
            mc_results.append(t_rem_mc)
    
    mc_results = np.array(mc_results)
    mc_mean = np.mean(mc_results)
    mc_std = np.std(mc_results)
    mc_ci = np.percentile(mc_results, [2.5, 97.5])
    
    print(f"\nMonte Carlo模拟 (n={n_sim}):")
    print(f"  均值: {mc_mean:.2f} min")
    print(f"  标准差: {mc_std:.2f} min")
    print(f"  95%置信区间: [{mc_ci[0]:.2f}, {mc_ci[1]:.2f}] min")
    
    # ========== 图1: 不同衰减状态下放电曲线对比 ==========
    fig, ax = plt.subplots(figsize=(10, 6))
    cn_labels = {
        'new': ('新电池', 'blue'),
        'decay1': ('衰减状态1', 'green'),
        'decay2': ('衰减状态2', 'orange'),
        'decay3': ('衰减状态3', 'red')
    }
    for name in ['new', 'decay1', 'decay2', 'decay3']:
        d = decay_data[name]
        lbl, color = cn_labels[name]
        ax.plot(d['t'], d['V'], color=color, label=lbl, linewidth=1.5)
    ax.axhline(y=9.0, color='gray', linestyle='--', alpha=0.5,
               label=label('截止电压 (9V)', 'Cutoff Voltage (9V)'))
    ax.axvline(x=596.2, color='red', linestyle=':', alpha=0.5,
               label=label('截断点', 'Truncation Point'))
    ax.set_xlabel(label('放电时间 (min)', 'Discharge Time (min)'), fontsize=12)
    ax.set_ylabel(label('端电压 (V)', 'Terminal Voltage (V)'), fontsize=12)
    ax.set_title(label('图1  不同衰减状态下的放电曲线对比',
                       'Fig.1 Discharge Curves at Different Decay States'), fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1350)
    plt.tight_layout()
    plt.savefig('fig1_decay_curves.png', dpi=150)
    plt.close()
    
    # ========== 图3: 衰减状态3外推预测 ==========
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t_d3, V_d3, 'ro-', markersize=2,
            label=label('衰减状态3（实测）', 'Decay State 3 (measured)'))
    
    t_extrap = np.linspace(t_d3.max(), T_total_d3_est, 100)
    V_extrap = []
    for t in t_extrap:
        t_rem_t = T_total_d3_est - t
        x = (-b_new + np.sqrt(b_new**2 + 4*a_new*t_rem_t)) / (2*a_new)
        V_extrap.append(x + 9)
    V_extrap = np.array(V_extrap)
    ax.plot(t_extrap, V_extrap, 'b--', linewidth=2,
            label=label(f'外推预测 (t_rem={T_total_d3_est - t_d3.max():.1f} min)',
                        f'Extrapolation (t_rem={T_total_d3_est - t_d3.max():.1f} min)'))
    
    ax.axhspan(9.0, 9.765, alpha=0.1, color='blue',
               label=label('外推区间', 'Extrapolation region'))
    ax.axhline(y=9.0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel(label('放电时间 (min)', 'Discharge Time (min)'), fontsize=12)
    ax.set_ylabel(label('端电压 (V)', 'Terminal Voltage (V)'), fontsize=12)
    ax.set_title(label(
        f'图3  衰减状态3外推预测（剩余时间 = {T_total_d3_est - t_d3.max():.1f} min）',
        f'Fig.2 Decay State 3 Extrapolation (Remaining Time = {T_total_d3_est - t_d3.max():.1f} min)'),
        fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('fig3_extrapolation.png', dpi=150)
    plt.close()
    
    # ========== 图4: Monte Carlo不确定性分析 ==========
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].hist(mc_results, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
    axes[0].axvline(mc_mean, color='red', linewidth=2,
                    label=label(f'均值 = {mc_mean:.2f}', f'Mean = {mc_mean:.2f}'))
    axes[0].axvline(mc_ci[0], color='orange', linestyle='--',
                    label=label(f'95%置信区间: [{mc_ci[0]:.1f}, {mc_ci[1]:.1f}]',
                                f'95% CI: [{mc_ci[0]:.1f}, {mc_ci[1]:.1f}]'))
    axes[0].axvline(mc_ci[1], color='orange', linestyle='--')
    axes[0].set_xlabel(label('剩余放电时间 (min)', 'Remaining Discharge Time (min)'))
    axes[0].set_ylabel(label('频数', 'Frequency'))
    axes[0].set_title(label('(a) Monte Carlo模拟分布', '(a) MC Simulation Distribution'))
    axes[0].legend()
    
    axes[1].plot(mc_results, color='steelblue', alpha=0.5, linewidth=0.5)
    axes[1].axhline(mc_mean, color='red', linewidth=2)
    axes[1].axhline(mc_ci[0], color='orange', linestyle='--')
    axes[1].axhline(mc_ci[1], color='orange', linestyle='--')
    axes[1].set_xlabel(label('模拟序号', 'Simulation Index'))
    axes[1].set_ylabel(label('剩余放电时间 (min)', 'Remaining Discharge Time (min)'))
    axes[1].set_title(label('(b) Monte Carlo模拟轨迹', '(b) MC Simulation Trace'))
    
    plt.suptitle(label('图4  Monte Carlo不确定性分析结果',
                       'Fig.3 Monte Carlo Uncertainty Analysis'), fontsize=13)
    plt.tight_layout()
    plt.savefig('fig3_monte_carlo.png', dpi=150)
    plt.close()
    
    return {
        'T_total_d3': T_total_d3_est,
        't_rem_d3': T_total_d3_est - t_d3.max(),
        'scale_factor': scale_factor,
        'a_new': a_new, 'b_new': b_new, 'r2_new': r2,
        'mc_mean': mc_mean, 'mc_std': mc_std, 'mc_ci': mc_ci
    }

# ==================== 问题2: 多电流RDT模型 ====================
def solve_problem2(current_data):
    print("\n" + "=" * 60)
    print("问题2: 多电流RDT预测模型")
    print("=" * 60)
    
    results = {}
    currents = sorted(current_data.keys())
    
    for I in currents:
        d = current_data[I]
        t = d['t']
        V = d['V']
        T_total = t.max()
        t_rem = T_total - t
        
        popt, _ = curve_fit(quadratic_rem, V, t_rem, maxfev=50000)
        a, b = popt
        
        t_pred = quadratic_rem(V, a, b)
        
        r2 = r2_score(t_rem, t_pred)
        rmse = np.sqrt(mean_squared_error(t_rem, t_pred))
        mre = np.mean(np.abs((t_rem - t_pred) / np.where(t_rem > 0, t_rem, 1))) * 100
        
        t_rem_10V = quadratic_rem(10.0, a, b)
        
        results[I] = {
            'a': a, 'b': b, 'r2': r2, 'rmse': rmse, 'mre': mre,
            'T_total': T_total, 't_rem_10V': t_rem_10V,
            'V': V, 't': t, 't_rem': t_rem, 't_pred': t_pred
        }
        
        print(f"  {I:3d}A: a={a:8.2f}, b={b:7.2f}, R^2={r2:.5f}, RMSE={rmse:.2f}, MRE={mre:.2f}%, T={T_total:.0f}, t@10V={t_rem_10V:.2f}")
    
    # ========== 图2: 不同恒定电流下的放电曲线对比 ==========
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(currents)))
    for I, color in zip(currents, colors):
        d = current_data[I]
        ax.plot(d['t'], d['V'], color=color, label=f'{I}A', linewidth=1.2)
    ax.axhline(y=9.0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel(label('放电时间 (min)', 'Discharge Time (min)'), fontsize=12)
    ax.set_ylabel(label('端电压 (V)', 'Terminal Voltage (V)'), fontsize=12)
    ax.set_title(label('图2  不同恒定电流下的放电曲线对比',
                       'Fig.4 Discharge Curves at Different Currents'), fontsize=13)
    ax.legend(fontsize=9, ncol=3)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('fig4_multi_current.png', dpi=150)
    plt.close()
    
    # ========== 图5: 各电流下二次RDT模型拟合效果 ==========
    fig, axes = plt.subplots(3, 3, figsize=(14, 12))
    for idx, I in enumerate(currents):
        ax = axes[idx // 3][idx % 3]
        r = results[I]
        ax.plot(r['V'], r['t_rem'], 'b.', markersize=1, alpha=0.5,
                label=label('实际值', 'Actual'))
        V_smooth = np.linspace(9.0, r['V'].max(), 200)
        t_smooth = quadratic_rem(V_smooth, r['a'], r['b'])
        ax.plot(V_smooth, t_smooth, 'r-', linewidth=2,
                label=label('拟合曲线', 'Fitted'))
        ax.set_title(f'{I}A (R^2={r["r2"]:.5f})', fontsize=11)
        ax.set_xlabel(label('电压 (V)', 'Voltage (V)'))
        ax.set_ylabel(label('剩余时间 (min)', 'Remaining Time (min)'))
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.suptitle(label('图5  各电流下二次RDT模型拟合效果',
                       'Fig.5 Quadratic RDT Model Fitting at Each Current'), fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig('fig5_fitting.png', dpi=150)
    plt.close()
    
    # ========== Peukert效应验证 ==========
    log_I = np.log(np.array(currents))
    log_T = np.log(np.array([results[I]['T_total'] for I in currents]))
    slope, intercept = np.polyfit(log_I, log_T, 1)
    peukert_n = -slope
    r2_peukert = r2_score(log_T, slope * log_I + intercept)
    
    a_values = np.array([results[I]['a'] for I in currents])
    b_values = np.array([results[I]['b'] for I in currents])
    
    slope_a, intercept_a = np.polyfit(log_I, a_values, 1)
    r2_a = r2_score(a_values, slope_a * log_I + intercept_a)
    
    slope_b, intercept_b = np.polyfit(log_I, b_values, 1)
    r2_b = r2_score(b_values, slope_b * log_I + intercept_b)
    
    print(f"\nPeukert效应:")
    print(f"  Peukert指数 n = {peukert_n:.4f}")
    print(f"  R^2 = {r2_peukert:.4f}")
    print(f"  ln(C) = {intercept:.4f}")
    print(f"\n参数-电流关系:")
    print(f"  a(I) = {slope_a:.2f} * ln(I) + {intercept_a:.2f}, R^2 = {r2_a:.4f}")
    print(f"  b(I) = {slope_b:.2f} * ln(I) + {intercept_b:.2f}, R^2 = {r2_b:.4f}")
    
    # ========== 图6: Peukert效应验证与参数规律分析 ==========
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].scatter(log_I, log_T, color='blue', s=50, zorder=5)
    I_line = np.linspace(log_I.min() - 0.1, log_I.max() + 0.1, 100)
    axes[0].plot(I_line, slope * I_line + intercept, 'r-', linewidth=2,
                 label=label(
                     f'ln(T) = {slope:.4f}*ln(I) + {intercept:.4f}\nn = {peukert_n:.4f}, R^2 = {r2_peukert:.4f}',
                     f'ln(T) = {slope:.4f}*ln(I) + {intercept:.4f}\nn = {peukert_n:.4f}, R^2 = {r2_peukert:.4f}'))
    axes[0].set_xlabel('ln(I)', fontsize=12)
    axes[0].set_ylabel('ln(T)', fontsize=12)
    axes[0].set_title(label('(a) Peukert关系', '(a) Peukert Relationship'), fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].scatter(log_I, a_values, color='blue', s=50, zorder=5)
    axes[1].plot(I_line, slope_a * I_line + intercept_a, 'r-', linewidth=2,
                 label=label(
                     f'a = {slope_a:.2f}*ln(I) + {intercept_a:.2f}\nR^2 = {r2_a:.4f}',
                     f'a = {slope_a:.2f}*ln(I) + {intercept_a:.2f}\nR^2 = {r2_a:.4f}'))
    axes[1].set_xlabel('ln(I)', fontsize=12)
    axes[1].set_ylabel(label('参数 a', 'Parameter a'), fontsize=12)
    axes[1].set_title(label('(b) 参数a与ln(I)关系', '(b) Parameter a vs ln(I)'), fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(label('图6  Peukert效应验证与参数规律分析',
                       'Fig.6 Peukert Effect Verification & Parameter Analysis'), fontsize=13)
    plt.tight_layout()
    plt.savefig('fig6_peukert.png', dpi=150)
    plt.close()
    
    # ========== 残差分析(30A) → 图7 ==========
    r30 = results[30]
    residuals = r30['t_rem'] - r30['t_pred']
    abs_rel_err = np.abs(residuals / np.where(r30['t_rem'] > 0, r30['t_rem'], 1))
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0][0].scatter(r30['V'], residuals, s=3, alpha=0.5)
    axes[0][0].axhline(0, color='red', linewidth=1)
    axes[0][0].set_xlabel(label('电压 (V)', 'Voltage (V)'))
    axes[0][0].set_ylabel(label('残差 (min)', 'Residual (min)'))
    axes[0][0].set_title(label('(a) 残差 vs 电压', '(a) Residual vs Voltage'))
    
    axes[0][1].hist(residuals, bins=50, color='steelblue', edgecolor='white')
    axes[0][1].set_xlabel(label('残差 (min)', 'Residual (min)'))
    axes[0][1].set_ylabel(label('频数', 'Frequency'))
    axes[0][1].set_title(label('(b) 残差直方图', '(b) Residual Histogram'))
    
    from scipy import stats
    sorted_residuals = np.sort(residuals)
    theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(sorted_residuals)))
    axes[1][0].scatter(theoretical_quantiles, sorted_residuals, s=3, alpha=0.5)
    axes[1][0].plot(theoretical_quantiles,
                    theoretical_quantiles * np.std(residuals) + np.mean(residuals), 'r-')
    axes[1][0].set_xlabel(label('理论分位数', 'Theoretical Quantiles'))
    axes[1][0].set_ylabel(label('样本分位数', 'Sample Quantiles'))
    axes[1][0].set_title(label('(c) Q-Q图', '(c) Q-Q Plot'))
    
    axes[1][1].scatter(r30['V'], abs_rel_err * 100, s=3, alpha=0.5)
    axes[1][1].set_xlabel(label('电压 (V)', 'Voltage (V)'))
    axes[1][1].set_ylabel(label('绝对相对误差 (%)', 'Absolute Relative Error (%)'))
    axes[1][1].set_title(label('(d) 绝对相对误差分布', '(d) Absolute Relative Error'))
    
    plt.suptitle(label('图7  残差分析诊断图（30A电流）',
                       'Fig.7 Residual Analysis (30A Current)'), fontsize=13)
    plt.tight_layout()
    plt.savefig('fig7_residuals.png', dpi=150)
    plt.close()
    
    return {
        'results': results, 'currents': currents,
        'peukert_n': peukert_n, 'r2_peukert': r2_peukert,
        'slope_a': slope_a, 'intercept_a': intercept_a, 'r2_a': r2_a,
        'slope_b': slope_b, 'intercept_b': intercept_b, 'r2_b': r2_b,
        'a_values': a_values, 'b_values': b_values,
        'log_I': log_I, 'log_T': log_T
    }

# ==================== 问题3: 通用模型与45A预测 ====================
def solve_problem3(p2_results):
    print("\n" + "=" * 60)
    print("问题3: 通用模型与45A预测")
    print("=" * 60)
    
    results = p2_results['results']
    currents = p2_results['currents']
    slope_a = p2_results['slope_a']
    intercept_a = p2_results['intercept_a']
    slope_b = p2_results['slope_b']
    intercept_b = p2_results['intercept_b']
    
    mre_general = []
    mre_individual = []
    
    for I in currents:
        r = results[I]
        a_g, b_g = get_general_params(I)
        t_pred_g = quadratic_rem(r['V'], a_g, b_g)
        mre_g = np.mean(np.abs((r['t_rem'] - t_pred_g) / np.where(r['t_rem'] > 0, r['t_rem'], 1))) * 100
        mre_general.append(mre_g)
        mre_individual.append(r['mre'])
        
        r2_g = r2_score(r['t_rem'], t_pred_g)
        T_total_g = quadratic_rem(r['V'].max(), a_g, b_g)
        
        print(f"  {I:3d}A: Individual MRE={r['mre']:.2f}%, General MRE={mre_g:.2f}%, "
              f"T_individual={r['T_total']:.0f}, T_general={T_total_g:.1f}")
    
    I_45 = 45
    a_45, b_45 = get_general_params(I_45)
    V_init = 10.598
    T_total_45 = quadratic_rem(V_init, a_45, b_45)
    t_rem_10V_45 = quadratic_rem(10.0, a_45, b_45)
    
    print(f"\n45A预测结果:")
    print(f"  a(45) = {a_45:.2f}, b(45) = {b_45:.2f}")
    print(f"  总放电时间: {T_total_45:.2f} min")
    print(f"  10V处剩余时间: {t_rem_10V_45:.2f} min")
    
    ts_45 = np.linspace(0, T_total_45, 500)
    V_45 = []
    for t in ts_45:
        t_rem_t = T_total_45 - t
        if t_rem_t < 0:
            V_45.append(9.0)
            continue
        disc = b_45**2 + 4 * a_45 * t_rem_t
        if disc < 0:
            V_45.append(9.0)
        else:
            x = (-b_45 + np.sqrt(disc)) / (2 * a_45)
            V_45.append(x + 9)
    V_45 = np.array(V_45)
    
    # ========== 图8: 单独拟合与通用模型MRE对比 ==========
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(currents))
    width = 0.35
    ax.bar(x - width/2, mre_individual, width,
           label=label('单独拟合', 'Individual Fitting'), color='steelblue')
    ax.bar(x + width/2, mre_general, width,
           label=label('通用模型', 'General Model'), color='coral')
    ax.set_xlabel(label('电流 (A)', 'Current (A)'), fontsize=12)
    ax.set_ylabel('MRE (%)', fontsize=12)
    ax.set_title(label('图8  单独拟合与通用模型MRE对比',
                       'Fig.8 Individual vs General Model MRE Comparison'), fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{I}A' for I in currents])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('fig8_mre_comparison.png', dpi=150)
    plt.close()
    
    # ========== 图9: 45A电流放电曲线预测 ==========
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(ts_45, V_45, 'b-', linewidth=2,
            label=label('45A预测放电曲线', '45A Predicted Curve'))
    ax.axhline(y=9.0, color='gray', linestyle='--', alpha=0.5,
               label=label('截止电压 (9V)', 'Cutoff Voltage (9V)'))
    ax.axhline(y=10.0, color='green', linestyle=':', alpha=0.5,
               label=label('查询电压 (10V)', 'Query Voltage (10V)'))
    
    ax.annotate(label(f'总放电时间 = {T_total_45:.1f} min',
                      f'T_total = {T_total_45:.1f} min'),
                xy=(T_total_45, 9.0), xytext=(T_total_45 - 300, 9.3),
                arrowprops=dict(arrowstyle='->', color='red'), fontsize=10, color='red')
    ax.annotate(label(f'10V处剩余时间 = {t_rem_10V_45:.1f} min',
                      f't_rem@10V = {t_rem_10V_45:.1f} min'),
                xy=(T_total_45 - t_rem_10V_45, 10.0),
                xytext=(T_total_45 - t_rem_10V_45 + 100, 10.2),
                arrowprops=dict(arrowstyle='->', color='green'), fontsize=10, color='green')
    
    ax.set_xlabel(label('放电时间 (min)', 'Discharge Time (min)'), fontsize=12)
    ax.set_ylabel(label('端电压 (V)', 'Terminal Voltage (V)'), fontsize=12)
    ax.set_title(label(
        f'图9  45A电流放电曲线预测（总放电时间={T_total_45:.0f} min）',
        f'Fig.9 Predicted 45A Discharge Curve (T={T_total_45:.0f} min)'), fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('fig9_45A_curve.png', dpi=150)
    plt.close()
    
    return {
        'a_45': a_45, 'b_45': b_45,
        'T_total_45': T_total_45,
        't_rem_10V_45': t_rem_10V_45,
        'mre_general': mre_general,
        'mre_individual': mre_individual,
        'ts_45': ts_45, 'V_45': V_45
    }

# ==================== 灵敏度分析 ====================
def solve_sensitivity(current_data, p2_results):
    print("\n" + "=" * 60)
    print("灵敏度与鲁棒性分析")
    print("=" * 60)
    
    results = p2_results['results']
    currents = p2_results['currents']
    
    noise_levels = [0.005, 0.010]
    sensitivity = {}
    
    for noise_std in noise_levels:
        errors = []
        for I in currents:
            r = results[I]
            t_nominal = quadratic_rem(10.0, r['a'], r['b'])
            t_perturbed = quadratic_rem(10.0 + noise_std, r['a'], r['b'])
            t_perturbed_neg = quadratic_rem(10.0 - noise_std, r['a'], r['b'])
            err_max = max(abs(t_perturbed - t_nominal), abs(t_perturbed_neg - t_nominal))
            rel_err = err_max / t_nominal * 100 if t_nominal > 0 else 0
            errors.append(rel_err)
        
        sensitivity[noise_std] = errors
        print(f"  ±{noise_std*1000:.0f}mV: max relative error = {max(errors):.2f}%")
    
    model_comparison = {}
    I_test = 30
    d = current_data[I_test]
    t = d['t']
    V = d['V']
    T_total = t.max()
    t_rem = T_total - t
    
    n = len(V)
    idx_train = np.sort(np.random.choice(n, int(n * 0.8), replace=False))
    idx_test = np.setdiff1d(np.arange(n), idx_train)
    
    V_train, V_test = V[idx_train], V[idx_test]
    t_train, t_test = t_rem[idx_train], t_rem[idx_test]
    
    models = {}
    
    popt_q, _ = curve_fit(quadratic_rem, V_train, t_train, maxfev=50000)
    pred_q = quadratic_rem(V_test, *popt_q)
    rmse_q = np.sqrt(mean_squared_error(t_test, pred_q))
    models['Quadratic (2 params)'] = rmse_q
    
    for deg in [3, 4, 5, 6, 7]:
        coeffs = np.polyfit(V_train, t_train, deg)
        pred_p = np.polyval(coeffs, V_test)
        rmse_p = np.sqrt(mean_squared_error(t_test, pred_p))
        models[f'Poly-{deg} ({deg+1} params)'] = rmse_p
    
    def single_exp_model(V, a, b, c):
        return a * np.exp(b * V) + c
    try:
        popt_e, _ = curve_fit(single_exp_model, V_train, t_train, p0=[1, 1, 0], maxfev=50000)
        pred_e = single_exp_model(V_test, *popt_e)
        rmse_e = np.sqrt(mean_squared_error(t_test, pred_e))
        models['Single Exp (3 params)'] = rmse_e
    except:
        models['Single Exp (3 params)'] = np.nan
    
    def double_exp_model(V, a, b, c, d):
        return a * np.exp(b * V) + c * np.exp(d * V)
    try:
        popt_de, _ = curve_fit(double_exp_model, V_train, t_train, p0=[1, 0.1, 1, 0.01], maxfev=50000)
        pred_de = double_exp_model(V_test, *popt_de)
        rmse_de = np.sqrt(mean_squared_error(t_test, pred_de))
        models['Double Exp (4 params)'] = rmse_de
    except:
        models['Double Exp (4 params)'] = np.nan
    
    for name, rmse in models.items():
        print(f"  {name}: RMSE = {rmse:.2f} min")
    
    # ========== 图10-11: 灵敏度分析与模型对比 ==========
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    x = np.arange(len(currents))
    axes[0].bar(x - 0.15, sensitivity[0.005], 0.3, label='±5mV', color='steelblue')
    axes[0].bar(x + 0.15, sensitivity[0.010], 0.3, label='±10mV', color='coral')
    axes[0].set_xlabel(label('电流 (A)', 'Current (A)'))
    axes[0].set_ylabel(label('相对误差 (%)', 'Relative Error (%)'))
    axes[0].set_title(label('(a) 10V处电压噪声灵敏度',
                            '(a) Voltage Noise Sensitivity at 10V'))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f'{I}A' for I in currents])
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    
    names = list(models.keys())
    rmses = list(models.values())
    colors = ['steelblue'] * len(names)
    colors[0] = 'red'
    axes[1].barh(names, rmses, color=colors, alpha=0.8)
    axes[1].set_xlabel('RMSE (min)')
    axes[1].set_title(label('(b) 模型对比（30A，80/20分割）',
                            '(b) Model Comparison (30A, 80/20 split)'))
    axes[1].grid(True, alpha=0.3, axis='x')
    
    plt.suptitle(label('图10  灵敏度分析与模型对比',
                       'Fig.10 Sensitivity & Model Comparison'), fontsize=13)
    plt.tight_layout()
    plt.savefig('fig10_sensitivity.png', dpi=150)
    plt.close()
    
    return sensitivity, models

# ==================== 主函数 ====================
if __name__ == '__main__':
    np.random.seed(42)
    
    print("加载数据...")
    decay_data = load_decay_data()
    current_data = load_current_data()
    
    p1 = solve_problem1(decay_data)
    p2 = solve_problem2(current_data)
    p3 = solve_problem3(p2)
    sensitivity, model_comp = solve_sensitivity(current_data, p2)
    
    print("\n" + "=" * 60)
    print("结果汇总")
    print("=" * 60)
    print(f"问题1 - 衰减状态3剩余放电时间: {p1['t_rem_d3']:.2f} min")
    print(f"        95%置信区间: [{p1['mc_ci'][0]:.2f}, {p1['mc_ci'][1]:.2f}] min")
    print(f"问题2 - Peukert指数: {p2['peukert_n']:.4f}")
    print(f"        参数a-lnI关系: R^2 = {p2['r2_a']:.4f}")
    print(f"问题3 - 45A总放电时间: {p3['T_total_45']:.2f} min")
    print(f"        45A 10V处剩余时间: {p3['t_rem_10V_45']:.2f} min")
    print(f"\n所有图表已生成。")
