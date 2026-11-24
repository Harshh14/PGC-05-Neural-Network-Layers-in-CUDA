#!/usr/bin/env python3
"""
Performance Visualization Script for Experiment 5: Neural Network Layers in CUDA
Generates high-resolution comparative benchmark charts across CPU, GPU Kernel-only,
and GPU End-to-end execution.
"""

import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Use temporary directory for matplotlib cache if default is not writable
os.environ['MPLCONFIGDIR'] = os.path.join(os.path.expanduser('~'), 'AppData', 'Local', 'Temp')

# Styling configuration
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

# Target output directory
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
results_dir = os.path.join(base_dir, 'results')
os.makedirs(results_dir, exist_ok=True)

# Experimental Benchmark Data
configs = ['RTX 5060 Ti\n(Observed Run)', 'RTX 4500 Ada\n(Reference Manual)']
cpu_times = [0.940300, 0.526860]
gpu_e2e_times = [0.123470, 0.066010]
gpu_kernel_times = [0.032126, 0.026517]

kernel_speedups = [29.268763, 19.868913]
e2e_speedups = [7.615615, 7.981518]

# -------------------------------------------------------------
# Chart 1: Execution Time Comparison (Bar Chart)
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
x = np.arange(len(configs))
width = 0.25

rects1 = ax.bar(x - width, cpu_times, width, label='CPU Average Time', color='#e74c3c', edgecolor='#c0392b', alpha=0.9)
rects2 = ax.bar(x, gpu_e2e_times, width, label='GPU End-to-End Time', color='#f39c12', edgecolor='#d68910', alpha=0.9)
rects3 = ax.bar(x + width, gpu_kernel_times, width, label='GPU Kernel-Only Time', color='#2ecc71', edgecolor='#27ae60', alpha=0.9)

ax.set_ylabel('Execution Time (milliseconds, ms)', fontsize=12, fontweight='bold', labelpad=10)
ax.set_title('CPU vs GPU Forward Pass Execution Time Comparison\n(Batch=256, Input=128, Hidden=64, Output=10)', fontsize=13, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(configs, fontsize=11, fontweight='bold')
ax.legend(frameon=True, facecolor='white', framealpha=0.95, fontsize=10.5)
ax.grid(axis='y', linestyle='--', alpha=0.7)

for rect in rects1:
    h = rect.get_height()
    ax.annotate(f'{h:.4f} ms', xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 4), textcoords='offset points', ha='center', va='bottom', fontsize=9.5, fontweight='bold')
for rect in rects2:
    h = rect.get_height()
    ax.annotate(f'{h:.4f} ms', xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 4), textcoords='offset points', ha='center', va='bottom', fontsize=9.5, fontweight='bold')
for rect in rects3:
    h = rect.get_height()
    ax.annotate(f'{h:.4f} ms', xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 4), textcoords='offset points', ha='center', va='bottom', fontsize=9.5, fontweight='bold')

ax.set_ylim(0, 1.15)
plt.tight_layout()
fig.savefig(os.path.join(results_dir, 'execution_time_comparison.png'), dpi=300)
plt.close(fig)

# -------------------------------------------------------------
# Chart 2: Speedup Comparison
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=300)
x = np.arange(len(configs))
width = 0.32

rects1 = ax.bar(x - width/2, kernel_speedups, width, label='Kernel-Only Speedup', color='#3498db', edgecolor='#2980b9', alpha=0.9)
rects2 = ax.bar(x + width/2, e2e_speedups, width, label='End-to-End Speedup', color='#9b59b6', edgecolor='#8e44ad', alpha=0.9)

ax.set_ylabel('Speedup Factor vs Sequential CPU (x)', fontsize=12, fontweight='bold', labelpad=10)
ax.set_title('CUDA Acceleration Speedup Factors\n(Kernel-Only Compute vs End-to-End Pipeline)', fontsize=13, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(configs, fontsize=11, fontweight='bold')
ax.legend(frameon=True, facecolor='white', framealpha=0.95, fontsize=10.5)
ax.grid(axis='y', linestyle='--', alpha=0.7)

for rect in rects1:
    h = rect.get_height()
    ax.annotate(f'{h:.2f}x', xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 4), textcoords='offset points', ha='center', va='bottom', fontsize=10, fontweight='bold', color='#1f618d')
for rect in rects2:
    h = rect.get_height()
    ax.annotate(f'{h:.2f}x', xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 4), textcoords='offset points', ha='center', va='bottom', fontsize=10, fontweight='bold', color='#6c3483')

ax.set_ylim(0, 35)
plt.tight_layout()
fig.savefig(os.path.join(results_dir, 'speedup_comparison.png'), dpi=300)
plt.close(fig)

# -------------------------------------------------------------
# Chart 3: Latency & Transfer Overhead Breakdown
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=300)
kernel_parts = np.array(gpu_kernel_times)
overhead_parts = np.array(gpu_e2e_times) - np.array(gpu_kernel_times)

p1 = ax.bar(configs, kernel_parts, width=0.45, label='Pure Kernel Compute (GPU)', color='#2ecc71', edgecolor='#27ae60', alpha=0.9)
p2 = ax.bar(configs, overhead_parts, width=0.45, bottom=kernel_parts, label='PCIe Transfer (H2D + D2H) & Launch Overhead', color='#e67e22', edgecolor='#d35400', alpha=0.9)

ax.set_ylabel('Total GPU Execution Time (ms)', fontsize=12, fontweight='bold', labelpad=10)
ax.set_title('GPU Execution Time Breakdown: Compute vs PCIe Memory Transfer', fontsize=13, fontweight='bold', pad=15)
ax.legend(frameon=True, facecolor='white', framealpha=0.95, fontsize=10.5)
ax.grid(axis='y', linestyle='--', alpha=0.7)

for i in range(len(configs)):
    tot = gpu_e2e_times[i]
    k_pct = (kernel_parts[i] / tot) * 100
    o_pct = (overhead_parts[i] / tot) * 100
    ax.text(i, kernel_parts[i] / 2, f'{kernel_parts[i]:.4f} ms\n({k_pct:.1f}%)', ha='center', va='center', color='white', fontweight='bold', fontsize=9.5)
    ax.text(i, kernel_parts[i] + overhead_parts[i] / 2, f'{overhead_parts[i]:.4f} ms\n({o_pct:.1f}%)', ha='center', va='center', color='white', fontweight='bold', fontsize=9.5)
    ax.text(i, tot + 0.005, f'Total: {tot:.4f} ms', ha='center', va='bottom', fontweight='bold', fontsize=10)

ax.set_ylim(0, 0.16)
plt.tight_layout()
fig.savefig(os.path.join(results_dir, 'latency_breakdown.png'), dpi=300)
plt.close(fig)

# -------------------------------------------------------------
# Chart 4: Multi-Panel Combined Analysis Dashboard
# -------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

ax1 = axes[0]
bars_cpu = ax1.bar([0, 1.2], cpu_times, width=0.25, color='#e74c3c', label='CPU Baseline')
bars_e2e = ax1.bar([0.28, 1.48], gpu_e2e_times, width=0.25, color='#f39c12', label='GPU End-to-End')
bars_kern = ax1.bar([0.56, 1.76], gpu_kernel_times, width=0.25, color='#2ecc71', label='GPU Kernel-Only')

ax1.set_xticks([0.28, 1.48])
ax1.set_xticklabels(['RTX 5060 Ti\n(Observed)', 'RTX 4500 Ada\n(Reference)'], fontsize=11, fontweight='bold')
ax1.set_ylabel('Execution Time (ms)', fontsize=11, fontweight='bold')
ax1.set_title('Execution Latency Comparison (ms)', fontsize=12, fontweight='bold')
ax1.legend(frameon=True, fontsize=10)
ax1.grid(axis='y', linestyle='--', alpha=0.6)

for b in bars_cpu:
    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.015, f'{b.get_height():.3f}ms', ha='center', fontsize=9, fontweight='bold')
for b in bars_e2e:
    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.015, f'{b.get_height():.3f}ms', ha='center', fontsize=9, fontweight='bold')
for b in bars_kern:
    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.015, f'{b.get_height():.3f}ms', ha='center', fontsize=9, fontweight='bold')
ax1.set_ylim(0, 1.1)

ax2 = axes[1]
bars_sp_k = ax2.bar([0, 1], kernel_speedups, width=0.35, color='#3498db', label='Kernel-Only Speedup')
bars_sp_e = ax2.bar([0.4, 1.4], e2e_speedups, width=0.35, color='#9b59b6', label='End-to-End Speedup')
ax2.set_xticks([0.2, 1.2])
ax2.set_xticklabels(['RTX 5060 Ti\n(Observed)', 'RTX 4500 Ada\n(Reference)'], fontsize=11, fontweight='bold')
ax2.set_ylabel('Speedup Factor vs CPU (x)', fontsize=11, fontweight='bold')
ax2.set_title('CUDA Acceleration Factor (Speedup)', fontsize=12, fontweight='bold')
ax2.legend(frameon=True, fontsize=10)
ax2.grid(axis='y', linestyle='--', alpha=0.6)

for b in bars_sp_k:
    ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f'{b.get_height():.2f}x', ha='center', fontsize=9.5, fontweight='bold', color='#1f618d')
for b in bars_sp_e:
    ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f'{b.get_height():.2f}x', ha='center', fontsize=9.5, fontweight='bold', color='#6c3483')
ax2.set_ylim(0, 35)

plt.suptitle('Experiment 5: CUDA Neural Network Forward Pass Benchmark Summary', fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()
fig.savefig(os.path.join(results_dir, 'cuda_performance_analysis.png'), dpi=300)
plt.close(fig)

print('All charts regenerated successfully!')
