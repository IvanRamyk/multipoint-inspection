# Cross-cell tables, 2026-12-realistic-noise

Generated 2026-12-03T19:53:47Z by scripts/analysis/realnoise_summary.py.
results/ is gitignored, so this file is the committed record of the numbers.

## 100-episode grid

| model | filter | arm | n | capture | per-seed | retention | timeout | crash | min_dist (misses) | action_change |
|---|---|---|---|---|---|---|---|---|---|---|
| `clean` | kf | dreamer | 1 | **97.0%** | 97% | 0.99 | 0% | 3% | 21.22 m | 0.736 |
| `clean` | kf | ppo | 1 | **100.0%** | 100% | 1.00 | 0% | 0% | nan m | 0.043 |
| `clean` | kf | lstm | 1 | **98.0%** | 98% | 1.04 | 2% | 0% | 1.94 m | 0.062 |
| `clean` | kf | scripted | 1 | **100.0%** | 100% | 1.00 | 0% | 0% | nan m | 0.011 |
| `clean` | raw | dreamer | 1 | **98.0%** | 98% | 1.00 | 0% | 2% | 30.43 m | 0.739 |
| `clean` | raw | ppo | 2 | **100.0%** | 100%/100% | 1.00 | 0% | 0% | nan m | 0.066 |
| `clean` | raw | lstm | 2 | **94.5%** | 97%/92% | 1.00 | 6% | 0% | 1.52 m | 0.060 |
| `clean` | raw | scripted | 1 | **100.0%** | 100% | 1.00 | 0% | 0% | nan m | 0.010 |
| `vision` | kf | dreamer | 1 | **97.0%** | 97% | 0.99 | 0% | 3% | 23.03 m | 0.725 |
| `vision` | kf | ppo | 2 | **100.0%** | 100%/100% | 1.00 | 0% | 0% | nan m | 0.068 |
| `vision` | kf | lstm | 2 | **94.5%** | 97%/92% | 1.00 | 6% | 0% | 1.53 m | 0.059 |
| `vision` | kf | scripted | 1 | **100.0%** | 100% | 1.00 | 0% | 0% | nan m | 0.015 |
| `vision` | raw | dreamer | 1 | **97.0%** | 97% | 0.99 | 1% | 2% | 16.87 m | 0.738 |
| `vision` | raw | ppo | 2 | **100.0%** | 100%/100% | 1.00 | 0% | 0% | nan m | 0.106 |
| `vision` | raw | lstm | 2 | **93.0%** | 95%/91% | 0.98 | 6% | 0% | 2.91 m | 0.068 |
| `vision` | raw | scripted | 1 | **100.0%** | 100% | 1.00 | 0% | 0% | nan m | 0.028 |
| `vision_v` | kf | dreamer | 1 | **96.0%** | 96% | 0.98 | 2% | 2% | 7.86 m | 0.725 |
| `vision_v` | kf | ppo | 2 | **100.0%** | 100%/100% | 1.00 | 0% | 0% | nan m | 0.283 |
| `vision_v` | kf | lstm | 2 | **95.0%** | 96%/94% | 1.01 | 5% | 0% | 1.45 m | 0.208 |
| `vision_v` | kf | scripted | 1 | **100.0%** | 100% | 1.00 | 0% | 0% | nan m | 0.117 |
| `vision_v` | raw | dreamer | 1 | **93.0%** | 93% | 0.95 | 4% | 3% | 23.06 m | 0.808 |
| `vision_v` | raw | ppo | 2 | **100.0%** | 100%/100% | 1.00 | 0% | 0% | nan m | 0.563 |
| `vision_v` | raw | lstm | 2 | **90.0%** | 95%/85% | 0.95 | 10% | 0% | 10.24 m | 0.429 |
| `vision_v` | raw | scripted | 1 | **92.0%** | 92% | 0.92 | 8% | 0% | 32.99 m | 0.289 |
| `vision_good` | raw | dreamer | 1 | **94.0%** | 94% | 0.96 | 1% | 5% | 20.42 m | 0.725 |
| `vision_good` | raw | ppo | 2 | **100.0%** | 100%/100% | 1.00 | 0% | 0% | nan m | 0.073 |
| `vision_good` | raw | lstm | 2 | **94.0%** | 97%/91% | 0.99 | 6% | 0% | 1.59 m | 0.061 |
| `vision_good` | raw | scripted | 1 | **100.0%** | 100% | 1.00 | 0% | 0% | nan m | 0.022 |
| `radar` | kf | dreamer | 1 | **94.0%** | 94% | 0.96 | 0% | 6% | 21.44 m | 0.736 |
| `radar` | kf | ppo | 2 | **100.0%** | 100%/100% | 1.00 | 0% | 0% | nan m | 0.075 |
| `radar` | kf | lstm | 2 | **94.5%** | 96%/93% | 1.00 | 5% | 0% | 3.47 m | 0.063 |
| `radar` | kf | scripted | 1 | **100.0%** | 100% | 1.00 | 0% | 0% | nan m | 0.030 |
| `radar` | raw | dreamer | 1 | **96.0%** | 96% | 0.98 | 1% | 3% | 17.61 m | 0.730 |
| `radar` | raw | ppo | 2 | **100.0%** | 100%/100% | 1.00 | 0% | 0% | nan m | 0.176 |
| `radar` | raw | lstm | 2 | **94.0%** | 98%/90% | 0.99 | 6% | 0% | 1.65 m | 0.068 |
| `radar` | raw | scripted | 1 | **100.0%** | 100% | 1.00 | 0% | 0% | nan m | 0.131 |
| `iso` | raw | dreamer | 1 | **98.0%** | 98% | 1.00 | 0% | 2% | 40.84 m | 0.726 |
| `iso` | raw | ppo | 1 | **100.0%** | 100% | 1.00 | 0% | 0% | nan m | 0.090 |
| `iso` | raw | lstm | 1 | **97.0%** | 97% | 1.03 | 3% | 0% | 1.70 m | 0.067 |
| `iso` | raw | scripted | 1 | **100.0%** | 100% | 1.00 | 0% | 0% | nan m | 0.068 |
| `const8` | kf | dreamer | 1 | **92.0%** | 92% | 0.94 | 0% | 8% | 11.94 m | 0.702 |
| `const8` | kf | ppo | 1 | **99.0%** | 99% | 0.99 | 0% | 1% | 17.54 m | 0.188 |
| `const8` | kf | lstm | 1 | **90.0%** | 90% | 0.95 | 7% | 3% | 4.76 m | 0.137 |
| `const8` | kf | scripted | 1 | **93.0%** | 93% | 0.93 | 3% | 4% | 17.23 m | 0.112 |
| `const8` | raw | dreamer | 1 | **60.0%** | 60% | 0.61 | 37% | 3% | 2.69 m | 0.780 |
| `const8` | raw | ppo | 2 | **15.5%** | 24%/7% | 0.15 | 84% | 0% | 2.11 m | 1.663 |
| `const8` | raw | lstm | 2 | **91.0%** | 99%/83% | 0.96 | 9% | 0% | 1.52 m | 0.610 |
| `const8` | raw | scripted | 1 | **2.0%** | 2% | 0.02 | 98% | 0% | 4.80 m | 0.813 |
| `const1_2` | kf | dreamer | 1 | **95.0%** | 95% | 0.97 | 2% | 3% | 20.05 m | 0.723 |
| `vision_x64` | kf | dreamer | 1 | **17.0%** | 17% | 0.17 | 17% | 66% | 29.67 m | 0.464 |
| `vision_x8` | kf | dreamer | 1 | **88.0%** | 88% | 0.90 | 5% | 7% | 20.87 m | 0.679 |
| `const1_2` | kf | ppo | 1 | **100.0%** | 100% | 1.00 | 0% | 0% | nan m | 0.085 |
| `vision_x64` | kf | ppo | 1 | **14.0%** | 14% | 0.14 | 4% | 82% | 30.99 m | 0.144 |
| `vision_x8` | kf | ppo | 2 | **89.5%** | 90%/89% | 0.90 | 2% | 8% | 35.55 m | 0.084 |
| `const1_2` | kf | lstm | 1 | **98.0%** | 98% | 1.04 | 2% | 0% | 1.77 m | 0.079 |
| `vision_x64` | kf | lstm | 1 | **17.0%** | 17% | 0.18 | 13% | 70% | 28.39 m | 0.054 |
| `vision_x8` | kf | lstm | 2 | **84.5%** | 87%/82% | 0.89 | 7% | 8% | 21.96 m | 0.059 |
| `const1_2` | kf | scripted | 1 | **100.0%** | 100% | 1.00 | 0% | 0% | nan m | 0.061 |
| `vision_x64` | kf | scripted | 1 | **11.0%** | 11% | 0.11 | 4% | 85% | 28.34 m | 0.061 |
| `vision_x8` | kf | scripted | 1 | **84.0%** | 84% | 0.84 | 2% | 14% | 32.12 m | 0.034 |
| `const1_2` | raw | dreamer | 1 | **94.0%** | 94% | 0.96 | 3% | 3% | 12.87 m | 0.771 |
| `vision_x64` | raw | dreamer | 1 | **72.0%** | 72% | 0.73 | 27% | 1% | 25.78 m | 0.739 |
| `vision_x8` | raw | dreamer | 1 | **97.0%** | 97% | 0.99 | 2% | 1% | 6.40 m | 0.762 |
| `const1_2` | raw | ppo | 2 | **100.0%** | 100%/100% | 1.00 | 0% | 0% | nan m | 0.625 |
| `vision_x64` | raw | ppo | 2 | **53.5%** | 63%/44% | 0.54 | 46% | 1% | 26.85 m | 1.420 |
| `vision_x8` | raw | ppo | 2 | **97.5%** | 98%/97% | 0.97 | 2% | 0% | 22.13 m | 0.574 |
| `const1_2` | raw | lstm | 2 | **93.5%** | 96%/91% | 0.99 | 6% | 0% | 1.51 m | 0.194 |
| `vision_x64` | raw | lstm | 2 | **18.5%** | 23%/14% | 0.20 | 82% | 0% | 35.40 m | 1.230 |
| `vision_x8` | raw | lstm | 2 | **92.5%** | 95%/90% | 0.98 | 8% | 0% | 6.61 m | 0.190 |
| `const1_2` | raw | scripted | 1 | **100.0%** | 100% | 1.00 | 0% | 0% | nan m | 0.429 |
| `vision_x64` | raw | scripted | 1 | **30.0%** | 30% | 0.30 | 70% | 0% | 26.97 m | 0.809 |
| `vision_x8` | raw | scripted | 1 | **90.0%** | 90% | 0.90 | 10% | 0% | 32.11 m | 0.302 |

98 cells, 72 groups, episodes=100

## 300-episode confirmation (branch-deciding cells)

| model | filter | arm | n | capture | per-seed | retention | timeout | crash | min_dist (misses) | action_change |
|---|---|---|---|---|---|---|---|---|---|---|
| `vision` | kf | dreamer | 1 | **93.7%** | 94% | nan | 2% | 5% | 12.55 m | 0.752 |
| `vision` | kf | ppo | 1 | **99.0%** | 99% | nan | 1% | 0% | 14.27 m | 0.044 |
| `vision` | kf | lstm | 1 | **93.7%** | 94% | nan | 6% | 0% | 1.54 m | 0.062 |
| `vision` | kf | scripted | 1 | **99.0%** | 99% | nan | 1% | 0% | 4.79 m | 0.014 |
| `vision` | raw | dreamer | 1 | **95.0%** | 95% | nan | 1% | 4% | 15.26 m | 0.755 |
| `vision` | raw | ppo | 1 | **99.3%** | 99% | nan | 0% | 0% | 17.33 m | 0.075 |
| `vision` | raw | lstm | 1 | **93.0%** | 93% | nan | 7% | 0% | 2.15 m | 0.069 |
| `vision` | raw | scripted | 1 | **99.0%** | 99% | nan | 1% | 0% | 4.46 m | 0.028 |

8 cells, 8 groups, episodes=300
