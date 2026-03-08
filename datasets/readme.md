# 数据采集与处理
legged control go2 这是一个基于legged_control 的开源代码 采集的数据，
具体操作把我提供的代码进行替换
报错某某变量是受保护的，
直接把protect改为 public
采集的数据保存在目录下 原始数据1000hz ,我使用
```bash
awk 'NR%40==1' input.txt > output.txt
```
降采样至25hz，注意原始数据的关节顺序和isaacgym的关节顺序不同，
所以我在 replay_pin 和 ai两个程序进行处理了，
output_go2.txt 为我原始数据的降采样版本，
mocap_motions_go2，a1 是我制作的数据集