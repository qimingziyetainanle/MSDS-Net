msds_net_930_seed_stability  只有我们方法的 五次重复实验方法。
msds_net_930_full_ablation_v27  图+消融实验代码，改158 的true or false


msds_net_930_baseline_comparison_v4_five_runs  五次重复实验，的对比模型代码  调用v27的参数 （对比实验表格3中其他方法的数据）
msds_net_930_rho_sensitivity 关于\rho参数的敏感性分析代码
msds_net_930_internal_validation_rho_v1           55/15/ 30的内部验证版代码rho 内部敏感性
msds_net_930_full_five_runs_rho050  五次full全模型更新对比实验的ours数据（rho=0.5）最新表格中数据是该实验跑出来的
msds_net_930_ablation_five_runs_rho050  五次消融实验的代码
msds_net_930_internal_validation_remaining_hyperparameters_5seeds  所有超参数的五次重复实验代码




----
新注释：rho已经换成0.5了
msds_net_930_full_ablation_v27.py	主模型、异常注入、机制图	Table 1、Table 2、Table 4、机制分析图
msds_net_930_full_five_runs_rho050.py	最终Full模型五次结果	Table 3的Ours行
msds_net_930_baseline_comparison_v4_five_runs.py	对比方法实验；代码也能运行MSDS-Net，但现有Ours缓存已过期	Table 3基线行
msds_net_930_ablation_five_runs_rho050.py	六个变体五次消融	Table 5
msds_net_930_internal_validation_rho_v1.py	ρ内部验证	Table 6的ρ部分、Fig. 5(a)
msds_net_930_internal_validation_remaining_hyperparameters_5seeds.py	其余参数内部验证	Table 6其余部分、Fig. 5(b)–(h)

