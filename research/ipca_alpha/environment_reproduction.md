# 运行环境

实际量化环境取仓库 .venv_ipca/Scripts/python.exe，使用 -B，禁用子进程字节码，主验证 BLAS 线程数为 1。environment_snapshot.txt 和 requirements_lock.txt 是本机 Python 及包指纹清单，不含可跨平台求解的 wheel 或环境镜像。历史包版本须对照 Phase 3 manifest。复现入口要求在原项目根运行，原始绝对路径和 Data junction 应保持。正式运行的绘图、Numba、Joblib 和临时缓存指向各新运行目录。
