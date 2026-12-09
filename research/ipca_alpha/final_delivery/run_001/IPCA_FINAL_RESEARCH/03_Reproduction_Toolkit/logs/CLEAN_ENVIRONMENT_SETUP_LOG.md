# 新环境配置日志

原 Python 3.11.9 环境保留。新建同版本 venv 后首次网络索引安装未取得所需包。依赖改由本机合法缓存 wheel 离线安装，复用了包的标准归档格式。初次多标签 wheel 仅取 py2 标签导致安装拒绝，改选适用 Python 3 的标签后安装通过。环境未从历史 venv 整体复制。依赖校验日志见 install_offline_final.log 及 pip_check.log。锁文件、可重建的 wheel 选择逻辑与 IPCA 软件许可证随附。
