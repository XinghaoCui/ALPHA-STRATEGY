# 快速开始

从 Toolkit 根目录依次执行以下命令。星号说明与 Phase 8 对照见复现手册。Windows 测试使用 Python 3.11.9。将环境指向获授权的项目证据根和数据根；输出目录应当新建。

~~~powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r environment/requirements.lock.txt
.venv/Scripts/python.exe -B scripts/reproduce.py validate_environment
.venv/Scripts/python.exe -B scripts/reproduce.py smoke_test --output work/smoke
.venv/Scripts/python.exe -B scripts/reproduce.py validate_data --evidence-root $EvidenceRoot --data-root $DataRoot --output work/data
.venv/Scripts/python.exe -B scripts/reproduce.py reproduce_statistics --evidence-root $EvidenceRoot --data-root $DataRoot --output work/R1
~~~

只阅读及核对聚合结果时，从 05_Final_Results 开始。先检查 K5 主规格、Gate D 和分折估计对象，核验数值后阅读科学解释。
