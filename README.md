# AxonFlow-Agent

**Version 2.0.6** · Companion AI Research Agent for [AxonFlow](https://github.com/Gregliu9627/AxonFlow)

`AxonFlow-Agent` 是一个面向高密度微电极阵列（HD-MEA，当前内置 MaxWell MaxOne 完整支持并支持平台扩展）的**通用 AI 科研分析技能包（Agent Skill）**。

用户只需在熟悉的 AI 对话框里提供原始 `.h5` 文件夹并描述自己的实验设计，AI 即可调用锁定版本的 [`AxonFlow`](https://github.com/Gregliu9627/AxonFlow)（`axonflow==2.0.6`）完成从数据预检、质控漂移诊断、全记录 Spike Sorting 到个性化下游统计建模与论文 Methods 草稿生成的全流程；并在关键的**人工波形审核环节自动暂停**，等待研究者在浏览器中完成逐单元核查后再继续后续分析。

---

## 一、端到端分析流程总览

![AxonFlow-Agent 端到端 HD-MEA 科研分析工作流](assets/workflow_overview.svg)

下载 [高清 PNG（6960 × 6840）](assets/workflow_overview.png) · [可编辑 SVG](assets/workflow_overview.svg) · [矢量 PDF](assets/workflow_overview.pdf)

### 核心设计原则（不可绕过的科研护栏）
- **零算法分叉（Zero-Fork）**：所有滤波、坏通道降级、伪迹掩膜、刺激消隐与分选均由共享核心 `axonflow==2.0.6` 本地执行，与人类直接运行 `AxonFlow` CLI 逐比特一致。
- **强制人工审核停机**：到达 `spike_waveform_review.html` 时，AI 规则（[`SKILL.md`](SKILL.md)）与底层代码双重拦截，必须由研究者亲自审核并导出带 SHA-256 指纹的 CSV 才能锁定数据包。
- **生物学重复与有效时间严谨性**：严格区分独立动物/切片（`subject_id`）与神经元/电极，禁止伪重复；所有放电率均按扣除掩膜与脉冲消隐后的 `valid_duration_s` 计算，并保留完整零放电单元网格。
- **数据不出本地**：原始 `.raw.h5` 仅在本地电脑或实验室 GPU 服务器处理，不会上传至云端大模型。

---

## 二、常见疑问：AI 对话框是什么？需要填大模型 API 吗？

- **不需要在本仓库配置任何大模型 API Key，也不需要自己部署网页服务。**
- `AxonFlow-Agent` 遵循开放的 **Agent Skill** 标准（[`SKILL.md`](SKILL.md) + [`agents/openai.yaml`](agents/openai.yaml)），可直接加载到你常用的 AI 终端或 IDE 对话框中：
  - **Antigravity** / **Claude Code** / **OpenAI Codex CLI**（终端对话框）
  - **Cursor** / **Windsurf** / **VS Code Agent**（IDE 侧边栏对话框）
- 模型调用直接复用你客户端已有的登录账号或模型配置；若不连接任何 AI，仓库中的 [`playbooks/`](playbooks) 与 [`scripts/validate_custom_analysis.py`](scripts/validate_custom_analysis.py) 也可离线纯命令行直接运行。

---

## 三、快速开始（3 步上手）

### 第 1 步：安装计算核心 `AxonFlow`

```bash
git clone https://github.com/Gregliu9627/AxonFlow.git
cd AxonFlow
conda env create -f environment.yml
conda activate mea-analysis
python -m pip install --no-deps -e .

# 检查 Python、CUDA GPU、已安装分选器与可用磁盘空间
mea doctor --dir .
```

> 安装后 `axonflow` 与 `mea` 为等价 CLI 命令；如需绘图请确保环境已安装 `matplotlib>=3.8`（见 [`requirements.txt`](requirements.txt)）。

### 第 2 步：安装技能包到你的 AI 客户端

按你使用的工具任选一行克隆到对应 Skills 目录：

```bash
# Antigravity / 通用 Agents（推荐默认路径）
git clone https://github.com/Gregliu9627/AxonFlow-Agent.git ~/.agents/skills/axonflow-agent

# Claude Code
git clone https://github.com/Gregliu9627/AxonFlow-Agent.git ~/.claude/skills/axonflow-agent

# OpenAI Codex CLI
git clone https://github.com/Gregliu9627/AxonFlow-Agent.git ~/.codex/skills/axonflow-agent

# Cursor / Windsurf（按 IDE 配置在工作区或全局 Skills 目录加载 `SKILL.md`）
git clone https://github.com/Gregliu9627/AxonFlow-Agent.git .cursor/skills/axonflow-agent
```

### 第 3 步：打开 AI 对话框，直接描述数据路径与实验设计

新开对话框后，直接用中文或英文发送你的数据目录和实验设计即可开始端到端分析。跑到人工波形审核页后 AI 会自动停下，等你审核完把导出的 `manual_waveform_review.csv` 路径发回对话框，AI 即自动接力完成下游分析与报告生成。

---

## 四、典型使用示例（从通用到高阶）

### 示例 1：常规药理实验（端到端全自动 + 人工审核停机）
> 「使用 `$axonflow-agent` 对 `/data/pharma_cohort/` 里的 MaxOne H5 数据做全流程分析。实验设计是基线 20 分钟、给药 20 分钟、洗脱 20 分钟，分成 Vehicle 和 Drug 两组，同动物切片编号见文件名。先跑预检看质控和漂移，再跑分选，等我审完波形后做给药-洗脱与 Vehicle 对照统计。」

### 示例 2：长时程记录 MUA 整体下滑诊断
> 「使用 `$axonflow-agent` 检查 `/data/long_recording/` 里的几条长时程 H5，后半段 MUA 明显下降，帮我跑预检并判断主要是 Z 轴贴壁松弛、底噪漂移还是真实生理衰减，给出下游校正建议。」

### 示例 3：抑制剂 + 电刺激 / 光遗传脉冲 / 高钾去极化挑战
> 「使用 `$axonflow-agent` 分析 `/data/evoked_blocker/` 里的切片记录：先基线、再加突触阻断剂、期间施加 20 Hz 脉冲刺激，最后加高钾（High-K+）验证切片存活。请启用脉冲消隐保护 2–50 ms 诱发响应，并保护高钾去极化阻滞期神经元不被误剔。」

### 示例 4：进阶自定义建模（多组疾病表型筛选 / 滑窗动力学 / 空间耦合）
> 「我已经审完波形并锁定了 `/data/sni_screen/derivatives`。请用 `$axonflow-agent` 对这个多组队列（例如 Sham/SNI 疾病模型 + 阳性对照药如 Ketamine + 多个候选化合物）做基线疾病表型轴与药效逆转评分、30 秒滑窗 PK/PD 动力学（带同时程 Vehicle 衰减校正）以及距离依赖功能连接 $C(d)$，并在汇报前完成出口统计学校验。」

---

## 五、离线纯命令行用法（可选，无需 AI）

在已有锁定的 `PROJECT/derivatives/bundle_lock.json` 后，也可以直接运行内置高阶分析模板与出口校验器：

```bash
export SKILL_DIR=~/.agents/skills/axonflow-agent

# 1) 多尺度滑窗 PK/PD 动力学（支持阶段锚定的同时程 Vehicle 校正）
python "$SKILL_DIR/playbooks/sliding_window_pkpd.py" \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/pkpd \
  --window-s 30 --step-s 30 --detrend-method auto

# 2) 平移/旋转不变的距离依赖 STTC 耦合衰减 C(d)
python "$SKILL_DIR/playbooks/spatial_distance_coupling.py" \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/spatial_coupling

# 3) 示例高阶模板：多组疾病表型轴 + 药物逆转评分（支持自定义健康/疾病组与阳性对照臂）
python "$SKILL_DIR/playbooks/sni_ketamine_rescue_screen.py" \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/rescue_screen

# 4) 强制出口统计学与溯源校验（任意自定义分析结果汇报前必跑）
python "$SKILL_DIR/scripts/validate_custom_analysis.py" \
  PROJECT/custom_analysis/pkpd \
  --bundle PROJECT/derivatives
```

---

## 六、仓库结构

- [`SKILL.md`](SKILL.md) — AI 协作总控协议与 4 道科研安全门禁
- [`agents/openai.yaml`](agents/openai.yaml) — Agent 平台发现元数据与默认触发词
- [`references/`](references) — 7 份按需加载的专题技术参考（质控与漂移、刺激与高钾挑战、LFP 硬件门控、下游原语 API、药物逆转建模、表型特征、SUA 分类与论文出图）
- [`playbooks/`](playbooks) — 3 套经完整回归测试验证的高阶下游分析模板
- [`scripts/validate_custom_analysis.py`](scripts/validate_custom_analysis.py) — 自定义下游产出物的自动化统计学与溯源出口校验器
- [`requirements.txt`](requirements.txt) — 通过 Git Tag（`@v2.0.6`）锁定共享核心 `axonflow`（可直接 `pip install -r requirements.txt` 安装）
- [`tests/`](tests) — 端到端 Playbook、出口校验反例与跨仓一致性回归测试
