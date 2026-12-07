# AxonFlow-Agent

**Version 2.0.4** · Companion AI Research Agent for [AxonFlow](https://github.com/Gregliu9627/AxonFlow)

`AxonFlow-Agent` 是面向高密度微电极阵列（MaxWell MaxOne HD-MEA）药理学、电/光/高钾诱发挑战与疾病表型药物逆转筛选的 **AI 科研协作技能包（Agent Skill）**。

它与独立科学计算核心 [`AxonFlow`](https://github.com/Gregliu9627/AxonFlow)（`axonflow==2.0.4`）共享同一套底层信号处理、闭环质控与 Spike Sorting 引擎（**Zero-Fork 零算法分叉**），在保证上游结果与人类 CLI **逐比特一致**的前提下，让 AI 协助你完成：
- 实验设计与生物学重复层级（`subject_id`）对齐；
- 长时程 MUA 下滑原因排查（Z 轴贴壁松弛 vs 底噪漂移 vs 真实生理 Rundown）；
- 抑制剂 + 电/光脉冲与高钾去极化挑战分析；
- 个性化下游建模（如 Sham/SNI 疾病轴 + Ketamine 药效逆转评分、多尺度滑窗 PK/PD、距离依赖功能连接）与强制统计学出口校验。

---

## 常见问题：AI 对话框长什么样？需要输入大模型 API 吗？

- **不需要在本仓库填写任何大模型 API Key，也不需要自己部署聊天网页。**
- `AxonFlow-Agent` 遵循开放的 **Agent Skill** 规范（核心入口为 [`SKILL.md`](SKILL.md) 与 [`agents/openai.yaml`](agents/openai.yaml)），它是一个**插进你现有 AI 对话工具里的专业技能插件**。
- **AI 对话框就是你已经在用的终端或 IDE 里的 AI 助手**，例如：
  - **Antigravity**（桌面端或 CLI 对话框）
  - **Claude Code**（终端对话框）
  - **OpenAI Codex CLI**（终端对话框）
  - **Cursor / Windsurf / VS Code Agent**（IDE 侧边栏对话框）
- 模型调用完全复用你客户端已有的登录账号或模型设置；所有繁重的信号滤波、Spike Sorting 与统计计算都在你自己的**本地电脑 / 实验室 GPU 服务器**执行，**原始 `.raw.h5` 电生理波形数据不会上传到云端大模型**。
- **离线纯命令行也能用**：即使不连接任何 AI 对话框，[`playbooks/`](playbooks) 中的 3 个高级分析脚本与 [`scripts/validate_custom_analysis.py`](scripts/validate_custom_analysis.py) 也都是纯 Python CLI，可直接运行。

---

## 快速开始（3 步上手）

### 第 1 步：安装共享科学计算核心 `AxonFlow`

先在同一台分析机（带 GPU 更佳）上安装锁定版本 `axonflow==2.0.4`：

```bash
git clone https://github.com/Gregliu9627/AxonFlow.git
cd AxonFlow
conda env create -f environment.yml
conda activate mea-analysis
python -m pip install --no-deps -e .

# 体检 Python、CUDA GPU、Kilosort4 / MountainSort5 与磁盘空间
mea doctor --dir .
```

> 提示：安装后终端里 `axonflow` 与 `mea` 为完全等价的 CLI 命令；若需要绘图请确保环境已安装 `matplotlib>=3.8`（见 [`requirements.txt`](requirements.txt)）。

---

### 第 2 步：将 `AxonFlow-Agent` 安装到你的 AI 对话工具

克隆本仓库到对应 AI 客户端的 Skills 目录（不同客户端只需选你正在用的那一行）：

```bash
# 1) Antigravity / 通用 Agents（推荐默认路径）
git clone https://github.com/Gregliu9627/AxonFlow-Agent.git ~/.agents/skills/axonflow-agent

# 2) Claude Code
git clone https://github.com/Gregliu9627/AxonFlow-Agent.git ~/.claude/skills/axonflow-agent

# 3) OpenAI Codex CLI
git clone https://github.com/Gregliu9627/AxonFlow-Agent.git ~/.codex/skills/axonflow-agent
```

如果你使用 **Cursor / Windsurf** 等 IDE，也可以把 `AxonFlow-Agent` 克隆到本地任意目录，在对话框里直接让 AI 先阅读该目录中的 `SKILL.md` 即可生效。

---

### 第 3 步：打开 AI 对话框，直接用自然语言开始分析

重启或新开一个 AI 对话窗口，直接在对话框里发中文或英文即可（支持直接写 `$axonflow-agent`，或在提到 MEA / MaxOne / MUA 漂移 / Ketamine 筛选时由客户端自动触发）：

#### 示例 1：首次拿到一批 `.raw.h5`，排查长时程 MUA 下降
> 「使用 `$axonflow-agent` 帮我检查 `/data/2026_slice_cohort/` 下的 MaxOne H5 数据，生成实验登记表并跑预检，重点判断后半段 MUA 下降是 Z 轴贴壁松弛还是真实生理衰减。」

#### 示例 2：抑制剂 + 电刺激 / 光遗传脉冲 / 高钾挑战
> 「使用 `$axonflow-agent` 分析这批加了 NBQX 阻断剂、期间有 20 Hz 电刺激脉冲、最后加高钾（High-K+）验证存活的脑片记录，注意保护脉冲后 2–50 ms 诱发响应和高钾去极化阻滞单元。」

#### 示例 3：Sham / SNI 疾病模型 + Ketamine 阳性对照药物筛选
> 「我已经完成了人工波形审核并锁定了 `/data/sni_study/derivatives`，请用 `$axonflow-agent` 跑 Sham/SNI 疾病表型轴和 Ketamine 逆转轨迹评分，排除纯毒性静默的假阳性候选药，并执行出口统计学校验。」

#### 示例 4：非标准自定义分析（滑窗动力学 / 空间距离耦合）
> 「基于已锁定的 `/data/drug_study/derivatives`，用 `$axonflow-agent` 按 30 秒滑窗计算给药动力学曲线（配合同时程 Vehicle 对照校正生理衰减）以及旋转不变的距离依赖 STTC 耦合衰减 $C(d)$。」

---

## AI 协作的 4 道科研安全门禁（内置于 `SKILL.md`）

1. **Gate 1 — 硬件审计与实验设计对齐**：先扫描真实 H5 时长、采样率、硬件高通滤波（`1 Hz` vs `300 Hz`）和缓存容量，与你确认生物学重复（`subject_id`）、阶段起止时间和预设主视图后才开算。
2. **Gate 2 — 预检、闭环坏通道降级与漂移诊断**：调用 `mea precheck` 并在数分钟内给出坏通道降级统计、Z 轴漂移/生理衰减判定及 LFP 硬件合法性门控结果（`300 Hz` 硬件高通记录绝不伪造标准 LFP）。
3. **Gate 3 — 全记录 Spike Sorting 与强制人工审核停机**：调用 `mea upstream` 后，**AI 必须暂停**并请你打开浏览器里的 `spike_waveform_review.html` 完成人工波形审核、导出 `manual_waveform_review.csv`；**严禁 AI 伪造审核 CSV 或擅自跳过人工审核**。锁定 `bundle_lock.json` 后才进入下游。
4. **Gate 4 — 个性化下游建模与强制出口校验**：所有自定义脚本必须基于已验签的 `load_canonical_bundle()` 与 `maxone_mea.downstream` 原语编写，且在向你汇报结果前必须通过 [`scripts/validate_custom_analysis.py`](scripts/validate_custom_analysis.py) 的全项审查（锁哈希绑定、有效时长分母、零放电单元完整网格、零伪重复、阶段与窗口无重复/无缺漏）。

---

## 离线纯命令行直接运行（无需 AI 对话框）

当你已经通过 `AxonFlow` 完成上游锁定（生成 `PROJECT/derivatives/bundle_lock.json`）后，可以直接命令行运行 3 套内置高级 Playbook 及出口校验器：

```bash
export SKILL_DIR=~/.agents/skills/axonflow-agent

# 1) Sham/SNI 疾病表型轴 + Ketamine 药物逆转筛选（含毒性静默与过度同步惩罚）
python "$SKILL_DIR/playbooks/sni_ketamine_rescue_screen.py" \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/sni_rescue

# 2) 多尺度滑窗 PK/PD 动力学（支持同时程 Vehicle 阶段锚定衰减校正）
python "$SKILL_DIR/playbooks/sliding_window_pkpd.py" \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/pkpd \
  --window-s 30 --step-s 30 --detrend-method auto

# 3) 平移/旋转不变的距离依赖 STTC 耦合衰减 C(d)
python "$SKILL_DIR/playbooks/spatial_distance_coupling.py" \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/spatial_coupling

# 4) 强制出口统计学与溯源校验（任意自定义分析汇报前必跑）
python "$SKILL_DIR/scripts/validate_custom_analysis.py" \
  PROJECT/custom_analysis/pkpd \
  --bundle PROJECT/derivatives
```

---

## 仓库结构与零分叉保证

- [`SKILL.md`](SKILL.md) — AI 科研主控规则与 4 道门禁协议
- [`agents/openai.yaml`](agents/openai.yaml) — Agent 平台元数据与默认触发提示词
- [`references/`](references) — 按需加载的 7 份专题参考手册（上游质控/漂移、刺激与高钾挑战、LFP 硬件门控、下游原语 API、药物逆转建模、表型特征、SUA 形态分类与论文出图）
- [`playbooks/`](playbooks) — 3 套经完整回归验证的复杂下游分析模板
- [`scripts/validate_custom_analysis.py`](scripts/validate_custom_analysis.py) — AI 产出物强制出口校验器
- [`requirements.txt`](requirements.txt) — 锁定共享核心 `axonflow==2.0.4`（零信号处理/分选代码复制）
- [`tests/`](tests) — 端到端 Playbook、出口校验反例与跨仓一致性回归测试
