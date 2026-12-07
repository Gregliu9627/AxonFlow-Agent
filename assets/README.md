# 工作流图件

`workflow_overview.svg` 是可编辑源文件，PNG 为 6 倍导出的 6960 × 6840 像素版本，PDF 保留矢量图形与文字。

SVG 内嵌 Noto Sans CJK SC 常规及粗体的字形子集，许可见 [FONT-LICENSE.txt](FONT-LICENSE.txt)。命令使用等宽字体。原图的蓝色计算、红色人工审核、绿色数据锁和紫色定制建模配色，以及暂停和交付图标均保留。

修改 SVG 后，可在仓库根目录重新导出。

```bash
pip install playwright
playwright install chromium
python scripts/render_workflow.py --scale 6
```

已有 Chromium 时可通过 `--browser-path /path/to/chromium` 指定浏览器。

当前排版按 1160 像素宽查看，主要标题为 19 像素、正文为 15 像素，原图对应为 14.5 和 12 像素。流程关系依据本仓库的 SKILL.md 及 AxonFlow 的项目级命令，标准分析与自定义分析均从锁定数据包开始，自定义输出通过校验后交付。
