# 嵩山杯 MiniMax-H3 FL2VA 决赛提交

本仓库的 `main` 是决赛集成分支。InfiniCore、InfiniLM 和 NineToothed 的决赛源码与提交号由 `.gitmodules` 和 `source-lock.json` 固定。正式路径从赛方首帧、提示词和 MiniMax-H3 Base FL2VA 权重生成带音轨的视频，部署在同一个海光八卡 Pod。

[决赛提交复现](reproduce/决赛提交复现.md) 提供从公开 GitHub 下载到离线环境构建、运行原版参考、运行决赛版及检查输出的命令。统一首帧随 Git 提供，官方权重和厂商运行时由赛方环境提供。

[决赛技术报告](reproduce/决赛技术报告.md) 记录九齿算子、长序列注意力、显存调度、VAE、端到端性能和质量对照。[决赛组件复现](reproduce/决赛复现.md) 提供扩展用例和组件诊断。[初赛复现](reproduce/报告逐步复现.md) 对应原初赛仓库。
