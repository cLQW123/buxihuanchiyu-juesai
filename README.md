# 嵩山杯 MiniMax-H3 FL2VA 决赛提交

本仓库的 `main` 是决赛集成分支。InfiniCore、InfiniLM 和 NineToothed 的决赛源码与提交号由 `.gitmodules` 和 `source-lock.json` 固定。正式路径从赛方首帧、提示词和 MiniMax-H3 Base FL2VA 权重生成带音轨的视频，部署在同一个海光八卡 Pod。

[决赛提交复现](reproduce/决赛提交复现.md) 提供完整命令，从公开 GitHub 准备源码和依赖，在离线八卡环境构建，重新生成模板小狗案例的官方原版参考与决赛版视频，并核对 SSIM 和音视频规格。

集成代码、组件源码和模板首帧随 Git 提供。嵌套子模块的固定源码与锁定的应用依赖由 [本仓库公开 Release](https://github.com/cLQW123/buxihuanchiyu-juesai/releases/tag/finals-offline-runtime) 提供。基础镜像、厂商 PyTorch 和模型权重由赛方环境提供。
