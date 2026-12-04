# Qwen4Moe 最小 CPU 文本 adapter

- [x] 核对接口、固定 config、既有资产及离线 CPU 镜像。
- [x] 实现 GDN/QSA/MoE/HC 与模块级数值对照；targeted 修复集 8/8，完整 suite 10/10。
- [x] 接入 PLE 与模型及请求状态；合成 PLE / 无 PLE prefill+decode 均逐位一致。
- [x] 运行既有 loader/PLE 回归和语法检查。
- [x] 按编号提交并记录复用边界、命令和限制。
