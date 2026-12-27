# 来源、许可证和比较范围

本项目非官方。保留 [NOTICE](../../../NOTICE)、[来源说明](../../provenance.md) 与文件头。
下表是固定版本的方法参考，非逐行移植或已获重新分发授权。其它既有源文件按其原始署名处理。

| 固定版本 | 参考范围 / 未采用部分 | 许可线索 |
|---|---|---|
| [wdhash119/vllm-ascend310p](https://github.com/wdhash119/vllm-ascend310p/tree/c33e9be37b7fbc9dc11c08adad283cf7911f4aa2) | 路由投影、预排布；对方使用我方 SSZ 入口，不代表权重相同 | Apache-2.0 |
| [JiaSalixYe](https://github.com/JiaSalixYe/vllm-ascend-310p/tree/33df518625b80134be935a2998449b7623ea6ca5) | HC、WY 分段、共享 K/V；未引入专用调度器 | Apache-2.0 |
| [aerinfer-ascend](https://github.com/wdhash119/aerinfer-ascend/tree/918dc7b15ca2c0baa9b725dca4b8bd48d50ef9ab) | 专家分组、向量融合；不复制原生引擎 | 未确认 |
| [aerinfer-t10](https://github.com/wdhash119/aerinfer-t10/tree/42a3d475078ccf39afe32f462cb3ddeb8d8fd2df) | 批验证；无 GPU 内核迁入 | 未确认 |
| [ninfer-t10](https://github.com/wdhash119/ninfer-t10/tree/b7b5a1c52d0d2bfc0bb70ee36a471625dec54629)、[ninfer-all](https://github.com/iamwavecut/ninfer-all/tree/22e51f9fda5a8391c2f61bc286da4982e579c032) | 评测分列，非 310P 性能基线 | Apache-2.0 |
| [seppia](https://github.com/sfumato-ai/seppia/tree/d34f11aa8d87d0987345b425f212cf74ac1dc054) | 主机 PLE 思路，未移植混合草稿 | BSL 1.1，另审 |
| [mistral.rs](https://github.com/EricLBuehler/mistral.rs/tree/3de766de0d2742f8362eef532d76f2be354bf9aa) | 分页设计，不集成其运行时 | MIT |

[复现说明](RUN.md)列出原模型、Eco 和 W8 来源及版本。算子参考见
[310P3 kernels](https://github.com/Luoshu-Intelligent-Computing/ascend310p-kernels/blob/475fa9e6f0ccbca1fb445941b955425108da8d99/QWEN4.md)。
镜像基于 `quay.io/ascend/vllm-ascend@sha256:275dae794a5452eb85e0b13cddd32becc486bdc12ab1ae650635247a0863182c`，
含另行编译的 WY、INT4 依赖及算子包。源码许可不覆盖模型、分词器远程代码、驱动、CANN、
基础镜像及其他第三方制品。使用或再分发前应逐项核对适用条款。
