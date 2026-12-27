# W4 single-chip offline build inputs

Use the repository's current source, the 31-source, 14-library prefill kit
from ascend310p-kernels **53cb8385f0d956efd8856aa343c4b97911298fb9**
and the six Torch adapter inputs in INT4.sha256. Use the community csrc
from opensensor/vllm-ascend 0637d3baa6bc2000ba6433b301f233c6516847b4.
The kit and Torch extension are local build products. The registered
down_reduce adapter has no device implementation in this profile.

| Component | Fixed source and scope |
|---|---|
| Base | quay.io/ascend/vllm-ascend@sha256:a72d7f5561f975f09442529a83d5f4ebcd843c14d0ef7bef6260a1f9f72eb97c, config c1b5e010d3cb04d31e2de254766b1345cbaa476096d123b26620cee13dd53add |
| Base-provided | CANN 9.3.0.P036, vLLM 0.35.0, vllm-ascend 0.30.0.post2.dev988+gc871fc7b1, torch 2.13.0+cpu, torch_npu 2.13.0.post1+dev20261216, WY vendor, NPUBridge and common headers |
| Host | Linux x86-64, Podman 4.9.3, driver 26.1.1, 310P3. Driver, DCMI and install metadata are mounted read-only. |
| INT4 OPP | External custom_transformer. Select 9.3 (OPP-9.3.sha256, 54 files and one internal symlink) or legacy 9.1 (OPP.sha256, 55 files) explicitly. No automatic substitution. |
| 9.3 sources | Community csrc above plus OPP-SOURCES.sha256, Catlass 41bf90da655bba3c66d0acd7e00abe33960ecfd6 under CANN Open Software License Agreement v2.0. Its notice file is empty at this revision. Retain the original license and check any required notices separately. |
| 9.3 build tools | The base supplies abseil-cpp, ascend_protobuf, json, makeself and pkg. The latter is an archive directory (Abseil 20230802.1, Protobuf 25.1, nlohmann/json headers), not a separately licensed library. Preserve upstream license texts including nested notices. |
| External data | BF16 model, tokenizer code, Eco W4 weights and 40 N16/G128 banks. Obtain and convert separately. See docs/qwen4/preview/RUN.md for revisions. |

Source-only review. The two repository licenses cover their respective
sources. Review the base layers, vendor software, external operator builds,
compiled adapters and model terms separately before redistribution.
