# Offline build record and distribution boundary

For the exact inputs and component versions see [DEPENDENCIES.md](DEPENDENCIES.md).
These are local OCI identities, not registry locations. Both builds passed the
entrypoint check and have the same 89-file payload manifest (SHA256
ed9bbafba10ac9773675fa2c3ffec4ef839f0c0d63947a0cab9367d51c4e9af1).
The 14 prefill libraries and INT4 adapter were rebuilt without an NPU.

| Base storage | Config ID | Local manifest SHA256 |
|---|---|---|
| Original digest, two builds | 4b2db0848d27546b5d57686cc1c3f932c24a885c6701a95f9fad18752979af4c | 47a98c8af25579c2b6ab7c6d83920fd9aafbbbb318022dd8a1c63134d44f6ee3 |
| Independent import | f73776a29c2c6bd1cc6702e21ad53893f7db69bae7dc1357745cd5356ea1bbd5 | 485a78dc8392901b1a1047bd9bbe9fb2ebe6d495167f98435f6c9f1d3627c406 |

The two stores retained the same base config but different base manifests.
The image config JSON differs in builder history comments, not in the runtime
configuration or filesystem layer diff IDs. Do not assume byte-identical
repackaging across stores. Only the two IDs above work without registration.
The external OPP is verified separately, including the tiling library link.

## Register an equivalent local build / 登记等价本地构建

Use only your own fresh output from build-image.sh --build. Use the same user,
Podman store and pinned local base, with the host versions in DEPENDENCIES.md.
Do not run untrusted image builds. Run once after building:

```bash
python3 -B runtime/qwen4_window/local_image.py "$work/review"
export WINDOW_BUILD="$work/review"
WINDOW_IMAGE=$(cut -d' ' -f1 "$WINDOW_BUILD/image")
export WINDOW_IMAGE
```

This writes registration.json in the build directory without overwriting it.
Keep the directory. Each launch with WINDOW_BUILD rechecks the full image ID and
manifest, pinned base config and layer prefix, runtime config, OS, architecture,
user, all 21 ordered filesystem layer identities and the 89-file manifest pin.
Differences in history alone are allowed. A registration file cannot authorize a
different runtime. Registration and the entrypoint both run the payload check.
The launcher still verifies the external weights, banks, device and installed OPP.

On failure compare `podman image inspect "$WINDOW_IMAGE"` with the base and
check `sha256sum "$WINDOW_BUILD/files.sha256"` against the pin above.
Differences in layer packaging, Podman inspect fields or runtime settings can
require the original builder. Rebuild in a fresh directory; do not edit pins.
Unset WINDOW_BUILD and WINDOW_IMAGE when returning to the default local ID.

仅登记可信源码在本地全新目录生成的构建。同一用户及 Podman 存储须保留基础镜像和构建目录。
入口每次重验基础层、全部文件系统层、运行配置及清单，登记文件不能放宽校验。
只有历史注释不同的等价构建可通过；如失败，核对上方摘要和固定版本，换新目录重建。
恢复默认本地镜像前取消 WINDOW_BUILD 和 WINDOW_IMAGE。

## Source-only scope

Review patches contain source, build instructions and checksums, not a grant to
redistribute third-party components. Retain both repository licenses, NOTICE,
and existing attribution. Review [sources](../../docs/qwen4/preview/SOURCES.md)
before use. The following are excluded from the source delivery:

* Base layers, CANN toolkit, WY vendor package, NPUBridge, runtime, driver and
  DCMI: obtain separately. No mirror, extraction or redistribution approved here.
* Community INT4 tree and Catlass: fetched by the operator. The pinned Catlass
  LICENSE (SHA256 cb282ac2b66d7d6734c3fb354db792b28cf23ab29fbc16d5cfd8bd542bedeb1e)
  identifies CANN Open Software License Agreement v2.0. Its
  Third_Party_Open_Source_Software_Notice is empty and the accompanying list
  contains only comments. This is not evidence of exemption. Preserve the
  license, check attribution and notice requirements before distributing derivatives.
* The pinned base's csrc/third_party/pkg contains three archives. License files
  below match the corresponding expanded sources byte for byte. Both json.hpp
  variants also match their respective include and single_include trees.
  These comparisons identify inputs, not independent authentication of mirrors.
* No compiler, makeself installer, compiled libraries, INT4 OPP, Torch adapter,
  model, tokenizer, cache or generated operator code. Review all applicable
  license texts, nested dependencies and binary distribution terms separately
  before considering a binary release. No legacy OPP installer is required for 9.3.

| Archive | SHA256 | License inside archive | License SHA256 |
|---|---|---|---|
| abseil-cpp-20230802.1.tar.gz | 987ce98f02eefbaf930d6e38ab16aa05737234d7afbab2d5c4ea7adbe50c28ed | abseil-cpp-20230802.1/LICENSE (Apache-2.0) | c79a7fea0e3cac04cd43f20e7b648e5a0ff8fa5344e644b0ee09ca1162b62747 |
| protobuf-25.1.tar.gz | 9bd87b8280ef720d3240514f884e56a712f2218f0d693b48050c836028940a42 | protobuf-25.1/LICENSE (BSD text) | 6e5e117324afd944dcf67f36cf329843bc1a92229a8cd9bb573d7a83130fea7d |
| include.zip | a22461d13119ac5c78f205d3df1db13403e58ce1bb1794edc9313677313f4a9d | LICENSE.MIT | 86b998c792894ccb911a1cb7994f7a9652894e7a094c0b5e45be2f553f45cf14 |
