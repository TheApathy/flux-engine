// SPDX-License-Identifier: AGPL-3.0-only

//! Integration tests for compile-time typed kernel signature extraction,
//! launch argument arity/kind validation, and Slang (Vulkan SPIR-V / WebGPU WGSL)
//! multi-target discovery and fallback compilation.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use atlas_kernels::{
    KernelArgKind, KernelParamKind, KernelParamSpec, KernelSignature, KernelSignatureError,
    KernelSourceLanguage, find_kernel_signature, kernel_signatures, validate_launch_args,
};

#[path = "../build_parse.rs"]
#[allow(dead_code)]
mod build_parse;

#[path = "../build_codegen.rs"]
#[allow(dead_code)]
mod build_codegen;

#[path = "../build_hw.rs"]
#[allow(dead_code)]
mod build_hw;

#[path = "../build_target.rs"]
#[allow(dead_code)]
mod build_target;

use build_codegen::generate_kernel_signatures_rs;
use build_hw::{
    SlangBackendTarget, canonical_hw_name, collect_slang_files_layered, is_slang_vendor,
    resolve_hw_chain, resolve_hw_env,
};
use build_parse::{
    ParsedKernelLanguage, ParsedModuleSignature, ParsedParamKind, parse_cuda_kernel_signatures,
    parse_kernel_signatures_from_file, parse_metal_kernel_signatures,
    parse_slang_kernel_signatures, toml_int_to_u32, toml_int_to_usize,
};
use build_target::{
    ComputeTarget, SLANG_SPIRV_FALLBACK_HEADER, SLANG_WGSL_FALLBACK_HEADER, SlangCompilerMode,
    SlangOutputFormat, SlangTarget, find_slangc_in, resolve_slang_target,
};

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("atlas-sig-slang-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch directory");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn kernels_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels")
}

#[test]
fn cuda_parser_classifies_all_param_kinds_and_ignores_comments_and_macros() {
    let src = r#"
        #define IGNORED_MACRO(NAME) \
            extern "C" __global__ void NAME(float* macro_ptr, int macro_n) {}

        struct LaunchCfg {
            unsigned int tile_m;
            float scale;
        };

        typedef struct {
            int x;
        } AliasCfg;

        // Forward prototype should be superseded by definition below.
        extern "C" __global__ void all_kinds(const float*, int);

        extern "C" __global__
        __launch_bounds__(256, 2)
        void all_kinds(
            const __nv_bfloat16* __restrict__ ptr_arg, // [M, K] (comment, with, commas)
            int32_t i32_arg, /* block (comment) */
            unsigned int u32_arg,
            long long i64_arg,
            size_t u64_arg,
            const float f32_arg,
            double f64_arg,
            bool flag_arg,
            struct ExplicitStruct s1,
            LaunchCfg s2,
            AliasCfg s3,
            const __grid_constant__ CUtensorMap tmap,
            dim3 grid_hint,
            __half exotic_half = 0)
        {
            (void)ptr_arg;
        }

        extern "C" {
            __global__ void zero_arg(void) {}
            __global__ void unnamed_params(const float*, unsigned int, double) {}
        }
    "#;

    let sigs = parse_cuda_kernel_signatures(src);
    assert_eq!(sigs.len(), 3, "expected 3 CUDA kernels, got {sigs:?}");

    let k0 = &sigs[0];
    assert_eq!(k0.name, "all_kinds");
    assert_eq!(k0.arity, 14);
    let expected: &[(&str, ParsedParamKind)] = &[
        ("ptr_arg", ParsedParamKind::DevicePtr),
        ("i32_arg", ParsedParamKind::ScalarI32),
        ("u32_arg", ParsedParamKind::ScalarU32),
        ("i64_arg", ParsedParamKind::ScalarI64),
        ("u64_arg", ParsedParamKind::ScalarU64),
        ("f32_arg", ParsedParamKind::ScalarF32),
        ("f64_arg", ParsedParamKind::ScalarF64),
        ("flag_arg", ParsedParamKind::ScalarBool),
        ("s1", ParsedParamKind::ByValStruct),
        ("s2", ParsedParamKind::ByValStruct),
        ("s3", ParsedParamKind::ByValStruct),
        ("tmap", ParsedParamKind::ByValStruct),
        ("grid_hint", ParsedParamKind::ByValStruct),
        ("exotic_half", ParsedParamKind::Unknown),
    ];
    let got: Vec<(&str, ParsedParamKind)> = k0
        .params
        .iter()
        .map(|p| (p.name.as_str(), p.kind))
        .collect();
    assert_eq!(got, expected);

    assert_eq!(sigs[1].name, "zero_arg");
    assert_eq!(sigs[1].arity, 0);
    assert!(sigs[1].params.is_empty());

    assert_eq!(sigs[2].name, "unnamed_params");
    assert_eq!(sigs[2].arity, 3);
    assert_eq!(sigs[2].params[0].name, "");
    assert_eq!(sigs[2].params[0].kind, ParsedParamKind::DevicePtr);
    assert_eq!(sigs[2].params[1].name, "");
    assert_eq!(sigs[2].params[1].kind, ParsedParamKind::ScalarU32);
    assert_eq!(sigs[2].params[2].name, "");
    assert_eq!(sigs[2].params[2].kind, ParsedParamKind::ScalarF64);
}

#[test]
fn metal_parser_filters_system_attrs_and_orders_buffer_slots() {
    let src = r#"
        #include <metal_stdlib>
        using namespace metal;

        struct NormParams {
            uint hidden_size;
            float eps;
        };

        kernel void out_of_order(
            device bfloat *out [[buffer(2)]],
            constant NormParams &cfg [[buffer(0)]],
            device const float &in_ref [[buffer(1)]],
            constant ulong &stride [[buffer(3)]],
            threadgroup float *scratch [[threadgroup(0)]],
            uint tid [[thread_position_in_threadgroup]],
            uint3 gid [[thread_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]])
        {}
    "#;

    let sigs = parse_metal_kernel_signatures(src);
    assert_eq!(sigs.len(), 1);
    let sig = &sigs[0];
    assert_eq!(sig.name, "out_of_order");
    assert_eq!(sig.arity, 4);
    assert_eq!(
        sig.params
            .iter()
            .map(|p| (p.name.as_str(), p.kind))
            .collect::<Vec<_>>(),
        vec![
            ("cfg", ParsedParamKind::ByValStruct),
            ("in_ref", ParsedParamKind::DevicePtr),
            ("out", ParsedParamKind::DevicePtr),
            ("stride", ParsedParamKind::ScalarU64),
        ]
    );
}

#[test]
fn slang_parser_skips_sv_semantics_and_classifies_buffers_and_uniforms() {
    let src = r#"
        struct DispatchParams {
            uint rows;
            float alpha;
        };

        [shader("compute")]
        [numthreads(128, 1, 1)]
        [WaveSize(32)]
        public void sample_op(
            uint3 gid : SV_DispatchThreadID,
            uint gidx : SV_GroupIndex,
            ConstantBuffer<DispatchParams> cb,
            StructuredBuffer<float> inp,
            RWByteAddressBuffer raw_out,
            uniform int mode,
            uniform uint64_t offset,
            uniform double gain,
            uniform bool relu,
            uniform DispatchParams inline_cfg,
            uniform float16_t raw_fp16)
        {}
    "#;

    let sigs = parse_slang_kernel_signatures(src);
    assert_eq!(sigs.len(), 1);
    let sig = &sigs[0];
    assert_eq!(sig.name, "sample_op");
    assert_eq!(sig.arity, 9);
    assert_eq!(
        sig.params
            .iter()
            .map(|p| (p.name.as_str(), p.kind))
            .collect::<Vec<_>>(),
        vec![
            ("cb", ParsedParamKind::ByValStruct),
            ("inp", ParsedParamKind::DevicePtr),
            ("raw_out", ParsedParamKind::DevicePtr),
            ("mode", ParsedParamKind::ScalarI32),
            ("offset", ParsedParamKind::ScalarU64),
            ("gain", ParsedParamKind::ScalarF64),
            ("relu", ParsedParamKind::ScalarBool),
            ("inline_cfg", ParsedParamKind::ByValStruct),
            ("raw_fp16", ParsedParamKind::Unknown),
        ]
    );
}

#[test]
fn shipped_cuda_metal_and_slang_kernels_parse_cleanly_with_abi_parity() {
    let root = kernels_root();

    // Shipped CUDA kernels
    let cuda_bf16_add =
        parse_kernel_signatures_from_file(&root.join("gb10/common/bf16_add.cu")).unwrap();
    assert!(
        cuda_bf16_add.iter().any(|s| s.name == "bf16_add_inplace"),
        "expected bf16_add_inplace in gb10/common/bf16_add.cu"
    );
    let cuda_rms =
        parse_kernel_signatures_from_file(&root.join("gb10/common/rms_norm_vanilla.cu")).unwrap();
    assert!(
        cuda_rms
            .iter()
            .any(|s| s.name == "rms_norm_vanilla" && s.arity >= 4),
        "expected rms_norm_vanilla in gb10/common/rms_norm_vanilla.cu: {cuda_rms:?}"
    );

    // Every shipped Metal common kernel yields at least one signature.
    let metal_dir = root.join("metal/common");
    let mut metal_files = 0usize;
    for entry in std::fs::read_dir(&metal_dir).unwrap().flatten() {
        let path = entry.path();
        if path.extension().and_then(OsStr::to_str) == Some("metal") {
            let sigs = parse_kernel_signatures_from_file(&path).unwrap();
            assert!(
                !sigs.is_empty(),
                "no kernel signature parsed from {}",
                path.display()
            );
            for sig in &sigs {
                for p in &sig.params {
                    assert!(
                        !p.name.is_empty(),
                        "expected named parameter in {}::{} (raw_type={:?})",
                        path.display(),
                        sig.name,
                        p.raw_type
                    );
                }
            }
            metal_files += 1;
        }
    }
    assert!(
        metal_files >= 30,
        "expected >= 30 shipped .metal kernels, found {metal_files}"
    );

    // Check exact kind-for-kind ABI parity between all 4 Slang shaders and Metal counterparts.
    let pairs = [
        (
            "rms_norm.slang",
            "rms_norm",
            "rms_norm.metal",
            "rms_norm",
            5,
        ),
        (
            "rope_apply.slang",
            "rope_apply",
            "rope_apply.metal",
            "rope_apply",
            7,
        ),
        ("swiglu.slang", "swiglu", "silu_gate.metal", "silu_gate", 4),
        (
            "gemv_q8.slang",
            "gemv_q8",
            "mlx_int8_gemv.metal",
            "mlx_int8_gemv",
            8,
        ),
    ];
    for (slang_file, slang_entry, metal_file, metal_entry, expected_arity) in pairs {
        let slang_sigs =
            parse_kernel_signatures_from_file(&root.join("slang/common").join(slang_file))
                .expect("parse slang shader");
        let metal_sigs =
            parse_kernel_signatures_from_file(&root.join("metal/common").join(metal_file))
                .expect("parse metal shader");

        let s = slang_sigs
            .iter()
            .find(|k| k.name == slang_entry)
            .unwrap_or_else(|| panic!("missing {slang_entry} in {slang_file}"));
        let m = metal_sigs
            .iter()
            .find(|k| k.name == metal_entry)
            .unwrap_or_else(|| panic!("missing {metal_entry} in {metal_file}"));

        assert_eq!(s.arity, expected_arity, "{slang_file}");
        assert_eq!(m.arity, expected_arity, "{metal_file}");
        let s_kinds: Vec<_> = s.params.iter().map(|p| p.kind).collect();
        let m_kinds: Vec<_> = m.params.iter().map(|p| p.kind).collect();
        assert_eq!(
            s_kinds, m_kinds,
            "ABI kind mismatch between {slang_file}::{slang_entry} and {metal_file}::{metal_entry}"
        );
        assert!(
            !s_kinds.contains(&ParsedParamKind::Unknown),
            "{slang_file} must not contain Unknown param kinds: {s:?}"
        );
    }
}

#[test]
fn build_time_embedded_kernel_signatures_table_is_populated_and_codegen_renders_cleanly() {
    let all = kernel_signatures();
    assert!(
        !all.is_empty(),
        "compile-time KERNEL_SIGNATURES table must be populated"
    );

    if all[0].language == KernelSourceLanguage::Cuda {
        let sig = find_kernel_signature("bf16_add", "bf16_add_inplace")
            .expect("bf16_add_inplace should exist in CUDA KERNEL_SIGNATURES");
        assert_eq!(sig.arity, sig.params.len());
        assert_eq!(sig.params[0].kind, KernelParamKind::DevicePtr);
    }

    let slang_rms =
        parse_kernel_signatures_from_file(&kernels_root().join("slang/common/rms_norm.slang"))
            .unwrap();
    let entries = vec![ParsedModuleSignature {
        module: "rms_norm".to_owned(),
        language: ParsedKernelLanguage::Slang,
        signature: slang_rms[0].clone(),
    }];
    let rendered = generate_kernel_signatures_rs(&entries);
    for needle in [
        "pub const KERNEL_SIGNATURES: &[ModuleKernelSignature]",
        "module: \"rms_norm\"",
        "language: KernelSourceLanguage::Slang",
        "name: \"rms_norm\"",
        "arity: 5",
        "name: \"hidden_size\", kind: KernelParamKind::ScalarU32",
        "name: \"eps\", kind: KernelParamKind::ScalarF32",
        "name: \"out_buf\", kind: KernelParamKind::DevicePtr",
    ] {
        assert!(
            rendered.contains(needle),
            "missing {needle} in:\n{rendered}"
        );
    }
}

#[test]
fn validate_launch_args_catches_arity_pointer_scalar_width_and_unknown_errors() {
    static RMS_PARAMS: &[KernelParamSpec] = &[
        KernelParamSpec {
            name: "hidden_size",
            kind: KernelParamKind::ScalarU32,
            raw_type: "uniform uint",
        },
        KernelParamSpec {
            name: "eps",
            kind: KernelParamKind::ScalarF32,
            raw_type: "uniform float",
        },
        KernelParamSpec {
            name: "x",
            kind: KernelParamKind::DevicePtr,
            raw_type: "StructuredBuffer<float>",
        },
        KernelParamSpec {
            name: "weight",
            kind: KernelParamKind::DevicePtr,
            raw_type: "StructuredBuffer<float>",
        },
        KernelParamSpec {
            name: "out_buf",
            kind: KernelParamKind::DevicePtr,
            raw_type: "RWStructuredBuffer<float>",
        },
    ];
    let rms_sig = KernelSignature {
        name: "rms_norm",
        arity: 5,
        params: RMS_PARAMS,
    };

    // Exact match passes.
    assert_eq!(
        validate_launch_args(
            &rms_sig,
            &[
                KernelArgKind::ScalarU32,
                KernelArgKind::ScalarF32,
                KernelArgKind::DevicePtr,
                KernelArgKind::DevicePtr,
                KernelArgKind::DevicePtr,
            ],
        ),
        Ok(())
    );

    // Untyped setBytes of exact scalar width passes for scalars.
    assert_eq!(
        validate_launch_args(
            &rms_sig,
            &[
                KernelArgKind::RawBytes { byte_len: 4 },
                KernelArgKind::RawBytes { byte_len: 4 },
                KernelArgKind::DevicePtr,
                KernelArgKind::DevicePtr,
                KernelArgKind::DevicePtr,
            ],
        ),
        Ok(())
    );

    // Arity mismatch.
    assert_eq!(
        validate_launch_args(&rms_sig, &[KernelArgKind::ScalarU32]),
        Err(KernelSignatureError::ArityMismatch {
            kernel: "rms_norm",
            expected: 5,
            actual: 1,
        })
    );

    // Scalar passed where DevicePtr is expected (including 8-byte RawBytes!).
    let err = validate_launch_args(
        &rms_sig,
        &[
            KernelArgKind::ScalarU32,
            KernelArgKind::ScalarF32,
            KernelArgKind::RawBytes { byte_len: 8 },
            KernelArgKind::DevicePtr,
            KernelArgKind::DevicePtr,
        ],
    )
    .expect_err("RawBytes must never satisfy DevicePtr");
    assert!(matches!(
        err,
        KernelSignatureError::KindMismatch {
            index: 2,
            param_name: "x",
            expected: KernelParamKind::DevicePtr,
            actual: KernelArgKind::RawBytes { byte_len: 8 },
            ..
        }
    ));
    assert!(
        err.to_string().contains("pointer/scalar mismatch"),
        "unexpected Display: {err}"
    );

    // DevicePtr passed where ScalarU32 is expected.
    let ptr_for_scalar = validate_launch_args(
        &rms_sig,
        &[
            KernelArgKind::DevicePtr,
            KernelArgKind::ScalarF32,
            KernelArgKind::DevicePtr,
            KernelArgKind::DevicePtr,
            KernelArgKind::DevicePtr,
        ],
    )
    .expect_err("DevicePtr must not satisfy ScalarU32");
    assert!(
        ptr_for_scalar
            .to_string()
            .contains("pointer/scalar mismatch")
    );

    // Signed vs unsigned / wrong scalar byte width.
    assert!(matches!(
        validate_launch_args(
            &rms_sig,
            &[
                KernelArgKind::ScalarI32,
                KernelArgKind::ScalarF32,
                KernelArgKind::DevicePtr,
                KernelArgKind::DevicePtr,
                KernelArgKind::DevicePtr,
            ],
        ),
        Err(KernelSignatureError::KindMismatch { index: 0, .. })
    ));
    assert!(matches!(
        validate_launch_args(
            &rms_sig,
            &[
                KernelArgKind::RawBytes { byte_len: 8 },
                KernelArgKind::ScalarF32,
                KernelArgKind::DevicePtr,
                KernelArgKind::DevicePtr,
                KernelArgKind::DevicePtr,
            ],
        ),
        Err(KernelSignatureError::KindMismatch { index: 0, .. })
    ));

    // Unclassified `Unknown` param fails closed.
    static UNKNOWN_PARAMS: &[KernelParamSpec] = &[KernelParamSpec {
        name: "weird",
        kind: KernelParamKind::Unknown,
        raw_type: "opaque_t",
    }];
    let unknown_sig = KernelSignature {
        name: "bad_k",
        arity: 1,
        params: UNKNOWN_PARAMS,
    };
    assert_eq!(
        validate_launch_args(&unknown_sig, &[KernelArgKind::ScalarU32]),
        Err(KernelSignatureError::UnclassifiedParam {
            kernel: "bad_k",
            index: 0,
            param_name: "weird",
            raw_type: "opaque_t",
        })
    );

    // Malformed signature (declared arity != params.len()).
    let malformed = KernelSignature {
        name: "broken",
        arity: 2,
        params: UNKNOWN_PARAMS,
    };
    assert_eq!(
        validate_launch_args(&malformed, &[KernelArgKind::ScalarU32]),
        Err(KernelSignatureError::MalformedSignature {
            kernel: "broken",
            declared_arity: 2,
            params_len: 1,
        })
    );

    // ByValStruct accepts typed ByValStruct or non-empty RawBytes, rejects 0-byte RawBytes.
    static STRUCT_PARAMS: &[KernelParamSpec] = &[KernelParamSpec {
        name: "cfg",
        kind: KernelParamKind::ByValStruct,
        raw_type: "struct Cfg",
    }];
    let struct_sig = KernelSignature {
        name: "with_cfg",
        arity: 1,
        params: STRUCT_PARAMS,
    };
    assert_eq!(
        validate_launch_args(&struct_sig, &[KernelArgKind::ByValStruct]),
        Ok(())
    );
    assert_eq!(
        validate_launch_args(&struct_sig, &[KernelArgKind::RawBytes { byte_len: 16 }]),
        Ok(())
    );
    assert!(validate_launch_args(&struct_sig, &[KernelArgKind::RawBytes { byte_len: 0 }]).is_err());
}

#[test]
fn slang_target_discovery_aliases_and_fallback_compilation() {
    assert_eq!(canonical_hw_name("vulkan"), "slang-vulkan");
    assert_eq!(canonical_hw_name("SPIRV"), "slang-vulkan");
    assert_eq!(canonical_hw_name("spirv_1_6"), "slang-vulkan");
    assert_eq!(canonical_hw_name("webgpu"), "slang-webgpu");
    assert_eq!(canonical_hw_name("WGSL"), "slang-webgpu");
    assert_eq!(resolve_hw_env(None, Some("vulkan")), "slang-vulkan");
    assert_eq!(resolve_hw_env(None, Some("webgpu")), "slang-webgpu");
    assert!(is_slang_vendor(Some("slang-vulkan")));
    assert!(is_slang_vendor(Some("slang-webgpu")));
    assert!(!is_slang_vendor(Some("nvidia")));
    assert_eq!(
        SlangBackendTarget::from_hw_or_vendor("vulkan"),
        Some(SlangBackendTarget::VulkanSpirv)
    );
    assert_eq!(
        SlangBackendTarget::from_hw_or_vendor("webgpu"),
        Some(SlangBackendTarget::WebGpuWgsl)
    );

    let root = kernels_root();
    let vk_chain = resolve_hw_chain(&root, "vulkan").expect("resolve vulkan chain");
    assert_eq!(vk_chain.hw, "slang-vulkan");
    assert_eq!(vk_chain.arch, "spirv_1_6");
    assert_eq!(vk_chain.vendor.as_deref(), Some("slang-vulkan"));
    assert_eq!(vk_chain.hw_dirs, vec![root.join("slang")]);

    let wg_chain = resolve_hw_chain(&root, "webgpu").expect("resolve webgpu chain");
    assert_eq!(wg_chain.hw, "slang-webgpu");
    assert_eq!(wg_chain.arch, "wgsl");
    assert_eq!(wg_chain.vendor.as_deref(), Some("slang-webgpu"));
    assert_eq!(wg_chain.hw_dirs, vec![root.join("slang")]);

    let slang_files = collect_slang_files_layered(&vk_chain.hw_dirs, "common", "common");
    let stems: Vec<&str> = slang_files
        .iter()
        .filter_map(|p| p.file_stem().and_then(OsStr::to_str))
        .collect();
    assert_eq!(stems, vec!["gemv_q8", "rms_norm", "rope_apply", "swiglu"]);

    // Verify source-signature fallback for Vulkan SPIR-V and WebGPU WGSL.
    let scratch = ScratchDir::new("fallback");
    let vk_target = resolve_slang_target("slang-vulkan", None).expect("vulkan target");
    assert_eq!(
        vk_target.mode(),
        &SlangCompilerMode::SourceSignatureFallback
    );
    assert_eq!(vk_target.source_extension(), "slang");
    assert_eq!(vk_target.output_extension(), "spv");
    assert!(!vk_target.output_is_text());

    let spv_out = scratch.path().join("rms_norm.spv");
    vk_target
        .compile(
            &root.join("slang/common/rms_norm.slang"),
            &spv_out,
            "spirv_1_6",
            &[],
        )
        .expect("vulkan fallback write");
    let spv_bytes = std::fs::read(&spv_out).unwrap();
    // Must NOT spoof SPIR-V magic 0x07230203.
    assert_ne!(&spv_bytes[..4], &0x0723_0203u32.to_le_bytes());
    let spv_text = String::from_utf8(spv_bytes).unwrap();
    assert!(spv_text.starts_with(SLANG_SPIRV_FALLBACK_HEADER));
    assert!(spv_text.contains("entry=rms_norm("));
    assert!(spv_text.contains("arity=5"));

    let wg_target = resolve_slang_target("slang-webgpu", None).expect("webgpu target");
    assert_eq!(
        wg_target.mode(),
        &SlangCompilerMode::SourceSignatureFallback
    );
    assert_eq!(wg_target.output_extension(), "wgsl");
    assert!(wg_target.output_is_text());

    let wgsl_out = scratch.path().join("swiglu.wgsl");
    wg_target
        .compile(
            &root.join("slang/common/swiglu.slang"),
            &wgsl_out,
            "wgsl",
            &[],
        )
        .expect("webgpu fallback write");
    let wgsl_text = std::fs::read_to_string(&wgsl_out).unwrap();
    assert!(wgsl_text.starts_with(SLANG_WGSL_FALLBACK_HEADER));
    assert!(wgsl_text.contains("// entry swiglu("));
    assert!(wgsl_text.contains("[arity=4]"));

    // Verify CLI flag builder for both formats.
    let vk_args = SlangTarget::build_slangc_args(
        Path::new("rms_norm.slang"),
        Path::new("rms_norm.spv"),
        "spirv_1_6",
        &["-warnings-as-errors".to_owned()],
        SlangOutputFormat::Spirv,
    )
    .unwrap();
    assert_eq!(
        vk_args,
        vec![
            "rms_norm.slang",
            "-target",
            "spirv",
            "-profile",
            "spirv_1_6",
            "-O3",
            "-warnings-as-errors",
            "-o",
            "rms_norm.spv",
        ]
    );
    let wg_args = SlangTarget::build_slangc_args(
        Path::new("swiglu.slang"),
        Path::new("swiglu.wgsl"),
        "",
        &[],
        SlangOutputFormat::Wgsl,
    )
    .unwrap();
    assert_eq!(
        wg_args,
        vec![
            "swiglu.slang",
            "-target",
            "wgsl",
            "-profile",
            "wgsl",
            "-O3",
            "-o",
            "swiglu.wgsl",
        ]
    );
}

#[test]
fn find_slangc_in_prefers_explicit_override_and_discovers_on_path() {
    let scratch = ScratchDir::new("slangc-path");
    assert_eq!(find_slangc_in(None, Some(scratch.path().as_os_str())), None);

    let bin_dir = scratch.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();
    let path_slangc = bin_dir.join("slangc");
    std::fs::write(&path_slangc, "#!/bin/sh\nexit 0\n").unwrap();
    let explicit_slangc = scratch.path().join("custom-slangc");
    std::fs::write(&explicit_slangc, "#!/bin/sh\nexit 0\n").unwrap();

    assert_eq!(
        find_slangc_in(None, Some(bin_dir.as_os_str())),
        Some(path_slangc)
    );
    assert_eq!(
        find_slangc_in(explicit_slangc.to_str(), Some(bin_dir.as_os_str())),
        Some(explicit_slangc)
    );
}

#[cfg(unix)]
#[test]
fn slang_target_invokes_slangc_and_surfaces_errors() {
    use std::os::unix::fs::PermissionsExt;

    let scratch = ScratchDir::new("slangc-exec");
    let fake_ok = scratch.path().join("slangc_ok");
    std::fs::write(
        &fake_ok,
        "#!/bin/sh\n\
         out=\"\"\n\
         prev=\"\"\n\
         for arg in \"$@\"; do\n\
           if [ \"$prev\" = \"-o\" ]; then out=\"$arg\"; fi\n\
           prev=\"$arg\"\n\
         done\n\
         printf 'ARGS:%s\\n' \"$*\" > \"$out\"\n",
    )
    .unwrap();
    std::fs::set_permissions(&fake_ok, std::fs::Permissions::from_mode(0o755)).unwrap();

    let out_file = scratch.path().join("rope_apply.wgsl");
    let target = SlangTarget::webgpu(Some(fake_ok.clone()));
    assert_eq!(target.mode(), &SlangCompilerMode::Slangc(fake_ok));
    target
        .compile(
            &kernels_root().join("slang/common/rope_apply.slang"),
            &out_file,
            "wgsl",
            &["-DTEST=1".to_owned()],
        )
        .expect("fake slangc succeeds");
    let written = std::fs::read_to_string(&out_file).unwrap();
    assert!(written.contains("-target wgsl -profile wgsl -O3 -DTEST=1 -o"));

    let fake_fail = scratch.path().join("slangc_fail");
    std::fs::write(
        &fake_fail,
        "#!/bin/sh\necho 'syntax error near foo' >&2\nexit 2\n",
    )
    .unwrap();
    std::fs::set_permissions(&fake_fail, std::fs::Permissions::from_mode(0o755)).unwrap();

    let fail_target = SlangTarget::vulkan(Some(fake_fail));
    let err = fail_target
        .compile(
            &kernels_root().join("slang/common/rms_norm.slang"),
            &scratch.path().join("rms_norm.spv"),
            "spirv_1_6",
            &[],
        )
        .expect_err("failing slangc must return Err");
    assert!(
        err.contains("syntax error near foo"),
        "expected stderr detail in error: {err}"
    );
}

#[test]
fn parser_handles_multibyte_utf8_in_slang_semantics_and_escaped_literals() {
    // Multi-byte UTF-8 semantics where byte offset 3 splits a codepoint (e.g. "αβ", "sé")
    // must not panic in `is_slang_system_semantic`.
    let slang_src = r#"
        [shader("compute")]
        [numthreads(64, 1, 1)]
        void utf8_semantic_kernel(
            uint3 gid : SV_DispatchThreadID,
            uint3 local_id : sv_GroupThreadID,
            uniform uint greek : αβ,
            uniform float accented : sé,
            uniform int emoji : 🦀x,
            StructuredBuffer<float> buf)
        {}
    "#;
    let sigs = parse_slang_kernel_signatures(slang_src);
    assert_eq!(sigs.len(), 1, "expected 1 Slang signature, got {sigs:?}");
    let sig = &sigs[0];
    assert_eq!(sig.name, "utf8_semantic_kernel");
    assert_eq!(sig.arity, 4, "SV_* semantics skipped, UTF-8 semantics kept");
    assert_eq!(
        sig.params
            .iter()
            .map(|p| (p.name.as_str(), p.kind))
            .collect::<Vec<_>>(),
        vec![
            ("greek", ParsedParamKind::ScalarU32),
            ("accented", ParsedParamKind::ScalarF32),
            ("emoji", ParsedParamKind::ScalarI32),
            ("buf", ParsedParamKind::DevicePtr),
        ]
    );

    // Backslash-escaped multi-byte UTF-8 inside string/char literals must not land
    // mid-codepoint in `strip_comments_and_macros`.
    let cuda_src = "const char* msg = \"\\é \\α \\🦀\";\n\
                    extern \"C\" __global__ void utf8_escaped_kernel(\n\
                        const float* __restrict__ x,\n\
                        unsigned int n)\n\
                    { (void)x; (void)n; }\n";
    let cuda_sigs = parse_cuda_kernel_signatures(cuda_src);
    assert_eq!(
        cuda_sigs.len(),
        1,
        "expected 1 CUDA signature, got {cuda_sigs:?}"
    );
    assert_eq!(cuda_sigs[0].name, "utf8_escaped_kernel");
    assert_eq!(cuda_sigs[0].arity, 2);
    assert_eq!(cuda_sigs[0].params[0].kind, ParsedParamKind::DevicePtr);
    assert_eq!(cuda_sigs[0].params[1].kind, ParsedParamKind::ScalarU32);
}

#[test]
fn toml_integer_validation_rejects_negative_and_overflowing_values() {
    assert_eq!(toml_int_to_u32("top_k", 0), Ok(0));
    assert_eq!(toml_int_to_u32("top_k", 20), Ok(20));
    assert_eq!(toml_int_to_u32("top_k", i64::from(u32::MAX)), Ok(u32::MAX));

    let neg_u32 = toml_int_to_u32("top_k", -1).expect_err("negative u32 must fail");
    assert!(neg_u32.contains("top_k"), "missing field name: {neg_u32}");
    let over_u32 = toml_int_to_u32("mask_token_id", i64::from(u32::MAX) + 1)
        .expect_err("overflowing u32 must fail");
    assert!(
        over_u32.contains("mask_token_id"),
        "missing field name: {over_u32}"
    );

    assert_eq!(toml_int_to_usize("hidden_size", 0), Ok(0));
    assert_eq!(toml_int_to_usize("hidden_size", 4096), Ok(4096));
    let neg_usize = toml_int_to_usize("hidden_size", -4).expect_err("negative usize must fail");
    assert!(
        neg_usize.contains("hidden_size"),
        "missing field name: {neg_usize}"
    );
}

#[test]
fn gemma4_batch3_moe_matches_common_abi_arity() {
    let root = kernels_root();
    let common_sigs = parse_kernel_signatures_from_file(
        &root.join("gb10/common/moe_shared_expert_fused_batch3.cu"),
    )
    .expect("parse common batch3");
    let gemma_sigs = parse_kernel_signatures_from_file(
        &root.join("gb10/gemma-4-26b-a4b/nvfp4/moe_shared_expert_fused_batch3.cu"),
    )
    .expect("parse gemma4 batch3");

    for (name, expected_arity) in [
        ("moe_expert_gate_up_shared_batch3", 22usize),
        ("moe_expert_silu_down_shared_batch3", 17usize),
        ("moe_weighted_sum_blend_batch3", 9usize),
    ] {
        let c = common_sigs
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("missing {name} in common"));
        let g = gemma_sigs
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("missing {name} in gemma-4-26b-a4b"));
        assert_eq!(c.arity, expected_arity, "common {name}");
        assert_eq!(g.arity, expected_arity, "gemma4 {name}");
        let c_kinds: Vec<_> = c.params.iter().map(|p| p.kind).collect();
        let g_kinds: Vec<_> = g.params.iter().map(|p| p.kind).collect();
        assert_eq!(c_kinds, g_kinds, "ABI mismatch for {name}");
    }
}
