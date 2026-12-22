// SPDX-License-Identifier: AGPL-3.0-only

use super::image_admission as admission;

#[test]
fn text_requests_do_not_inherit_vision_limits() {
    assert!(admission::validate(0, false, 8, true).is_ok());
}

#[test]
fn images_require_real_vision_nonzero_concurrency_and_supported_context() {
    assert!(admission::validate(1, true, 1, false).is_ok());
    assert!(admission::validate(8, true, 1, false).is_ok());
    assert!(admission::validate(1, true, 2, false).is_ok());
    assert!(admission::validate(8, true, 16, false).is_ok());
    assert!(admission::validate(1, false, 1, false).is_err());
    assert!(admission::validate(1, true, 0, false).is_err());
    assert!(admission::validate(1, true, 1, true).is_err());
    assert!(admission::validate(9, true, 1, false).is_err());
}

#[test]
fn image_rejection_precedes_failure_rewrites_and_preprocessing() {
    let source = include_str!("mod.rs");
    let guard = source.find("image_admission::validate(").unwrap();
    assert!(guard < source.find("apply_failure_guards(").unwrap());
    assert!(guard < source.find("build_msg_entries(").unwrap());

    let dsv41 = include_str!("../dsv41.rs");
    let prepare = dsv41.split("pub(crate) fn prepare(").nth(1).unwrap();
    let dsv41_guard = prepare
        .find("super::chat::image_admission::validate(")
        .expect("dsv41::prepare must re-run image_admission::validate on rendered.images");
    assert!(
        dsv41_guard < prepare.find("expand_images(").unwrap(),
        "dsv41::prepare must validate rendered.images before expand_images"
    );
}

#[test]
fn text_only_token_counters_reject_images_instead_of_undercounting() {
    let source = include_str!("../anthropic_count.rs");
    let count = source.split("pub async fn count_tokens(").nth(1).unwrap();
    assert!(
        count.find("unsupported_multimodal_token_count").unwrap()
            < count.find("build_count_template_inputs(").unwrap()
    );
    let tokenize = include_str!("../misc_handlers.rs");
    assert!(
        tokenize.find("unsupported_multimodal_token_count").unwrap()
            < tokenize
                .find("let tokens = if let Some(ref prompt)")
                .unwrap()
    );
}
