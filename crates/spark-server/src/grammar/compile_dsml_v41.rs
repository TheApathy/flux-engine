// SPDX-License-Identifier: AGPL-3.0-only

//! DeepSeek-V4.1 DSML tool-call structural-tag grammar compilation.
//!
//! Wraps the reference DSML EBNF body produced by
//! [`crate::dsv41::grammar::build_tool_grammar_body`] inside an XGrammar
//! structural tag triggered on `<｜DSML｜ calls>\n` and closed by
//! `</｜DSML｜ calls>`, so free text and `<think>...</think>` reasoning remain
//! unconstrained while every emitted tool call strictly obeys the declared
//! function names, parameter names, required properties, and JSON value types
//! (preventing zero-arg tools like `pwd()` from hallucinating parameters).

use serde_json::json;
use xgrammar::CompiledGrammar;

use super::{GrammarEngine, GrammarError};
use crate::dsv41::grammar::{
    DEFAULT_MAX_CALLS, build_tool_grammar_body, dsml_calls_close_tag, dsml_calls_open_tag,
};
use crate::tool_parser::ToolDefinition;

impl GrammarEngine {
    /// Compile a structural-tag XGrammar constraining DeepSeek-V4.1 DSML tool
    /// calls (`<｜DSML｜ calls>\n...`) against `tools`.
    ///
    /// - `use_triggers=true` (`tool_choice="auto"`): free text and thinking
    ///   remain unconstrained until `<｜DSML｜ calls>\n` is emitted.
    /// - `use_triggers=false` (`tool_choice="required"` / specific): forces at
    ///   least one complete DSML tool call before EOS.
    /// - `stop_after_first=true` (`parallel_tool_calls=false`): caps the block
    ///   to one invocation and admits only stop tokens after `</｜DSML｜ calls>`.
    pub fn compile_dsml_v41_tool_grammar(
        &mut self,
        tools: &[ToolDefinition],
        use_triggers: bool,
        stop_after_first: bool,
    ) -> Result<CompiledGrammar, GrammarError> {
        if tools.is_empty() {
            return Err(GrammarError::NoTools);
        }
        let wire_tools: Vec<serde_json::Value> = tools
            .iter()
            .map(|t| {
                let mut func = json!({
                    "name": t.function.name,
                });
                if let Some(params) = &t.function.parameters {
                    func["parameters"] = params.clone();
                }
                json!({
                    "type": t.tool_type,
                    "function": func,
                })
            })
            .collect();
        let max_calls = if stop_after_first {
            1
        } else {
            DEFAULT_MAX_CALLS
        };
        let Some(body) = build_tool_grammar_body(&wire_tools, max_calls) else {
            return Err(GrammarError::NoTools);
        };
        let open = dsml_calls_open_tag();
        let close = dsml_calls_close_tag();
        let tags = vec![json!({
            "type": "tag",
            "begin": open,
            "content": {"type": "grammar", "grammar": body},
            "end": close,
        })];
        let (at_least_one, stop_after_first) =
            super::compile_tools::tag_policy(use_triggers, stop_after_first);
        self.compile_structural_tag_raw(&[open], &tags, at_least_one, stop_after_first)
    }
}

#[cfg(test)]
mod tests {
    use xgrammar::GrammarMatcher;

    use super::*;
    use crate::tool_parser::FunctionDefinition;

    fn test_vocab() -> (Vec<String>, Vec<i32>) {
        // Cover ASCII bytes plus the fullwidth vertical bar U+FF5C (`｜`) used in
        // `<｜DSML｜ ...>` tags so `GrammarMatcher::accept_string` can tokenize
        // every UTF-8 sequence in DSML calls.
        let mut vocab: Vec<String> = (0u8..128).map(|b| String::from(b as char)).collect();
        vocab.push("\u{ff5c}".to_owned());
        let eos = vocab.len() as i32;
        vocab.push("<｜end▁of▁sentence｜>".to_owned());
        (vocab, vec![eos])
    }

    fn accepts(compiled: &CompiledGrammar, text: &str) -> bool {
        let mut matcher =
            GrammarMatcher::new(compiled, None, true, -1).expect("GrammarMatcher::new");
        matcher.accept_string(text, false) && matcher.is_terminated()
    }

    fn bfcl_tools() -> Vec<ToolDefinition> {
        vec![
            ToolDefinition {
                tool_type: "function".to_owned(),
                function: FunctionDefinition {
                    name: "pwd".to_owned(),
                    description: Some("Return current working directory.".to_owned()),
                    parameters: Some(json!({
                        "type": "object",
                        "properties": {},
                        "required": []
                    })),
                },
            },
            ToolDefinition {
                tool_type: "function".to_owned(),
                function: FunctionDefinition {
                    name: "cd".to_owned(),
                    description: Some("Change directory.".to_owned()),
                    parameters: Some(json!({
                        "type": "object",
                        "properties": {
                            "folder": {"type": "string"}
                        },
                        "required": ["folder"]
                    })),
                },
            },
        ]
    }

    #[test]
    fn dsml_v41_grammar_enforces_zero_arg_pwd_and_required_params() {
        let (vocab, stop_ids) = test_vocab();
        let mut engine = GrammarEngine::new(&vocab, &stop_ids).expect("GrammarEngine::new");
        let tools = bfcl_tools();
        let compiled = engine
            .compile_dsml_v41_tool_grammar(&tools, true, false)
            .expect("compile_dsml_v41_tool_grammar");

        // Free text + thinking followed by valid zero-arg `pwd()` call is accepted
        // with either one newline or two newlines (matching history encoding).
        let valid_pwd = "<think>Check cwd.</think>\n\n\
            <｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"pwd\">\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";
        assert!(accepts(&compiled, valid_pwd), "valid pwd must be accepted");

        let valid_pwd_double_nl = "<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"pwd\">\n\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";
        assert!(
            accepts(&compiled, valid_pwd_double_nl),
            "zero-arg pwd with optional extra newline must be accepted"
        );

        // Hallucinated parameter on zero-arg `pwd()` must be rejected.
        let bad_pwd = "<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"pwd\">\n\
            <｜DSML｜ parameter name=\"description\" string=\"true\">Return cwd</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";
        assert!(
            !accepts(&compiled, bad_pwd),
            "hallucinated param on zero-arg pwd must be rejected"
        );

        // Valid `cd(folder="docs")` is accepted; missing required `folder` is rejected.
        let valid_cd = "<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"cd\">\n\
            <｜DSML｜ parameter name=\"folder\" string=\"true\">docs</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";
        assert!(accepts(&compiled, valid_cd), "valid cd must be accepted");

        let missing_cd = "<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"cd\">\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";
        assert!(
            !accepts(&compiled, missing_cd),
            "cd missing required folder must be rejected"
        );
    }
}
