//! EBNF Grammar Engine for Constrained Generation
//!
//! Parses EBNF grammars and provides incremental validation to determine
//! which tokens can be emitted next while maintaining grammatical validity.
//!
//! Supported EBNF subset:
//! - Productions: `rule ::= expr`
//! - Sequences: `A B C`
//! - Alternatives: `A | B | C`
//! - Optionals: `[ A ]`
//! - Repetitions (zero or more): `{ A }`
//! - Grouping: `( A )`
//! - Terminals: `"string"` or `'string'`
//! - Non-terminals: `rule_name`

use std::collections::{HashMap, HashSet};

/// An EBNF expression node.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Terminal string literal
    Terminal(String),
    /// Reference to another rule
    NonTerminal(String),
    /// Sequence of expressions
    Sequence(Vec<Expr>),
    /// Alternative choices
    Choice(Vec<Expr>),
    /// Zero or one (optional)
    Optional(Box<Expr>),
    /// Zero or more (repetition)
    Repeat(Box<Expr>),
}

/// A parsed EBNF grammar.
#[derive(Debug, Clone)]
pub struct Grammar {
    pub rules: HashMap<String, Expr>,
    pub start_rule: String,
}

/// Parser state for incremental EBNF parsing.
#[derive(Debug, Clone)]
pub struct GrammarParser {
    grammar: Grammar,
    /// Stack of frames representing pending expressions to match.
    /// Each frame is a list of expressions that must all be consumed in order.
    stack: Vec<Vec<Expr>>,
    /// Already-matched output string.
    matched: String,
}

impl Expr {
    /// Whether this expression can match the empty string.
    pub fn is_nullable(&self) -> bool {
        match self {
            Expr::Terminal(s) => s.is_empty(),
            Expr::NonTerminal(name) => {
                // Non-terminals are not nullable by default unless we could look them up
                false
            }
            Expr::Sequence(seq) => seq.iter().all(|e| e.is_nullable()),
            Expr::Choice(choices) => choices.iter().any(|e| e.is_nullable()),
            Expr::Optional(_) => true,
            Expr::Repeat(_) => true,
        }
    }
}

impl Grammar {
    /// Parse an EBNF grammar string.
    pub fn parse(ebnf: &str) -> Result<Self, String> {
        let mut rules = HashMap::new();
        let mut start_rule = None;

        for line in ebnf.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with("//") {
                continue;
            }

            if let Some(pos) = line.find("::=") {
                let name = line[..pos].trim().to_string();
                let body = line[pos + 3..].trim();
                let expr = parse_expr(body)?;
                if start_rule.is_none() {
                    start_rule = Some(name.clone());
                }
                rules.insert(name, expr);
            }
        }

        let start_rule = start_rule.ok_or("No rules found in grammar")?;
        Ok(Grammar { rules, start_rule })
    }

    /// Expand a non-terminal to its definition.
    fn expand(&self, name: &str) -> Option<Expr> {
        self.rules.get(name).cloned()
    }
}

impl GrammarParser {
    /// Create a new parser for the given grammar.
    pub fn new(grammar: Grammar) -> Result<Self, String> {
        let start = grammar
            .expand(&grammar.start_rule)
            .ok_or_else(|| format!("Start rule '{}' not found", grammar.start_rule))?;
        Ok(GrammarParser {
            grammar,
            stack: vec![vec![start]],
            matched: String::new(),
        })
    }

    /// Current parse stack (for debugging).
    pub fn stack(&self) -> &Vec<Vec<Expr>> {
        &self.stack
    }

    /// Try to consume `text` and advance the parser.
    /// Returns true if the text was fully consumed by the grammar.
    pub fn consume(&mut self, text: &str) -> bool {
        for ch in text.chars() {
            if !self.consume_char(ch) {
                return false;
            }
        }
        true
    }

    /// Consume a single character.
    fn consume_char(&mut self, ch: char) -> bool {
        // Keep trying to match against the top of the stack
        loop {
            if self.stack.is_empty() {
                // Nothing left to match; extra input is invalid unless ch is whitespace
                return ch.is_whitespace();
            }

            let top_idx = self.stack.len() - 1;
            if self.stack[top_idx].is_empty() {
                self.stack.pop();
                continue;
            }

            let expr = self.stack[top_idx][0].clone();
            match &expr {
                Expr::Terminal(s) => {
                    if let Some(next_ch) = s.chars().next() {
                        if next_ch == ch {
                            let remainder = &s[next_ch.len_utf8()..];
                            if remainder.is_empty() {
                                self.stack[top_idx].remove(0);
                            } else {
                                self.stack[top_idx][0] = Expr::Terminal(remainder.to_string());
                            }
                            self.matched.push(ch);
                            return true;
                        } else {
                            // Terminal mismatch: try backtracking by popping the frame
                            // and seeing if an outer alternative can match.
                            // For simplicity in this engine, we treat a mismatch as failure
                            // at this stack level and let the caller retry with another token.
                            return false;
                        }
                    } else {
                        self.stack[top_idx].remove(0);
                        continue;
                    }
                }
                Expr::NonTerminal(name) => {
                    if let Some(def) = self.grammar.expand(name) {
                        self.stack[top_idx][0] = def;
                        continue;
                    } else {
                        return false;
                    }
                }
                Expr::Sequence(seq) => {
                    self.stack[top_idx].remove(0);
                    let mut new_frame = seq.clone();
                    new_frame.extend_from_slice(&self.stack[top_idx]);
                    self.stack[top_idx] = new_frame;
                    continue;
                }
                Expr::Choice(choices) => {
                    // Try each choice; if one succeeds, replace the current frame
                    for choice in choices {
                        let mut test = self.clone();
                        test.stack[top_idx].remove(0);
                        let mut new_frame: Vec<Expr> = vec![choice.clone()];
                        new_frame.extend_from_slice(&test.stack[top_idx]);
                        test.stack[top_idx] = new_frame;
                        if test.consume_char(ch) {
                            *self = test;
                            return true;
                        }
                    }
                    return false;
                }
                Expr::Optional(inner) => {
                    // Try with the inner expression first
                    let mut test = self.clone();
                    test.stack[top_idx].remove(0);
                    let mut new_frame: Vec<Expr> = vec![(**inner).clone()];
                    new_frame.extend_from_slice(&test.stack[top_idx]);
                    test.stack[top_idx] = new_frame;
                    if test.consume_char(ch) {
                        *self = test;
                        return true;
                    }
                    // Skip the optional
                    self.stack[top_idx].remove(0);
                    continue;
                }
                Expr::Repeat(inner) => {
                    // Try consuming one instance of inner
                    let mut test = self.clone();
                    // Keep repeat on stack so we can match more
                    let repeat_expr: Expr = expr.clone();
                    let mut new_frame: Vec<Expr> = vec![(**inner).clone(), repeat_expr];
                    new_frame.extend_from_slice(&test.stack[top_idx][1..]);
                    test.stack[top_idx] = new_frame;
                    if test.consume_char(ch) {
                        *self = test;
                        return true;
                    }
                    // If inner cannot match, skip the repeat
                    self.stack[top_idx].remove(0);
                    continue;
                }
            }
        }
    }

    /// Check whether the parser is in a valid accepting state.
    pub fn is_complete(&self) -> bool {
        // Complete if all frames are empty or contain only skippable expressions
        self.stack
            .iter()
            .all(|f| f.is_empty() || f.iter().all(|e| e.is_nullable()))
    }

    /// Compute which characters could be valid next inputs.
    /// This is a simplified first-set computation.
    pub fn valid_prefixes(&self) -> HashSet<char> {
        let mut result = HashSet::new();
        for frame in &self.stack {
            if let Some(expr) = frame.first() {
                Self::first_chars(expr, &self.grammar, &mut result, &mut HashSet::new());
            }
        }
        result
    }

    fn first_chars(
        expr: &Expr,
        grammar: &Grammar,
        out: &mut HashSet<char>,
        visited: &mut HashSet<String>,
    ) {
        match expr {
            Expr::Terminal(s) => {
                if let Some(ch) = s.chars().next() {
                    out.insert(ch);
                }
            }
            Expr::NonTerminal(name) => {
                if visited.insert(name.clone()) {
                    if let Some(def) = grammar.expand(name) {
                        Self::first_chars(&def, grammar, out, visited);
                    }
                }
            }
            Expr::Sequence(seq) => {
                if let Some(first) = seq.first() {
                    Self::first_chars(first, grammar, out, visited);
                }
            }
            Expr::Choice(choices) => {
                for c in choices {
                    Self::first_chars(c, grammar, out, visited);
                }
            }
            Expr::Optional(inner) => {
                Self::first_chars(inner, grammar, out, visited);
            }
            Expr::Repeat(inner) => {
                Self::first_chars(inner, grammar, out, visited);
            }
        }
    }
}

/// Parse an EBNF expression from a string.
fn parse_expr(s: &str) -> Result<Expr, String> {
    let mut chars = s.chars().peekable();
    parse_alternative(&mut chars)
}

fn parse_alternative(chars: &mut std::iter::Peekable<std::str::Chars>) -> Result<Expr, String> {
    let mut choices = vec![parse_sequence(chars)?];
    while let Some(&ch) = chars.peek() {
        if ch == '|' {
            chars.next();
            choices.push(parse_sequence(chars)?);
        } else {
            break;
        }
    }
    if choices.len() == 1 {
        Ok(choices.into_iter().next().unwrap())
    } else {
        Ok(Expr::Choice(choices))
    }
}

fn parse_sequence(chars: &mut std::iter::Peekable<std::str::Chars>) -> Result<Expr, String> {
    let mut seq = Vec::new();
    loop {
        skip_ws(chars);
        if chars.peek().is_none() {
            break;
        }
        if let Some(&ch) = chars.peek() {
            if ch == ')' || ch == ']' || ch == '}' || ch == '|' {
                break;
            }
        }
        seq.push(parse_element(chars)?);
    }
    if seq.is_empty() {
        Ok(Expr::Terminal(String::new()))
    } else if seq.len() == 1 {
        Ok(seq.into_iter().next().unwrap())
    } else {
        Ok(Expr::Sequence(seq))
    }
}

fn parse_element(chars: &mut std::iter::Peekable<std::str::Chars>) -> Result<Expr, String> {
    skip_ws(chars);
    match chars.peek() {
        Some(&'"') | Some(&'\'') => parse_string(chars),
        Some(&'(') => {
            chars.next();
            let inner = parse_alternative(chars)?;
            skip_ws(chars);
            if chars.next() != Some(')') {
                return Err("Expected ')'".to_string());
            }
            Ok(inner)
        }
        Some(&'[') => {
            chars.next();
            let inner = parse_alternative(chars)?;
            skip_ws(chars);
            if chars.next() != Some(']') {
                return Err("Expected ']'".to_string());
            }
            Ok(Expr::Optional(Box::new(inner)))
        }
        Some(&'{') => {
            chars.next();
            let inner = parse_alternative(chars)?;
            skip_ws(chars);
            if chars.next() != Some('}') {
                return Err("Expected '}'".to_string());
            }
            Ok(Expr::Repeat(Box::new(inner)))
        }
        _ => parse_identifier(chars),
    }
}

fn parse_string(chars: &mut std::iter::Peekable<std::str::Chars>) -> Result<Expr, String> {
    let quote = chars.next().unwrap();
    let mut s = String::new();
    while let Some(ch) = chars.next() {
        if ch == quote {
            return Ok(Expr::Terminal(s));
        }
        s.push(ch);
    }
    Err("Unterminated string literal".to_string())
}

fn parse_identifier(chars: &mut std::iter::Peekable<std::str::Chars>) -> Result<Expr, String> {
    let mut id = String::new();
    while let Some(&ch) = chars.peek() {
        if ch.is_alphanumeric() || ch == '_' || ch == '-' {
            id.push(ch);
            chars.next();
        } else {
            break;
        }
    }
    if id.is_empty() {
        Err(format!("Unexpected character: {:?}", chars.peek()))
    } else {
        Ok(Expr::NonTerminal(id))
    }
}

fn skip_ws(chars: &mut std::iter::Peekable<std::str::Chars>) {
    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() {
            chars.next();
        } else {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_simple_terminal() {
        let g = Grammar::parse(
            r#"
            start ::= "hello"
        "#,
        )
        .unwrap();
        assert_eq!(g.rules["start"], Expr::Terminal("hello".to_string()));
    }

    #[test]
    fn test_parse_sequence() {
        let g = Grammar::parse(
            r#"
            start ::= "a" "b" "c"
        "#,
        )
        .unwrap();
        match &g.rules["start"] {
            Expr::Sequence(seq) => {
                assert_eq!(seq.len(), 3);
            }
            _ => panic!("Expected sequence"),
        }
    }

    #[test]
    fn test_parse_alternative() {
        let g = Grammar::parse(
            r#"
            start ::= "a" | "b" | "c"
        "#,
        )
        .unwrap();
        match &g.rules["start"] {
            Expr::Choice(choices) => {
                assert_eq!(choices.len(), 3);
            }
            _ => panic!("Expected choice"),
        }
    }

    #[test]
    fn test_parse_optional() {
        let g = Grammar::parse(
            r#"
            start ::= [ "maybe" ]
        "#,
        )
        .unwrap();
        match &g.rules["start"] {
            Expr::Optional(_) => {}
            _ => panic!("Expected optional"),
        }
    }

    #[test]
    fn test_parse_repeat() {
        let g = Grammar::parse(
            r#"
            start ::= { "x" }
        "#,
        )
        .unwrap();
        match &g.rules["start"] {
            Expr::Repeat(_) => {}
            _ => panic!("Expected repeat"),
        }
    }

    #[test]
    fn test_parser_consume_terminal() {
        let g = Grammar::parse(r#"start ::= "hello""#).unwrap();
        let mut p = GrammarParser::new(g).unwrap();
        assert!(p.consume("hello"));
        assert!(p.is_complete());
    }

    #[test]
    fn test_parser_consume_sequence() {
        let g = Grammar::parse(r#"start ::= "he" "llo""#).unwrap();
        let mut p = GrammarParser::new(g).unwrap();
        assert!(p.consume("hello"));
        assert!(p.is_complete());
    }

    #[test]
    fn test_parser_consume_alternative() {
        let g = Grammar::parse(r#"start ::= "hello" | "world""#).unwrap();
        let mut p = GrammarParser::new(g).unwrap();
        assert!(p.consume("world"));
        assert!(p.is_complete());
    }

    #[test]
    fn test_parser_optional() {
        let g = Grammar::parse(r#"start ::= "hi" [ " there" ]"#).unwrap();
        let mut p1 = GrammarParser::new(g.clone()).unwrap();
        assert!(p1.consume("hi"));
        assert!(p1.is_complete());

        let mut p2 = GrammarParser::new(g).unwrap();
        assert!(p2.consume("hi there"));
        assert!(p2.is_complete());
    }

    #[test]
    fn test_parser_repeat() {
        let g = Grammar::parse(r#"start ::= { "a" }"#).unwrap();
        let mut p = GrammarParser::new(g).unwrap();
        assert!(p.consume("aaaa"));
        assert!(p.is_complete());
    }

    #[test]
    fn test_valid_prefixes() {
        let g = Grammar::parse(r#"start ::= "hello" | "world""#).unwrap();
        let p = GrammarParser::new(g).unwrap();
        let prefixes = p.valid_prefixes();
        assert!(prefixes.contains(&'h'));
        assert!(prefixes.contains(&'w'));
    }
}
