//! After Effects-compatible expressions on the boa JavaScript engine.
//!
//! [`Expressions`] implements [`ExprHost`] so the renderer can evaluate property expressions:
//!
//! ```text
//! let host = effectcraft_expr::Expressions;
//! let mut r = Renderer::new(&project, &NoFootage, RenderOpts::default());
//! r.expr = Some(&host);
//! ```
//!
//! * **Language**: JavaScript plus AE's legacy array maths (`value + [10, 0]`, `[1, 2] * 2`),
//!   implemented by rewriting `+ - * /` into helper calls ([`rewrite`]). The last evaluated
//!   statement is the result (`var x = …; x`, `if/else` blocks).
//! * **Object model** (`prelude.js`): `time`, `value`, `thisComp`, `thisLayer`, `thisProperty`,
//!   `comp(name)`, layer attributes (`index`, `inPoint`, `width`, `transform`, `effect(…)(…)`,
//!   `mask`, `content`, `text.sourceText`, `marker`, `toComp`/`fromComp`/`toWorld`/`fromWorld`,
//!   `sourceRectAtTime`), property methods (`valueAtTime`, `velocityAtTime`, `speedAtTime`, `key`,
//!   `nearestKey`, `numKeys`, `wiggle`, `temporalWiggle`, `smooth`, `loopIn/Out[Duration]`) and the
//!   global helpers (`linear`/`ease`/`easeIn`/`easeOut`, `random`/`gaussRandom`/`seedRandom`/
//!   `noise`, vector maths, `clamp`, `lookAt`, time and colour conversions, `posterizeTime`),
//!   plus `bezier`, a CSS-style cubic-Bezier easing helper that After Effects does not have.
//! * **Determinism**: `wiggle` and `random` are seeded by layer index, property uid (and time /
//!   `seedRandom`), so frames render identically on every thread and platform.
//! * **Runtime**: one boa `Context` per thread with compiled scripts cached by text. Scripts read
//!   the project through memoized host requests (see [`host`]), so nothing borrowed ever enters
//!   the JS heap. Expressions reading each other nest up to [`MAX_DEPTH`] levels; one that needs
//!   its own value fails at once, and one evaluation (reads included) runs at most [`MAX_RUNS`]
//!   scripts for at most [`MAX_TIME`]. Text nested deeper than the parser's stack allows is refused
//!   ([`rewrite::MAX_NESTING`]); a seeded fuzzer (`tests/fuzz.rs`) keeps all of this honest.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

pub mod host;
mod noise;
pub mod rewrite;
mod runtime;
mod sample;

use std::sync::atomic::{AtomicBool, Ordering};

use effectcraft_keyframe::Value;
use effectcraft_project::{ItemId, Layer, LayerId, Project, Property, Uid};
use effectcraft_render::{EvalCtx, ExprHost};
use effectcraft_time::Tick;

use host::{Own, Req, Resolver, prop_dims, value_resp};
use runtime::{Begin, FRAMES, Frame, Owner, RUNS, Run};

/// Maximum nesting of expressions that read other expressions (cycles stop here).
pub const MAX_DEPTH: usize = 16;
/// Maximum script re-runs while answering host requests.
const MAX_PASSES: usize = 2000;
/// Maximum script runs for one outermost evaluation, the expressions it reads included: reads
/// that fan out (an expression reading two values whose expressions each read two more…) grow
/// exponentially with [`MAX_DEPTH`] and would hang the frame.
pub const MAX_RUNS: usize = 20_000;
/// Longest one outermost evaluation may take (its script runs and the expressions it reads),
/// checked between runs and while a script runs: endless or very long loops, and a script that
/// loops a while and then reads many values (re-running the loop once per value), stop here.
/// Native builds only (the web build has no clock here; loops stop at the loop limit there).
pub const MAX_TIME: std::time::Duration = std::time::Duration::from_secs(5);

/// Start the work budget of an outermost evaluation.
fn budget_start() {
    RUNS.with(|r| r.set(0));
    #[cfg(not(target_arch = "wasm32"))]
    runtime::STARTED.with(|s| s.set(Some(std::time::Instant::now())));
}

/// An error once the outermost evaluation has used up its runs or its time.
fn budget_left() -> Result<(), String> {
    if RUNS.with(|r| r.get()) >= MAX_RUNS {
        return Err("Error: expression reads too many other expressions' values (circular or fanning-out references?)".into());
    }
    if runtime::out_of_time() {
        return Err(runtime::TIMED_OUT.into());
    }
    Ok(())
}

/// The expression engine (stateless; runtimes are per thread).
#[derive(Clone, Copy, Debug, Default)]
pub struct Expressions;

/// Per-frame host-request cache guard (dropped at the end of a top-level frame render).
struct FrameReqsGuard {
    previous: std::sync::Mutex<Option<std::collections::HashMap<Req, host::Resp>>>,
}

impl Drop for FrameReqsGuard {
    fn drop(&mut self) {
        let prev = self.previous.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        runtime::FRAME_REQS.with(|c| *c.borrow_mut() = prev);
    }
}

impl ExprHost for Expressions {
    fn eval(&self, ctx: &EvalCtx, layer: &Layer, prop: &Property, value: &Value) -> Result<Value, String> {
        let host = ctx.expr.unwrap_or(self);
        match &prop.expr {
            Some(e) => evaluate(host, ctx, layer, prop, value, &e.text),
            None => Ok(value.clone()),
        }
    }

    fn cycles_through(&self, ctx: &EvalCtx, layer: &Layer, prop: &Property, watched: Uid) -> Option<bool> {
        let watch = Watch { watched, cycle: AtomicBool::new(false), failed: AtomicBool::new(false) };
        // Its own value doesn't matter, only what it asks for on the way.
        let _ = sample::apart(|| watch.eval(ctx, layer, prop, &prop.value_at(layer.layer_time(ctx.time))));
        let cycle = watch.cycle.into_inner();
        (cycle || !watch.failed.into_inner()).then_some(cycle)
    }

    fn eval_text_selector(&self, ctx: &EvalCtx, layer: &Layer, prop: &Property, index: usize, total: usize, selector: [f64; 3]) -> Result<[f64; 3], String> {
        let host = ctx.expr.unwrap_or(self);
        text_selector(host, ctx, layer, prop, [index as f64 + 1.0, total as f64], selector, true)
    }

    fn begin_frame(&self) -> Option<Box<dyn std::any::Any + Send + Sync>> {
        let previous = runtime::FRAME_REQS.with(|c| c.borrow_mut().replace(std::collections::HashMap::new()));
        Some(Box::new(FrameReqsGuard { previous: std::sync::Mutex::new(previous) }))
    }
}

/// A text Expression Selector's amount ([`ExprHost::eval_text_selector`]); other properties'
/// expressions are evaluated through `host`.
fn text_selector(
    host: &dyn ExprHost,
    ctx: &EvalCtx,
    layer: &Layer,
    prop: &Property,
    index_total: [f64; 2],
    selector: [f64; 3],
    prewarm: bool,
) -> Result<[f64; 3], String> {
    let Some(e) = prop.expr.as_ref().filter(|_| prop.has_expression()) else {
        let v = prop.value_at(layer.layer_time(ctx.time)).components();
        return Ok([v.first().copied().unwrap_or(100.0), v.get(1).copied().unwrap_or(100.0), v.get(2).copied().unwrap_or(100.0)]);
    };
    let value = prop.value_at(layer.layer_time(ctx.time));
    let out = evaluate_out(host, ctx, layer, prop, &value, &e.text, TextSelector { index_total, value: selector }, prewarm)?;
    let num = |o: &runtime::Out| match o {
        runtime::Out::Num(x) => Some(*x),
        runtime::Out::Bool(b) => Some(if *b { 100.0 } else { 0.0 }),
        _ => None,
    };
    let r = match &out {
        runtime::Out::Arr(items) => {
            let g = |i: usize| items.get(i).and_then(num).or_else(|| items.first().and_then(num));
            [g(0), g(1), g(2)]
        }
        o => [num(o); 3],
    };
    match r {
        [Some(a), Some(b), Some(c)] if a.is_finite() && b.is_finite() && c.is_finite() => Ok([a, b, c]),
        _ => Err("Error: expression selector amount must be a number or an array of numbers".into()),
    }
}

/// [`Expressions`] that notes when one needs its own value through the property `watched`, and when
/// one stops with an error: who asked for that one gets its keyframed value and goes on.
struct Watch {
    watched: Uid,
    cycle: AtomicBool,
    failed: AtomicBool,
}

impl Watch {
    fn note<T>(&self, done: Result<T, String>) -> Result<T, String> {
        self.failed.fetch_or(done.is_err(), Ordering::Relaxed);
        done
    }

    /// Whether `prop` is asked for while it is being worked out, with `watched` on the way.
    fn look(&self, ctx: &EvalCtx, layer: &Layer, prop: &Property) {
        let cycle = FRAMES.with(|f| {
            let f = f.borrow();
            let owners = f.iter().filter_map(|fr| fr.owner.as_ref());
            let mut since = owners.skip_while(|o| (o.comp, o.layer, o.uid, o.time) != (ctx.comp_id.0, layer.id.0, prop.uid, ctx.time));
            since.any(|o| o.uid == self.watched)
        });
        self.cycle.fetch_or(cycle, Ordering::Relaxed);
    }
}

impl ExprHost for Watch {
    fn eval(&self, ctx: &EvalCtx, layer: &Layer, prop: &Property, value: &Value) -> Result<Value, String> {
        self.look(ctx, layer, prop);
        match &prop.expr {
            Some(e) => {
                let out = evaluate_out(self, ctx, layer, prop, value, &e.text, TextSelector { index_total: [1.0, 1.0], value: [100.0; 3] }, false);
                self.note(out.and_then(|o| runtime::to_value(&o, value)))
            }
            None => Ok(value.clone()),
        }
    }

    fn eval_text_selector(&self, ctx: &EvalCtx, layer: &Layer, prop: &Property, index: usize, total: usize, selector: [f64; 3]) -> Result<[f64; 3], String> {
        self.look(ctx, layer, prop);
        self.note(text_selector(self, ctx, layer, prop, [index as f64 + 1.0, total as f64], selector, false))
    }
}

/// Pops the evaluation frame on every exit path.
struct FrameGuard;
impl Drop for FrameGuard {
    fn drop(&mut self) {
        FRAMES.with(|f| f.borrow_mut().pop());
    }
}

/// Parse a quoted string literal (`"..."` or `'...'`) without escapes, returning `(inner, rest)`.
fn parse_quoted(s: &str) -> Option<(&str, &str)> {
    let q = s.as_bytes().first().copied()?;
    if q != b'"' && q != b'\'' {
        return None;
    }
    let rest = &s[1..];
    let end = rest.bytes().position(|b| b == q)?;
    let inner = &rest[..end];
    if inner.contains('\\') {
        return None;
    }
    Some((inner, &rest[end + 1..]))
}

/// Parse a parenthesised string or integer key `("name")` or `(1)`, returning `(Key, rest)`.
fn parse_call_key(s: &str) -> Option<(host::Key, &str)> {
    let s = s.trim_start().strip_prefix('(')?.trim_start();
    if let Some((name, after)) = parse_quoted(s) {
        let after = after.trim_start().strip_prefix(')')?;
        return Some((host::Key::Name(name.to_string()), after));
    }
    let end = s.bytes().position(|b| !b.is_ascii_digit()).unwrap_or(s.len());
    if end == 0 {
        return None;
    }
    let n: i64 = s[..end].parse().ok()?;
    let after = s[end..].trim_start().strip_prefix(')')?;
    Some((host::Key::Index(n), after))
}

/// Fast path for simple direct property-link expressions (`comp("A").layer("B").effect("C")("D")`,
/// `thisComp.layer("B").effect("C")("D")`, `thisComp.layer("B").transform.position`), avoiding
/// boa JS execution and exception-based restarts while using the exact same `Resolver` & cycle
/// detection. Returns `None` for any expression outside this simple grammar.
fn try_fast_prop_ref(
    host: &dyn ExprHost,
    ctx: &EvalCtx,
    layer: &Layer,
    prop: &Property,
    value: &Value,
    text: &str,
) -> Option<Result<Value, String>> {
    let s = text.trim().trim_end_matches(';').trim();
    let (comp_name, after_comp) = if let Some(rest) = s.strip_prefix("thisComp") {
        (None, rest.trim_start())
    } else {
        let rest = s.strip_prefix("comp")?;
        let (host::Key::Name(cname), after) = parse_call_key(rest)? else { return None };
        (Some(cname), after.trim_start())
    };
    let rest = after_comp.strip_prefix('.')?.trim_start().strip_prefix("layer")?;
    let (layer_key, after_layer) = parse_call_key(rest)?;
    let after_layer = after_layer.trim_start().strip_prefix('.')?.trim_start();
    enum Tail {
        Effect(host::Key, host::Key),
        Transform(&'static str),
    }
    let tail = if let Some(r) = after_layer.strip_prefix("effect") {
        let (ek, r2) = parse_call_key(r)?;
        let r2 = r2.trim_start();
        let r2 = r2.strip_prefix(".param").unwrap_or(r2);
        let (pk, r3) = parse_call_key(r2)?;
        if !r3.trim().is_empty() {
            return None;
        }
        Tail::Effect(ek, pk)
    } else {
        let r = after_layer.strip_prefix("transform.")?;
        let target = match r.trim() {
            "position" => "transform/position",
            "anchorPoint" => "transform/anchor",
            "scale" => "transform/scale",
            "rotation" => "transform/rotation",
            "opacity" => "transform/opacity",
            _ => return None,
        };
        Tail::Transform(target)
    };

    let owner = Owner { comp: ctx.comp_id.0, layer: layer.id.0, uid: prop.uid, time: ctx.time, text: text.to_string() };
    let (depth, cycle) = FRAMES.with(|f| {
        let f = f.borrow();
        (f.len(), f.iter().any(|fr| fr.owner.as_ref() == Some(&owner)))
    });
    if depth == 0 {
        budget_start();
    }
    if cycle {
        return Some(Err("Error: circular expression reference (the expression needs its own value)".into()));
    }
    if depth >= MAX_DEPTH {
        return Some(Err("Error: expressions reference each other too deeply (circular reference?)".into()));
    }
    if let Err(e) = budget_left() {
        return Some(Err(e));
    }
    let eval_ctx = EvalCtx { expr: Some(host), ..*ctx };
    let path = layer.props.path_of(prop.uid).unwrap_or_else(|| format!("@{}", prop.uid));
    let resolver = Resolver { ctx: eval_ctx, own: Own { comp: ctx.comp_id.0, layer, prop, path } };
    let can_cache = ctx.property_overrides.is_empty() && ctx.media_overrides.is_empty() && ctx.reads.is_none();
    let resolve_cached = |req: Req| -> host::Resp {
        if can_cache
            && let Some(hit) = runtime::FRAME_REQS.with(|c| c.borrow().as_ref().and_then(|m| m.get(&req).cloned()))
        {
            return hit;
        }
        let resp = resolver.resolve(&req);
        if can_cache && (!matches!(req, Req::Value { .. }) || depth == 0) {
            runtime::FRAME_REQS.with(|c| {
                if let Some(m) = c.borrow_mut().as_mut()
                    && m.len() < 16_384
                {
                    m.insert(req, resp.clone());
                }
            });
        }
        resp
    };
    FRAMES.with(|f| f.borrow_mut().push(Frame { owner: Some(owner), use_frame_reqs: can_cache, ..Frame::default() }));
    let _guard = FrameGuard;

    let comp_id = match comp_name {
        None => ctx.comp_id.0,
        Some(name) => match resolve_cached(Req::CompByName { name }) {
            host::Resp::Num(n) => n as u64,
            _ => return None,
        },
    };
    let target_layer = match resolve_cached(Req::LayerLookup { comp: comp_id, key: layer_key }) {
        host::Resp::Num(n) => n as u64,
        _ => return None,
    };
    let prop_path = match tail {
        Tail::Transform(p) => p.to_string(),
        Tail::Effect(ek, pk) => {
            let eff_path = match resolve_cached(Req::Child { comp: comp_id, layer: target_layer, group: "effects".into(), key: ek }) {
                host::Resp::List(v) => match v.first() {
                    Some(host::Resp::Str(p)) => p.clone(),
                    _ => return None,
                },
                _ => return None,
            };
            match resolve_cached(Req::Child { comp: comp_id, layer: target_layer, group: eff_path, key: pk }) {
                host::Resp::List(v) => match (v.first(), v.get(1)) {
                    (Some(host::Resp::Str(p)), Some(host::Resp::Bool(false))) => p.clone(),
                    _ => return None,
                },
                _ => return None,
            }
        }
    };
    let resp = resolve_cached(Req::Value { comp: comp_id, layer: target_layer, path: prop_path, t: host::secs(ctx.time.seconds()), pre: false });
    fn resp_to_out(r: &host::Resp) -> Option<runtime::Out> {
        Some(match r {
            host::Resp::Null => runtime::Out::Null,
            host::Resp::Bool(b) => runtime::Out::Bool(*b),
            host::Resp::Num(n) => runtime::Out::Num(*n),
            host::Resp::Str(s) => runtime::Out::Str(s.clone()),
            host::Resp::List(items) => runtime::Out::Arr(items.iter().map(resp_to_out).collect::<Option<Vec<_>>>()?),
        })
    }
    let out = resp_to_out(&resp)?;
    Some(runtime::to_value(&out, value))
}

/// Zero-restart dependency template recorded per expression so subsequent frames resolve its
/// host requests up front in a single pass instead of throwing `PENDING` and re-running Boa.
#[derive(Clone, Copy)]
enum DepTime {
    Current,
    Fixed,
}

#[derive(Clone)]
struct DepReq {
    req: Req,
    time: Option<DepTime>,
}

impl DepReq {
    fn from_req(req: &Req, cur_t: host::Secs) -> Option<Self> {
        // Never pre-warm pixel sampling (`sampleImage`).
        if matches!(req, Req::Sample { .. }) {
            return None;
        }
        let time = match req {
            Req::Value { t, .. } | Req::Xform { t, .. } | Req::SourceRect { t, .. } | Req::SourceTime { t, .. } | Req::Doc { t, .. } | Req::DocLayout { t, .. } => {
                Some(if *t == cur_t { DepTime::Current } else { DepTime::Fixed })
            }
            _ => None,
        };
        Some(Self { req: req.clone(), time })
    }

    fn instantiate(&self, cur_t: host::Secs) -> Req {
        let Some(DepTime::Current) = self.time else {
            return self.req.clone();
        };
        match &self.req {
            Req::Value { comp, layer, path, pre, .. } => Req::Value { comp: *comp, layer: *layer, path: path.clone(), t: cur_t, pre: *pre },
            Req::Xform { comp, layer, .. } => Req::Xform { comp: *comp, layer: *layer, t: cur_t },
            Req::SourceRect { comp, layer, extents, .. } => Req::SourceRect { comp: *comp, layer: *layer, t: cur_t, extents: *extents },
            Req::SourceTime { comp, layer, .. } => Req::SourceTime { comp: *comp, layer: *layer, t: cur_t },
            Req::Doc { comp, layer, path, pre, .. } => Req::Doc { comp: *comp, layer: *layer, path: path.clone(), t: cur_t, pre: *pre },
            Req::DocLayout { comp, layer, path, pre, .. } => Req::DocLayout { comp: *comp, layer: *layer, path: path.clone(), t: cur_t, pre: *pre },
            other => other.clone(),
        }
    }
}

#[derive(Clone, PartialEq)]
struct BeginSig {
    time: Option<u64>,
    value: host::Resp,
    index: u64,
    frame_duration: u64,
    text_sel: [u64; 2],
    selector: [u64; 3],
}

#[derive(Clone)]
struct CachedExprResult {
    sig: BeginSig,
    deps: Vec<(DepReq, host::Resp)>,
    result: runtime::Out,
}

thread_local! {
    static EXPR_DEPS: std::cell::RefCell<std::collections::HashMap<(u64, u64, Uid, u64), Vec<DepReq>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
    static EXPR_RESULTS: std::cell::RefCell<std::collections::HashMap<(u64, u64, Uid, u64), CachedExprResult>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Conservative identifier scan: returns `(cacheable, uses_time)`.
/// Any script touching non-deterministic or time-seeded APIs is marked uncacheable; any script
/// referencing `time` or time-relative methods pins `begin.time` in its cache signature.
fn expr_purity(text: &str) -> (bool, bool) {
    let mut uses_time = false;
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' || b == b'$' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$') {
                i += 1;
            }
            match &text[start..i] {
                "Date" | "random" | "gaussRandom" | "seedRandom" | "wiggle" | "temporalWiggle" | "noise" | "sampleImage" | "posterizeTime" | "eval"
                | "Function" => return (false, true),
                "time" | "sourceTime" | "velocity" | "speed" | "velocityAtTime" | "speedAtTime" | "smooth" | "loopIn" | "loopOut" | "loopInDuration"
                | "loopOutDuration" | "key" | "nearestKey" | "numKeys" => uses_time = true,
                _ => {}
            }
        } else {
            i += 1;
        }
    }
    (true, uses_time)
}

fn text_hash(s: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

/// Evaluate `text` as the expression of `prop` on `layer` at `ctx.time`, given its keyframed
/// `value`. Other properties' expressions are evaluated through `host`.
pub fn evaluate(host: &dyn ExprHost, ctx: &EvalCtx, layer: &Layer, prop: &Property, value: &Value, text: &str) -> Result<Value, String> {
    if let Some(res) = try_fast_prop_ref(host, ctx, layer, prop, value, text) {
        return res;
    }
    let out = evaluate_out(host, ctx, layer, prop, value, text, TextSelector { index_total: [1.0, 1.0], value: [100.0; 3] }, true)?;
    runtime::to_value(&out, value)
}

/// Expression Selector state: `[textIndex, textTotal]` and `selectorValue`.
struct TextSelector {
    index_total: [f64; 2],
    value: [f64; 3],
}

/// Run an expression and return the raw script result.
#[allow(clippy::too_many_arguments)]
fn evaluate_out(
    host: &dyn ExprHost,
    ctx: &EvalCtx,
    layer: &Layer,
    prop: &Property,
    value: &Value,
    text: &str,
    text_selector: TextSelector,
    prewarm: bool,
) -> Result<runtime::Out, String> {
    let TextSelector { index_total: text_sel, value: selector } = text_selector;
    let owner = Owner { comp: ctx.comp_id.0, layer: layer.id.0, uid: prop.uid, time: ctx.time, text: text.to_string() };
    let (depth, cycle) = FRAMES.with(|f| {
        let f = f.borrow();
        (f.len(), f.iter().any(|fr| fr.owner.as_ref() == Some(&owner)))
    });
    if depth == 0 {
        budget_start();
    }
    if cycle {
        // Needs its own result: fails at once (the reader falls back to the keyframed value)
        // instead of nesting to `MAX_DEPTH` once per read on the way.
        return Err("Error: circular expression reference (the expression needs its own value)".into());
    }
    if depth >= MAX_DEPTH {
        return Err("Error: expressions reference each other too deeply (circular reference?)".into());
    }
    budget_left()?;
    let ctx = EvalCtx {
        project: ctx.project,
        comp_id: ctx.comp_id,
        comp: ctx.comp,
        time: ctx.time,
        expr: Some(host),
        footage: ctx.footage,
        property_overrides: ctx.property_overrides,
        media_overrides: ctx.media_overrides,
        reads: ctx.reads,
        fonts: None,
        cancel: None,
    };
    let comp = ctx.comp_id.0;
    let path = layer.props.path_of(prop.uid).unwrap_or_else(|| format!("@{}", prop.uid));
    let resolver = Resolver { ctx, own: Own { comp, layer, prop, path: path.clone() } };
    let current = value_resp(value, prop_dims(layer, prop));
    let begin = Begin {
        time: ctx.time.seconds(),
        value: &current,
        comp,
        layer: layer.id.0,
        path: &path,
        uid: prop.uid,
        index: ctx.comp.index_of(layer.id).unwrap_or(0) as f64,
        frame_duration: ctx.comp.frame_duration().seconds(),
        text_sel,
        selector,
        evaluation: runtime::EVALUATIONS.with(|e| {
            e.set(e.get().wrapping_add(1));
            f64::from(e.get())
        }),
    };
    // Answer the requests nearly every expression makes up front.
    let can_use_frame_reqs = ctx.property_overrides.is_empty() && ctx.media_overrides.is_empty() && ctx.reads.is_none();
    let mut frame = Frame { owner: Some(owner), use_frame_reqs: can_use_frame_reqs, ..Frame::default() };
    for req in [Req::CompInfo { comp }, Req::LayerInfo { comp, layer: layer.id.0 }, Req::PropInfo { comp, layer: layer.id.0, path: path.clone() }] {
        let r = if can_use_frame_reqs
            && let Some(hit) = runtime::FRAME_REQS.with(|c| c.borrow().as_ref().and_then(|m| m.get(&req).cloned()))
        {
            hit
        } else {
            let r = resolver.resolve(&req);
            if can_use_frame_reqs {
                runtime::FRAME_REQS.with(|c| {
                    if let Some(m) = c.borrow_mut().as_mut()
                        && m.len() < 16_384
                    {
                        m.insert(req.clone(), r.clone());
                    }
                });
            }
            r
        };
        frame.memo.insert(req, r);
    }
    FRAMES.with(|f| f.borrow_mut().push(frame));
    let _guard = FrameGuard;
    let cur_t = host::secs(begin.time);
    let dep_key = (comp, layer.id.0, prop.uid, text_hash(text));
    let prewarm = prewarm && runtime::FRAME_REQS.with(|c| c.borrow().is_some());
    let (expr_cacheable, uses_time) = if prewarm { expr_purity(text) } else { (false, true) };
    let begin_sig = expr_cacheable.then(|| BeginSig {
        time: uses_time.then_some(cur_t),
        value: current.clone(),
        index: begin.index.to_bits(),
        frame_duration: begin.frame_duration.to_bits(),
        text_sel: [begin.text_sel[0].to_bits(), begin.text_sel[1].to_bits()],
        selector: [begin.selector[0].to_bits(), begin.selector[1].to_bits(), begin.selector[2].to_bits()],
    });
    let resolve_dep = |req: &Req| -> host::Resp {
        if can_use_frame_reqs
            && let Some(hit) = runtime::FRAME_REQS.with(|c| c.borrow().as_ref().and_then(|m| m.get(req).cloned()))
        {
            return hit;
        }
        let r = resolver.resolve(req);
        if can_use_frame_reqs && (!matches!(req, Req::Value { .. }) || depth == 0) {
            runtime::FRAME_REQS.with(|c| {
                if let Some(map) = c.borrow_mut().as_mut()
                    && map.len() < 16_384
                {
                    map.insert(req.clone(), r.clone());
                }
            });
        }
        r
    };
    if let Some(sig) = &begin_sig
        && let Some(cached) = EXPR_RESULTS.with(|c| c.borrow().get(&dep_key).cloned())
    {
        let mut all_match = cached.sig == *sig;
        for (dep, saved) in &cached.deps {
            let req = dep.instantiate(cur_t);
            let cur_resp = if let Some(existing) = FRAMES.with(|f| f.borrow().get(depth).and_then(|fr| fr.memo.get(&req).cloned())) {
                existing
            } else {
                let r = resolve_dep(&req);
                FRAMES.with(|f| f.borrow_mut().get_mut(depth).map(|fr| fr.memo.insert(req.clone(), r.clone())));
                r
            };
            if cur_resp != *saved {
                all_match = false;
            }
        }
        if all_match {
            return Ok(cached.result);
        }
    }
    if prewarm {
        let cached_deps = EXPR_DEPS.with(|d| d.borrow().get(&dep_key).cloned());
        if let Some(deps) = cached_deps {
            for dep in deps {
                let req = dep.instantiate(cur_t);
                let already = FRAMES.with(|f| f.borrow().get(depth).is_some_and(|fr| fr.memo.contains_key(&req)));
                if already {
                    continue;
                }
                let r = resolve_dep(&req);
                FRAMES.with(|f| f.borrow_mut().get_mut(depth).map(|fr| fr.memo.insert(req, r)));
            }
        }
    }
    let mut new_deps: Vec<DepReq> = Vec::new();
    for _ in 0..MAX_PASSES {
        if ctx.cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err("Error: evaluation cancelled".into());
        }
        budget_left()?;
        RUNS.with(|r| r.set(r.get().saturating_add(1)));
        match runtime::run(text, &begin) {
            Run::Done(r) => {
                if prewarm && !new_deps.is_empty() && r.is_ok() {
                    EXPR_DEPS.with(|d| {
                        let mut map = d.borrow_mut();
                        if map.len() >= 4096 && !map.contains_key(&dep_key) {
                            map.clear();
                        }
                        let entry = map.entry(dep_key).or_default();
                        for dep in new_deps {
                            if entry.len() >= 32 {
                                break;
                            }
                            if !entry.iter().any(|e| e.req == dep.req) {
                                entry.push(dep);
                            }
                        }
                    });
                }
                if let (Some(sig), Ok(out)) = (begin_sig, &r) {
                    let record = FRAMES.with(|f| {
                        let f = f.borrow();
                        let fr = f.get(depth)?;
                        if fr.uncacheable || fr.accessed.len() >= 64 {
                            return None;
                        }
                        let mut deps = Vec::with_capacity(fr.accessed.len());
                        for req in &fr.accessed {
                            let dep = DepReq::from_req(req, cur_t)?;
                            let resp = fr.memo.get(req)?.clone();
                            deps.push((dep, resp));
                        }
                        Some(deps)
                    });
                    if let Some(deps) = record {
                        EXPR_RESULTS.with(|c| {
                            let mut map = c.borrow_mut();
                            if map.len() >= 4096 && !map.contains_key(&dep_key) {
                                map.clear();
                            }
                            map.insert(dep_key, CachedExprResult { sig, deps, result: out.clone() });
                        });
                    }
                }
                return r;
            }
            Run::Pending => {
                let misses = FRAMES.with(|f| f.borrow_mut().get_mut(depth).map(|fr| std::mem::take(&mut fr.misses)).unwrap_or_default());
                for m in misses {
                    if prewarm
                        && new_deps.len() < 32
                        && let Some(dep) = DepReq::from_req(&m, cur_t)
                    {
                        new_deps.push(dep);
                    }
                    // May evaluate other expressions (nested frames above ours).
                    let r = resolver.resolve(&m);
                    if can_use_frame_reqs && !matches!(m, Req::Sample { .. }) && (!matches!(m, Req::Value { .. }) || depth == 0) {
                        runtime::FRAME_REQS.with(|c| {
                            if let Some(map) = c.borrow_mut().as_mut()
                                && map.len() < 16_384
                            {
                                map.insert(m.clone(), r.clone());
                            }
                        });
                    }
                    FRAMES.with(|f| f.borrow_mut().get_mut(depth).map(|fr| fr.memo.insert(m, r)));
                }
            }
        }
    }
    Err("Error: expression needs too many property reads".into())
}

/// Evaluate `text` as if it were the expression on the property at `path` (e.g.
/// `transform/rotation`) of `layer` in `comp`, at comp time `t` seconds. Other properties'
/// expressions are evaluated too.
pub fn eval_standalone(project: &Project, comp: ItemId, layer: LayerId, path: &str, text: &str, t: f64) -> Result<Value, String> {
    let c = project.comp(comp).ok_or("no such comp")?;
    let l = c.layer(layer).ok_or("no such layer")?;
    let prop = l.props.prop(path).ok_or_else(|| format!("no property at {path}"))?;
    let ctx = EvalCtx::new(project, comp, c, Tick::from_seconds_f64(t));
    let value = prop.value_at(l.layer_time(ctx.time));
    evaluate(&Expressions, &ctx, l, prop, &value, text)
}

/// Evaluate the expression stored on the property at `path`, reporting errors (the renderer
/// silently falls back to the keyframed value instead).
pub fn eval_property(project: &Project, comp: ItemId, layer: LayerId, path: &str, t: f64) -> Result<Value, String> {
    let c = project.comp(comp).ok_or("no such comp")?;
    let l = c.layer(layer).ok_or("no such layer")?;
    let prop = l.props.prop(path).ok_or_else(|| format!("no property at {path}"))?;
    let ctx = EvalCtx::new(project, comp, c, Tick::from_seconds_f64(t));
    let value = prop.value_at(l.layer_time(ctx.time));
    match &prop.expr {
        Some(e) if prop.has_expression() => evaluate(&Expressions, &ctx, l, prop, &value, &e.text),
        _ => Ok(value),
    }
}

/// Syntax-check an expression (after the array-maths rewrite) without evaluating it.
pub fn check_syntax(text: &str) -> Result<(), String> {
    rewrite::check_nesting(text)?;
    runtime::check(text)
}

#[cfg(test)]
mod tests;
