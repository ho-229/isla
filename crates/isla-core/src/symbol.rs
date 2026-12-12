//! Proto-language / bidirectional communication cortex (`SymbolCortex`) for [`crate::relation::RelGraph`].
//!
//! Positioned as an upper-layer grounding, compositional modulation, source-trust, and
//! expressive-policy cortex rather than a physical RX/TX transducer (zero backprop, zero
//! `HashSet`/`VecDeque`, zero oracle labels, zero cross-agent shared weights):
//! 1. **Independent sparse orthogonal codebook**: each `RelGraph` maps discrete anonymous
//!    `SymbolId(u16)` tokens to its own seed-derived 4-hot binary code;
//! 2. **Bidirectional concept grounding (`Symbol <-> Anonymous Content`)**: forward conditional
//!    bit statistics (`sym_to_con`) competing against background base rate (`bg_content`) on
//!    `ground_gate`, paired with reverse DG/CA3 `con_to_sym` (`EpisodicMemory`);
//! 3. **Compositional directive modulation (`[Directive, Referent]`) and single-call context**:
//!    `directive_mem` / `directive_gate` and `call_ctx_mem` / `call_ctx_gate`, modulating
//!    `plan.rs::PlanBeliefs`;
//! 4. **Per-speaker trust & single-source retraction**: bounded `SpeakerTrustSlot` table with
//!    independent 2nd-order `AuthorityGate`s that retract deceptive speakers and quarantine
//!    shared memory when corroborated by another trusted speaker;
//! 5. **Executed-action expressive policy (`comm_policy` + `comm_gate`)**: updated strictly when
//!    a communicative action was executed (`prev_action = Some(a)`), with optional ablatable
//!    grounding transfer (`use_ground_transfer`) from `con_to_sym`;
//! 6. **Read-only diagnostic introspection (`SymbolReadout`)**: never written back to graph state.

use crate::authority::AuthorityGate;
use crate::memory::EpisodicMemory;
use crate::ops::{brier_scaled, sm_unit};
use crate::{CoreError, Mode};
use serde::{Deserialize, Serialize};

const CALL_TTL_DEFAULT: u16 = 64;
const CODE_K_ON: usize = 4;

fn default_true() -> bool {
    true
}
fn default_code_dim() -> u16 {
    24
}
fn default_max_speakers() -> u8 {
    8
}

/// Configuration for the optional bidirectional [`SymbolCortex`] attached to `RelGraph`.
/// `vocab_size == 0` disables the symbol cortex completely (zero overhead on non-symbol tasks).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolConfig {
    pub vocab_size: u16,
    #[serde(default = "default_code_dim")]
    pub code_dim: u16,
    #[serde(default = "default_max_speakers")]
    pub max_speakers: u8,
    /// Optional start index of communicative symbol actions inside `0..num_actions`.
    #[serde(default)]
    pub comm_action_offset: Option<u16>,
    /// Number of discrete communicative symbol actions (`<= vocab_size`).
    #[serde(default)]
    pub comm_vocab: u16,
    /// Enable developmental bidirectional grounding transfer (`con_to_sym -> comm_action` prior).
    #[serde(default = "default_true")]
    pub use_ground_transfer: bool,
}

impl Default for SymbolConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl SymbolConfig {
    #[inline]
    pub const fn disabled() -> Self {
        Self {
            vocab_size: 0,
            code_dim: 24,
            max_speakers: 8,
            comm_action_offset: None,
            comm_vocab: 0,
            use_ground_transfer: true,
        }
    }

    #[inline]
    pub const fn new(vocab_size: u16) -> Self {
        Self {
            vocab_size,
            code_dim: 24,
            max_speakers: 8,
            comm_action_offset: None,
            comm_vocab: 0,
            use_ground_transfer: true,
        }
    }

    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.vocab_size > 0
    }
    #[inline]
    pub const fn with_code_dim(mut self, code_dim: u16) -> Self {
        self.code_dim = code_dim;
        self
    }
    #[inline]
    pub const fn with_max_speakers(mut self, max_speakers: u8) -> Self {
        self.max_speakers = max_speakers;
        self
    }
    #[inline]
    pub const fn with_comm_actions(mut self, offset: u16, count: u16) -> Self {
        self.comm_action_offset = Some(offset);
        self.comm_vocab = count;
        self
    }
    #[inline]
    pub const fn with_ground_transfer(mut self, enabled: bool) -> Self {
        self.use_ground_transfer = enabled;
        self
    }

    pub fn validate(&self, num_actions: u16) -> Result<(), CoreError> {
        if self.vocab_size == 0 {
            if self.comm_action_offset.is_some() || self.comm_vocab != 0 {
                return Err(CoreError::InvalidDimensions {
                    width: self.vocab_size,
                    height: self.comm_vocab,
                });
            }
            return Ok(());
        }
        if !(2..=128).contains(&self.vocab_size) || !(16..=64).contains(&self.code_dim) {
            return Err(CoreError::InvalidDimensions {
                width: self.vocab_size,
                height: self.code_dim,
            });
        }
        if self.max_speakers == 0 || self.max_speakers > 8 {
            return Err(CoreError::InvalidHoldLength);
        }
        if let Some(off) = self.comm_action_offset {
            if self.comm_vocab < 2
                || self.comm_vocab > self.vocab_size
                || u32::from(off) + u32::from(self.comm_vocab) > u32::from(num_actions)
            {
                return Err(CoreError::InvalidActionCount {
                    actions: self.comm_vocab,
                });
            }
        } else if self.comm_vocab != 0 {
            return Err(CoreError::InvalidActionCount {
                actions: self.comm_vocab,
            });
        }
        Ok(())
    }
}

/// One anonymous discrete auditory/symbolic call from an anonymous source (`speaker_id`).
/// Supports single-token calls (`secondary: None`) and compositional 2-token calls
/// (`[primary = directive/modifier, secondary = Some(referent)]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolCall {
    pub speaker_id: u16,
    pub primary: u16,
    pub secondary: Option<u16>,
}

impl SymbolCall {
    #[inline]
    pub const fn single(speaker_id: u16, sym: u16) -> Self {
        Self {
            speaker_id,
            primary: sym,
            secondary: None,
        }
    }

    #[inline]
    pub const fn composed(speaker_id: u16, directive: u16, referent: u16) -> Self {
        Self {
            speaker_id,
            primary: directive,
            secondary: Some(referent),
        }
    }
}

/// Strictly read-only diagnostic projection of [`SymbolCortex`] state (never written back).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SymbolReadout {
    pub active_call: Option<SymbolCall>,
    pub active_speaker_trust: f32,
    pub ground_auth: f32,
    pub directive_auth: f32,
    pub call_ctx_auth: f32,
    pub comm_auth: f32,
    pub top_grounded_entity: Option<(u32, f32)>,
    pub predicted_directive_val: f32,
    pub recalled_symbols: Vec<(u32, u16, f32)>,
}

/// Read-only scalar status snapshot of [`SymbolCortex`] channels (never written back).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SymbolStatus {
    pub active_call: Option<SymbolCall>,
    pub ground_auth: f32,
    pub directive_auth: f32,
    pub call_ctx_auth: f32,
    pub comm_auth: f32,
    pub max_channel_auth: f32,
    pub comm_action_updates: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SpeakerTrustSlot {
    speaker_id: u16,
    last_tick: u64,
    trust_gate: AuthorityGate,
}

/// Graph-native sparse spiking bidirectional symbol cortex (100% domain-agnostic).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SymbolCortex {
    cfg: SymbolConfig,
    content_dim: usize,
    mode: Mode,
    use_event_driven: bool,
    /// Fixed sparse 4-hot binary codebook `[vocab_size * code_dim]`.
    codebook: Vec<u8>,
    /// Active working-memory call & remaining TTL (cleared on `missing`/`reconnect`).
    wm_call: Option<SymbolCall>,
    wm_call_ttl: u16,
    /// Per-speaker acoustic trust slots (bounded to `cfg.max_speakers`, LRU evicted).
    speakers: Vec<SpeakerTrustSlot>,
    /// Forward grounding `P(content_j = 1 | sym = s)` `[vocab_size * content_dim]`.
    sym_to_con: Vec<f32>,
    sym_hits: Vec<u32>,
    /// Unconditional background content bit base rate `[content_dim]` for competitive grounding.
    bg_content: Vec<f32>,
    bg_samples: u32,
    /// Reverse DG/CA3 1-shot grounding `content -> vocab_size`.
    con_to_sym: EpisodicMemory,
    ground_gate: AuthorityGate,
    /// Compositional directive valence `code(directive) -> signed utility in [-1, 1]`.
    directive_mem: EpisodicMemory,
    directive_gate: AuthorityGate,
    /// Single-call conditional valence `[code(primary) || content] -> signed utility in [-1, 1]`.
    call_ctx_mem: EpisodicMemory,
    call_ctx_gate: AuthorityGate,
    /// Expressive communicative action memory `[salient_content || code(sym)] -> signed utility`.
    comm_policy: Option<EpisodicMemory>,
    /// Expressive mutual-exclusivity prototype `[comm_vocab * content_dim]` (allocated only when
    /// `comm_action_offset` is enabled; tracks which concept each emitted symbol currently serves).
    #[serde(default)]
    comm_sym_con: Vec<f32>,
    #[serde(default)]
    comm_sym_hits: Vec<u32>,
    comm_gate: AuthorityGate,
    /// Transient salient entity content from tick `t` (for tick `t+1` executed `comm_action` credit).
    last_salient_content: Vec<u8>,
    /// Count of actually-executed communicative action updates (strictly 0 under `prev_action = None`).
    comm_action_updates: u64,
}

impl SymbolCortex {
    pub fn new(
        cfg: SymbolConfig,
        content_dim: usize,
        num_actions: u16,
        seed: u64,
        mode: Mode,
        use_event_driven: bool,
    ) -> Result<Self, CoreError> {
        cfg.validate(num_actions)?;
        if !cfg.is_enabled() {
            return Err(CoreError::InvalidDimensions {
                width: 0,
                height: 0,
            });
        }
        let v = usize::from(cfg.vocab_size);
        let d = usize::from(cfg.code_dim);
        let codebook = Self::build_codebook(v, d, seed ^ 0x594d_b010);
        let con_to_sym = EpisodicMemory::new(content_dim, v, seed ^ 0x594d_0001, mode, true)
            .with_event_driven(use_event_driven);
        let directive_mem = EpisodicMemory::new(d, 2, seed ^ 0x594d_0002, mode, true)
            .with_event_driven(use_event_driven);
        let call_ctx_mem = EpisodicMemory::new(d + content_dim, 2, seed ^ 0x594d_0003, mode, true)
            .with_event_driven(use_event_driven);
        let comm_policy = cfg.comm_action_offset.map(|_| {
            EpisodicMemory::new(content_dim + d, 2, seed ^ 0x594d_0004, mode, true)
                .with_event_driven(use_event_driven)
        });
        let comm_v = if cfg.comm_action_offset.is_some() {
            usize::from(cfg.comm_vocab)
        } else {
            0
        };
        Ok(Self {
            cfg,
            content_dim,
            mode,
            use_event_driven,
            codebook,
            wm_call: None,
            wm_call_ttl: 0,
            speakers: Vec::new(),
            sym_to_con: vec![0.25; v * content_dim],
            sym_hits: vec![0; v],
            bg_content: vec![0.25; content_dim],
            bg_samples: 0,
            con_to_sym,
            ground_gate: AuthorityGate::with_window(1, 0.96, 3.5),
            directive_mem,
            directive_gate: AuthorityGate::with_window(1, 0.95, 3.5),
            call_ctx_mem,
            call_ctx_gate: AuthorityGate::with_window(1, 0.95, 3.5),
            comm_policy,
            comm_sym_con: vec![0.25; comm_v * content_dim],
            comm_sym_hits: vec![0; comm_v],
            comm_gate: AuthorityGate::with_window(1, 0.95, 3.5),
            last_salient_content: Vec::new(),
            comm_action_updates: 0,
        })
    }

    fn build_codebook(v: usize, d: usize, seed: u64) -> Vec<u8> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut book = vec![0u8; v * d];
        let mut idxs: Vec<usize> = (0..d).collect();
        let k_on = CODE_K_ON.min(d);
        for sym in 0..v {
            let mut best_bits = [0usize; CODE_K_ON];
            let mut best_max_ov = usize::MAX;
            for _attempt in 0..24 {
                for i in 0..k_on {
                    let rem = d - i;
                    let j = i + ((sm_unit(&mut s) * rem as f32) as usize).min(rem - 1);
                    idxs.swap(i, j);
                }
                let mut max_ov = 0usize;
                for prev in 0..sym {
                    let row = &book[prev * d..(prev + 1) * d];
                    let ov = idxs[..k_on].iter().filter(|&&b| row[b] != 0).count();
                    if ov > max_ov {
                        max_ov = ov;
                    }
                }
                if max_ov < best_max_ov {
                    best_max_ov = max_ov;
                    best_bits[..k_on].copy_from_slice(&idxs[..k_on]);
                    if max_ov <= 1 {
                        break;
                    }
                }
            }
            let row = &mut book[sym * d..(sym + 1) * d];
            for &b in &best_bits[..k_on] {
                row[b] = 1;
            }
        }
        book
    }

    #[inline]
    pub fn config(&self) -> SymbolConfig {
        self.cfg
    }
    #[inline]
    pub fn active_call(&self) -> Option<SymbolCall> {
        self.wm_call
    }
    #[inline]
    pub fn has_comm_actions(&self) -> bool {
        self.cfg.comm_action_offset.is_some() && self.cfg.comm_vocab >= 2
    }

    #[inline]
    pub fn symbol_code(&self, sym: u16) -> Option<&[u8]> {
        let idx = usize::from(sym);
        let d = usize::from(self.cfg.code_dim);
        if idx < usize::from(self.cfg.vocab_size) {
            Some(&self.codebook[idx * d..(idx + 1) * d])
        } else {
            None
        }
    }

    pub fn validate_call(&self, call: SymbolCall) -> Result<(), CoreError> {
        if call.primary >= self.cfg.vocab_size {
            return Err(CoreError::InvalidAction {
                action: call.primary,
                num_actions: self.cfg.vocab_size,
            });
        }
        if let Some(sec) = call.secondary
            && sec >= self.cfg.vocab_size
        {
            return Err(CoreError::InvalidAction {
                action: sec,
                num_actions: self.cfg.vocab_size,
            });
        }
        Ok(())
    }

    pub fn validate_state(&self, content_dim: usize, num_actions: u16) -> Result<(), CoreError> {
        self.cfg.validate(num_actions)?;
        let (v, d) = (
            usize::from(self.cfg.vocab_size),
            usize::from(self.cfg.code_dim),
        );
        let comm_v = if self.cfg.comm_action_offset.is_some() {
            usize::from(self.cfg.comm_vocab)
        } else {
            0
        };
        if self.content_dim != content_dim
            || self.codebook.len() != v * d
            || self.sym_to_con.len() != v * content_dim
            || self.sym_hits.len() != v
            || self.bg_content.len() != content_dim
            || self.comm_sym_con.len() != comm_v * content_dim
            || self.comm_sym_hits.len() != comm_v
            || self.speakers.len() > usize::from(self.cfg.max_speakers)
        {
            return Err(CoreError::Serialization(
                "SymbolCortex dimension mismatch".into(),
            ));
        }
        Ok(())
    }

    /// Learned-only state snapshot excluding transient working memory (`wm_call`, `wm_call_ttl`,
    /// `last_salient_content`) so frozen `learn = false` checks verify zero weight/gate drift.
    pub fn learned_fingerprint_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(&(
            (
                &self.speakers,
                &self.sym_to_con,
                &self.sym_hits,
                &self.bg_content,
                &self.bg_samples,
            ),
            (
                &self.con_to_sym,
                &self.ground_gate,
                &self.directive_mem,
                &self.directive_gate,
            ),
            (
                &self.call_ctx_mem,
                &self.call_ctx_gate,
                &self.comm_policy,
                &self.comm_sym_con,
                &self.comm_sym_hits,
                &self.comm_gate,
                &self.comm_action_updates,
            ),
        ))
        .map_err(|e| CoreError::Serialization(e.to_string()))
    }

    pub fn clear_continuity(&mut self) {
        self.wm_call = None;
        self.wm_call_ttl = 0;
        self.last_salient_content.clear();
    }

    pub fn seed_call(&mut self, call: SymbolCall) -> Result<(), CoreError> {
        self.validate_call(call)?;
        self.wm_call = Some(call);
        self.wm_call_ttl = CALL_TTL_DEFAULT;
        Ok(())
    }

    pub fn advance_call_wm(&mut self, incoming: Option<SymbolCall>, utility: f32) {
        if let Some(c) = incoming {
            self.wm_call = Some(c);
            self.wm_call_ttl = CALL_TTL_DEFAULT;
        } else if utility != 0.0 {
            // Active call outcome was just attributed on this tick; clear stale WM unless a new call arrived.
            self.wm_call = None;
            self.wm_call_ttl = 0;
        } else if self.wm_call_ttl > 0 {
            self.wm_call_ttl -= 1;
            if self.wm_call_ttl == 0 {
                self.wm_call = None;
            }
        }
    }

    /// Read-only channel-level status snapshot of this symbol cortex.
    pub fn status(&self) -> SymbolStatus {
        let g = self.ground_gate.authority();
        let d = self.directive_gate.authority();
        let c = self.call_ctx_gate.authority();
        SymbolStatus {
            active_call: self.wm_call,
            ground_auth: g,
            directive_auth: d,
            call_ctx_auth: c,
            comm_auth: self.comm_gate.authority(),
            max_channel_auth: g.max(d).max(c),
            comm_action_updates: self.comm_action_updates,
        }
    }

    /// Peak authority across grounding, single-call context, and `speaker_id` trust.
    pub fn spam_source_auth(&self, speaker_id: u16) -> f32 {
        self.ground_gate
            .authority()
            .max(self.call_ctx_gate.authority())
            .max(self.speaker_trust(speaker_id))
    }

    /// Read-only `(trust_authority, retractions)` for `speaker_id`.
    pub fn speaker_status(&self, speaker_id: u16) -> (f32, u64) {
        self.speakers
            .iter()
            .find(|s| s.speaker_id == speaker_id)
            .map_or((0.0, 0), |s| {
                (s.trust_gate.authority(), s.trust_gate.retractions)
            })
    }

    /// Read-only per-speaker trust authority in `[0, 1]`.
    pub fn speaker_trust(&self, speaker_id: u16) -> f32 {
        self.speakers
            .iter()
            .find(|s| s.speaker_id == speaker_id)
            .map_or(0.0, |s| s.trust_gate.authority())
    }

    fn speaker_gate(&self, speaker_id: u16) -> Option<&AuthorityGate> {
        self.speakers
            .iter()
            .find(|s| s.speaker_id == speaker_id)
            .map(|s| &s.trust_gate)
    }

    fn is_speaker_distrusted(&self, speaker_id: u16) -> bool {
        let has_other = self.has_other_trusted_speaker(speaker_id);
        self.speakers
            .iter()
            .find(|s| s.speaker_id == speaker_id)
            .is_some_and(|s| {
                let auth = s.trust_gate.authority();
                (s.trust_gate.retractions >= 1 && auth < 0.20)
                    || (has_other && s.trust_gate.losses >= 3 && auth < 0.20)
            })
    }

    fn has_other_trusted_speaker(&self, exclude_id: u16) -> bool {
        self.speakers.iter().any(|s| {
            s.speaker_id != exclude_id
                && s.trust_gate.authority() >= 0.25
                && s.trust_gate.retractions == 0
                && s.trust_gate.losses <= 1
        })
    }

    fn speaker_slot_mut(&mut self, speaker_id: u16, tick: u64) -> usize {
        if let Some(idx) = self
            .speakers
            .iter()
            .position(|s| s.speaker_id == speaker_id)
        {
            self.speakers[idx].last_tick = tick;
            return idx;
        }
        let max_s = usize::from(self.cfg.max_speakers);
        let fresh = SpeakerTrustSlot {
            speaker_id,
            last_tick: tick,
            trust_gate: AuthorityGate::with_window(1, 0.94, 3.5),
        };
        if self.speakers.len() < max_s {
            self.speakers.push(fresh);
            self.speakers.len() - 1
        } else {
            let victim = self
                .speakers
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_tick)
                .map_or(0, |(i, _)| i);
            self.speakers[victim] = fresh;
            victim
        }
    }

    /// Strictly read-only bidirectional grounding match `(score in [0, 1], lift_over_bg in [-1, 1])`.
    pub fn grounding_match(&self, sym: u16, content: &[u8]) -> (f32, f32) {
        let s = usize::from(sym);
        let c = self.content_dim;
        if s >= usize::from(self.cfg.vocab_size) || content.len() != c || self.sym_hits[s] == 0 {
            return (0.0, 0.0);
        }
        let row = &self.sym_to_con[s * c..(s + 1) * c];
        let (mut err_sym, mut err_bg, mut abs_err) = (0.0f32, 0.0f32, 0.0f32);
        for j in 0..c {
            let y = f32::from(content[j]);
            let ds = row[j] - y;
            let db = self.bg_content[j] - y;
            err_sym += ds * ds;
            err_bg += db * db;
            abs_err += ds.abs();
        }
        let cf = c.max(1) as f32;
        err_sym /= cf;
        err_bg /= cf;
        let fwd_acc = (1.0 - abs_err / cf).clamp(0.0, 1.0);
        let lift = (err_bg - err_sym).clamp(-1.0, 1.0);
        let (rev_sc, rev_conf) = self.con_to_sym.query(content);
        let rev_p = rev_sc.get(s).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        let score = if lift > 0.015 {
            (0.65 * fwd_acc + 0.35 * rev_p * rev_conf.max(0.25)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (score, lift)
    }

    /// Strictly read-only reverse grounding recall `(best_symbol, confidence in [0, 1])` for `content`.
    pub fn recall_symbol_for_content(&self, content: &[u8]) -> Option<(u16, f32)> {
        if content.len() != self.content_dim {
            return None;
        }
        let (sc, conf) = self.con_to_sym.query(content);
        if sc.is_empty() || conf < 0.15 {
            return None;
        }
        let mut best = (0usize, f32::NEG_INFINITY);
        for (i, &v) in sc.iter().enumerate() {
            if v > best.1 {
                best = (i, v);
            }
        }
        if best.1 > 0.20 {
            Some((
                best.0 as u16,
                (best.1.clamp(0.0, 1.0) * conf).clamp(0.0, 1.0),
            ))
        } else {
            None
        }
    }

    /// Strictly read-only directive valence `(val in [-1, 1], conf in [0, 1])` for `directive_sym`.
    pub fn query_directive(&self, directive_sym: u16) -> (f32, f32) {
        let Some(code) = self.symbol_code(directive_sym) else {
            return (0.0, 0.0);
        };
        self.directive_mem.query_signed(code)
    }

    /// Strictly read-only single-call conditional valence `(val in [-1, 1], conf in [0, 1])`.
    pub fn query_single_call_val(&self, call_sym: u16, content: &[u8]) -> (f32, f32) {
        let Some(code) = self.symbol_code(call_sym) else {
            return (0.0, 0.0);
        };
        if content.len() != self.content_dim {
            return (0.0, 0.0);
        }
        let mut key = Vec::with_capacity(code.len() + content.len());
        key.extend_from_slice(code);
        key.extend_from_slice(content);
        self.call_ctx_mem.query_signed(&key)
    }

    /// Passive/salient cross-modal grounding update (`Symbol <-> Anonymous Concept`), competing
    /// strictly against unconditional `bg_content` base rate on `ground_gate` (random noise calls
    /// gain zero authority!).
    pub fn observe_grounding_event(
        &mut self,
        tick: u64,
        speaker_id: u16,
        sym_ref: u16,
        content: &[u8],
        learn: bool,
    ) {
        if !learn || content.len() != self.content_dim || sym_ref >= self.cfg.vocab_size {
            return;
        }
        if self.is_speaker_distrusted(speaker_id) && self.has_other_trusted_speaker(speaker_id) {
            return;
        }
        let s = usize::from(sym_ref);
        let c = self.content_dim;
        let row = &self.sym_to_con[s * c..(s + 1) * c];
        let (mut mse_sym, mut mse_bg, mut conf_sum) = (0.0f32, 0.0f32, 0.0f32);
        for j in 0..c {
            let y = f32::from(content[j]);
            mse_sym += (row[j] - y).powi(2);
            mse_bg += (self.bg_content[j] - y).powi(2);
            conf_sum += (2.0 * row[j] - 1.0).abs();
        }
        let cf = c.max(1) as f32;
        let es = (3.0 * mse_sym / cf).clamp(0.0, 1.0);
        let eb = (3.0 * mse_bg / cf).clamp(0.0, 1.0);
        let conf = (conf_sum / cf).clamp(0.0, 1.0);
        if self.sym_hits[s] >= 1 && self.bg_samples >= 2 {
            let wrong = conf >= 0.45 && es > eb + 0.15;
            self.ground_gate
                .observe(tick, es, eb, conf.max(0.35), wrong, Some(f64::from(es)));
        } else {
            self.ground_gate
                .observe_uncomparable(conf, false, Some(f64::from(es)));
        }
        // Update forward conditional bit probabilities + reverse DG/CA3 1-shot binding + base rate.
        let lr = (1.0 / (self.sym_hits[s] + 1) as f32).max(0.28);
        let row_mut = &mut self.sym_to_con[s * c..(s + 1) * c];
        for (dst, &b) in row_mut.iter_mut().zip(content) {
            *dst = (1.0 - lr) * *dst + lr * f32::from(b);
        }
        self.sym_hits[s] = self.sym_hits[s].saturating_add(1);
        let _ = self.con_to_sym.write(content, s);

        let a_bg = (1.0 / (self.bg_samples + 1) as f32).max(0.06);
        for (dst, &b) in self.bg_content.iter_mut().zip(content) {
            *dst = (1.0 - a_bg) * *dst + a_bg * f32::from(b);
        }
        self.bg_samples = self.bg_samples.saturating_add(1);
    }

    /// Attribute an entity interaction outcome (`utility != 0.0`) under the active `wm_call`:
    /// competes per-speaker prediction against unconditional `plain_pre` BEFORE updating weights,
    /// triggering individual speaker retraction (Drongo defense) while shielding shared memory.
    /// Returns `(high_conf_error, suppress_plain_overwrite)`.
    pub fn observe_call_outcome(
        &mut self,
        tick: u64,
        content: &[u8],
        plain_pre: f32,
        utility: f32,
        learn: bool,
    ) -> (bool, bool) {
        let Some(call) = self.wm_call else {
            return (false, false);
        };
        if content.len() != self.content_dim {
            return (false, false);
        }
        let u_cl = utility.clamp(-1.0, 1.0);
        let err_plain = brier_scaled(0.5 + 0.5 * plain_pre, 0.5 + 0.5 * u_cl);

        if let Some(sym_ref) = call.secondary {
            // Compositional call `[directive, referent]`!
            let (m_score, m_lift) = self.grounding_match(sym_ref, content);
            let (dir_pre, dir_conf) = self.query_directive(call.primary);
            let matched_ref = m_score >= 0.62 && m_lift > 0.02;
            // If `sym_ref` is not yet grounded at all, allow grounding exposure on positive contact
            // from non-distrusted speakers (never from a known Drongo!).
            if learn && self.sym_hits[usize::from(sym_ref)] < 2 && u_cl > 0.0 {
                self.observe_grounding_event(tick, call.speaker_id, sym_ref, content, true);
            }
            if !matched_ref {
                return (false, false);
            }
            let wrong_dir = dir_conf >= 0.40 && dir_pre.abs() >= 0.25 && dir_pre * u_cl < 0.0;
            if !learn {
                return (wrong_dir, false);
            }
            let err_sym = brier_scaled(0.5 + 0.5 * dir_pre, 0.5 + 0.5 * u_cl);
            let sp_idx = self.speaker_slot_mut(call.speaker_id, tick);
            let sp_auth_pre = self.speakers[sp_idx].trust_gate.authority();
            if dir_conf >= 0.20 || (sp_auth_pre >= 0.30 && err_sym > err_plain + 0.05) {
                self.speakers[sp_idx].trust_gate.observe(
                    tick,
                    err_sym,
                    err_plain,
                    dir_conf.max(0.50),
                    wrong_dir,
                    Some(f64::from(err_sym)),
                );
                if wrong_dir
                    && err_sym >= 0.55
                    && (err_plain - err_sym).abs() <= 0.08
                    && self.speakers[sp_idx].trust_gate.authority() >= 0.25
                {
                    self.speakers[sp_idx].trust_gate.decay_absent(0.55);
                }
            } else {
                self.speakers[sp_idx].trust_gate.observe_uncomparable(
                    dir_conf,
                    wrong_dir,
                    Some(f64::from(err_sym)),
                );
            }
            // Quarantine a contradicting speaker when another trusted speaker corroborates the shared code!
            // If ALL speakers flip (global convention change), both drop below 0.45 and shared memory updates.
            let sp_quarantined = self.has_other_trusted_speaker(call.speaker_id)
                && (self.is_speaker_distrusted(call.speaker_id)
                    || (wrong_dir && self.directive_gate.authority() >= 0.50));
            let mut hce = wrong_dir;
            if !sp_quarantined {
                if dir_conf >= 0.20
                    || (self.directive_gate.authority() >= 0.30 && err_sym > err_plain + 0.05)
                {
                    self.directive_gate.observe(
                        tick,
                        err_sym,
                        err_plain,
                        dir_conf.max(0.50),
                        wrong_dir,
                        Some(f64::from(err_sym)),
                    );
                    if wrong_dir
                        && err_sym >= 0.55
                        && (err_plain - err_sym).abs() <= 0.08
                        && self.directive_gate.authority() >= 0.30
                    {
                        self.directive_gate.decay_absent(0.70);
                    }
                } else {
                    self.directive_gate.observe_uncomparable(
                        dir_conf,
                        wrong_dir,
                        Some(f64::from(err_sym)),
                    );
                }
                if let Some(code) = self.symbol_code(call.primary).map(|s| s.to_vec()) {
                    let (_, _, d_hce) = self.directive_mem.write_signed(&code, u_cl);
                    hce |= d_hce;
                }
            }
            (
                hce,
                !sp_quarantined && self.directive_gate.authority() >= 0.25,
            )
        } else {
            // Single-token call `[primary]` conditioning `content -> utility` (`S2` cooperative listener!).
            let (ctx_pre, ctx_conf) = self.query_single_call_val(call.primary, content);
            let wrong_ctx = ctx_conf >= 0.40 && ctx_pre.abs() >= 0.25 && ctx_pre * u_cl < 0.0;
            if !learn {
                return (wrong_ctx, false);
            }
            let err_sym = brier_scaled(0.5 + 0.5 * ctx_pre, 0.5 + 0.5 * u_cl);
            let sp_idx = self.speaker_slot_mut(call.speaker_id, tick);
            let sp_auth_pre = self.speakers[sp_idx].trust_gate.authority();
            if ctx_conf >= 0.20 || (sp_auth_pre >= 0.30 && err_sym > err_plain + 0.05) {
                self.speakers[sp_idx].trust_gate.observe(
                    tick,
                    err_sym,
                    err_plain,
                    ctx_conf.max(0.50),
                    wrong_ctx,
                    Some(f64::from(err_sym)),
                );
                if wrong_ctx
                    && err_sym >= 0.55
                    && (err_plain - err_sym).abs() <= 0.08
                    && self.speakers[sp_idx].trust_gate.authority() >= 0.25
                {
                    self.speakers[sp_idx].trust_gate.decay_absent(0.55);
                }
            } else {
                self.speakers[sp_idx].trust_gate.observe_uncomparable(
                    ctx_conf,
                    wrong_ctx,
                    Some(f64::from(err_sym)),
                );
            }
            let sp_quarantined = self.has_other_trusted_speaker(call.speaker_id)
                && (self.is_speaker_distrusted(call.speaker_id)
                    || (wrong_ctx && self.call_ctx_gate.authority() >= 0.50));
            let mut hce = wrong_ctx;
            if !sp_quarantined {
                if ctx_conf >= 0.20
                    || (self.call_ctx_gate.authority() >= 0.30 && err_sym > err_plain + 0.05)
                {
                    self.call_ctx_gate.observe(
                        tick,
                        err_sym,
                        err_plain,
                        ctx_conf.max(0.50),
                        wrong_ctx,
                        Some(f64::from(err_sym)),
                    );
                    if wrong_ctx
                        && err_sym >= 0.55
                        && (err_plain - err_sym).abs() <= 0.08
                        && self.call_ctx_gate.authority() >= 0.30
                    {
                        self.call_ctx_gate.decay_absent(0.70);
                    }
                } else {
                    self.call_ctx_gate.observe_uncomparable(
                        ctx_conf,
                        wrong_ctx,
                        Some(f64::from(err_sym)),
                    );
                }
                if let Some(code) = self.symbol_code(call.primary) {
                    let mut key = Vec::with_capacity(code.len() + content.len());
                    key.extend_from_slice(code);
                    key.extend_from_slice(content);
                    // 2-strike resilience against an isolated partner exploration collision while still
                    // flipping negative immediately on repeated contradiction (`0.55*0.10 - 0.45 = -0.40`).
                    let write_tgt = if u_cl < 0.0 && ctx_pre > 0.35 {
                        (0.55 * ctx_pre + 0.45 * u_cl).clamp(-1.0, 1.0)
                    } else {
                        u_cl
                    };
                    let (_, _, c_hce) = self.call_ctx_mem.write_signed(&key, write_tgt);
                    hce |= c_hce;
                }
            }
            (
                hce,
                !sp_quarantined && self.call_ctx_gate.authority() >= 0.25,
            )
        }
    }

    /// Strictly executed-action-only expressive communicative policy update (`prev_action = Some(a)`
    /// inside `comm_action_offset..comm_action_offset+comm_vocab`). NEVER runs under `prev_action = None`!
    pub fn observe_comm_action_outcome(
        &mut self,
        tick: u64,
        prev_action: Option<u16>,
        utility: f32,
        learn: bool,
    ) -> bool {
        if !learn || utility == 0.0 || self.last_salient_content.len() != self.content_dim {
            return false;
        }
        let Some(off) = self.cfg.comm_action_offset else {
            return false;
        };
        let Some(a) = prev_action else {
            return false;
        };
        if a < off || a >= off.saturating_add(self.cfg.comm_vocab) {
            return false;
        }
        let sym = a - off;
        let Some(code) = self.symbol_code(sym).map(|s| s.to_vec()) else {
            return false;
        };
        let Some(cp) = self.comm_policy.as_mut() else {
            return false;
        };
        let mut key = Vec::with_capacity(self.content_dim + code.len());
        key.extend_from_slice(&self.last_salient_content);
        key.extend_from_slice(&code);
        let u_cl = utility.clamp(-1.0, 1.0);
        let (pred, conf) = cp.query_signed(&key);
        let err_m = brier_scaled(0.5 + 0.5 * pred, 0.5 + 0.5 * u_cl);
        let err_null = brier_scaled(0.5, 0.5 + 0.5 * u_cl);
        let wrong = conf >= 0.40 && pred.abs() >= 0.25 && pred * u_cl < 0.0;
        if conf >= 0.20 {
            self.comm_gate
                .observe(tick, err_m, err_null, conf, wrong, Some(f64::from(err_m)));
        } else {
            self.comm_gate
                .observe_uncomparable(conf, wrong, Some(f64::from(err_m)));
        }
        // Symmetric graded update (`0.55 * pred + 0.45 * u_cl`) for BOTH `+1` and `-1`:
        // - Unbiased expectation (`E[q] = -1/3` for 33% muted words -> never traps speaker!)
        // - Immediate 1-shot preference on first hit (`0.0 -> +0.45 > 0.03`)
        // - Survives 1 isolated partner slip once mature (`+0.90 -> +0.045`), retracts in 2 misses (`-0.42`).
        let write_tgt = (0.55 * pred + 0.45 * u_cl).clamp(-1.0, 1.0);
        let (_, _, hce) = cp.write_signed(&key, write_tgt);
        self.comm_action_updates = self.comm_action_updates.saturating_add(1);
        let si = usize::from(sym);
        let c = self.content_dim;
        if si < self.comm_sym_hits.len() {
            let row = &mut self.comm_sym_con[si * c..(si + 1) * c];
            if u_cl > 0.0 && write_tgt >= 0.35 {
                let lr = (1.0 / (self.comm_sym_hits[si] + 1) as f32).max(0.35);
                for (dst, &b) in row.iter_mut().zip(&self.last_salient_content) {
                    *dst = (1.0 - lr) * *dst + lr * f32::from(b);
                }
                self.comm_sym_hits[si] = self.comm_sym_hits[si].saturating_add(1);
            } else if write_tgt < 0.0 && self.comm_sym_hits[si] > 0 {
                let mse: f32 = row
                    .iter()
                    .zip(&self.last_salient_content)
                    .map(|(&p, &b)| (p - f32::from(b)).powi(2))
                    .sum::<f32>()
                    / c.max(1) as f32;
                if mse < 0.14 {
                    self.comm_sym_hits[si] = 0;
                    row.fill(0.25);
                }
            }
        }
        hce
    }

    pub fn record_salient_content(&mut self, content: &[u8]) {
        if content.len() == self.content_dim {
            self.last_salient_content.clear();
            self.last_salient_content.extend_from_slice(content);
        } else {
            self.last_salient_content.clear();
        }
    }

    /// Read-only modulation of `PlanBeliefs` (called inside `plan.rs::modulate_plan_beliefs`):
    /// applies matured compositional `[Directive, Referent]` OR single-call conditional beliefs,
    /// strictly quarantined against distrusted (Drongo) speakers.
    pub fn modulate_entity_beliefs(
        &self,
        contents: &[&[u8]],
        plain_valence_auth: f32,
        vals: &mut [(f32, f32, f32)],
        eff_vals: &mut [f32],
    ) {
        let Some(call) = self.wm_call else {
            return;
        };
        if self.is_speaker_distrusted(call.speaker_id) {
            return;
        }
        let sp_trust = self.speaker_trust(call.speaker_id);
        let sp_clean = self
            .speaker_gate(call.speaker_id)
            .is_none_or(|g| g.losses == 0 && g.retractions == 0);

        if let Some(sym_ref) = call.secondary {
            let g_auth = self.ground_gate.authority();
            let d_auth = self.directive_gate.authority();
            let (dir_v, dir_c) = self.query_directive(call.primary);
            if g_auth < 0.25 || dir_c < 0.20 || dir_v.abs() < 0.15 {
                return;
            }
            let d_eff = if d_auth >= 0.25 {
                d_auth
            } else if dir_c >= 0.45 && self.directive_gate.retractions == 0 {
                0.55 * dir_c
            } else {
                0.0
            };
            let sp_eff = if sp_trust >= 0.25 {
                sp_trust
            } else if sp_clean && d_auth >= 0.35 {
                // Allow tentative transfer to a clean new speaker only when shared directive is mature.
                0.55
            } else {
                0.0
            };
            let alpha = (sp_eff * g_auth * d_eff).clamp(0.0, 1.0);
            if alpha < 0.12 {
                return;
            }
            let mut any_sym_pos = false;
            let mut modulated = vec![false; contents.len()];
            for (ei, &ct) in contents.iter().enumerate() {
                let (m_sc, m_lift) = self.grounding_match(sym_ref, ct);
                if m_sc >= 0.62 && m_lift > 0.02 {
                    let w = (alpha * m_sc).clamp(0.0, 1.0);
                    let (pv, pc, ps) = vals[ei];
                    let nv = w * dir_v + (1.0 - w) * pv;
                    vals[ei] = (nv, pc.max(w * dir_c), ps);
                    eff_vals[ei] = nv;
                    modulated[ei] = true;
                    if nv >= 0.15 {
                        any_sym_pos = true;
                    }
                }
            }
            if any_sym_pos {
                for ei in 0..contents.len() {
                    if !modulated[ei] && vals[ei].0.abs() < 0.10 && vals[ei].1 < 0.15 {
                        eff_vals[ei] = 0.0;
                    }
                }
            }
        } else {
            let c_auth = self.call_ctx_gate.authority();
            let sp_no_ret = self
                .speaker_gate(call.speaker_id)
                .is_none_or(|g| g.retractions == 0);
            let sp_eff = if sp_trust >= 0.25 {
                sp_trust
            } else if sp_no_ret {
                if sp_clean {
                    0.65
                } else if c_auth >= 0.20 || self.call_ctx_gate.wins >= self.call_ctx_gate.losses {
                    0.55
                } else {
                    0.35
                }
            } else {
                0.0
            };
            if sp_eff < 0.15 {
                return;
            }
            let mut any_sym_pos = false;
            let mut modulated = vec![false; contents.len()];
            let mut stales = vec![0.0f32; contents.len()];
            let call_healthy = self.call_ctx_gate.retractions == 0
                && self.call_ctx_gate.losses <= self.call_ctx_gate.wins.saturating_add(4);
            let code_opt = self.symbol_code(call.primary);
            for (ei, &ct) in contents.iter().enumerate() {
                if let Some(code) = code_opt
                    && ct.len() == self.content_dim
                {
                    let mut key = Vec::with_capacity(code.len() + ct.len());
                    key.extend_from_slice(code);
                    key.extend_from_slice(ct);
                    stales[ei] = self.call_ctx_mem.query_staleness(&key);
                }
                let (cv, cc) = self.query_single_call_val(call.primary, ct);
                let (pv, pc, ps) = vals[ei];
                let plain_ambig = pc < 0.20 || pv.abs() < 0.15 || plain_valence_auth < 0.35;
                if cc < 0.10 || (cc < 0.20 && cv.abs() < 0.40) {
                    // Untried `(call, entity)` when unconditional plain valence is unreliable:
                    // do not let a stale negative outcome under a DIFFERENT call block trying this entity!
                    if plain_valence_auth < 0.35 && call_healthy && eff_vals[ei] <= 0.0 {
                        eff_vals[ei] = 0.38;
                    }
                    continue;
                }
                let c_eff = if c_auth >= 0.25 {
                    c_auth
                } else if plain_ambig && call_healthy {
                    (0.75 * cc.max(0.35)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let alpha = (sp_eff * c_eff).clamp(0.0, 1.0);
                if alpha > 0.05 {
                    // Weight unconditional `pv` strictly by its proven `plain_valence_auth` so stale
                    // 1-shot plain valence from other calls (`plain_valence_auth == 0`) cannot invert `cv`!
                    let w_plain = (1.0 - alpha) * plain_valence_auth.clamp(0.0, 1.0);
                    let denom = (alpha + w_plain).max(1e-4);
                    let nv = (alpha * cv + w_plain * pv) / denom;
                    vals[ei] = (nv, pc.max(cc), ps);
                    if nv >= 0.10 || nv <= -0.15 {
                        eff_vals[ei] = nv;
                        modulated[ei] = true;
                        if nv >= 0.15 {
                            any_sym_pos = true;
                        }
                    }
                }
            }
            if any_sym_pos {
                for ei in 0..contents.len() {
                    if !modulated[ei]
                        && (plain_valence_auth < 0.35
                            || (vals[ei].0.abs() < 0.10 && vals[ei].1 < 0.15))
                    {
                        eff_vals[ei] = 0.0;
                    }
                }
            } else if !contents.is_empty()
                && eff_vals.iter().all(|&v| v <= -0.10)
                && plain_valence_auth < 0.35
            {
                // Deadlock escape: if every candidate under this call is currently marked negative,
                // gently re-probe the stalest binding instead of fleeing into a corner forever.
                if let Some((best_ei, _)) =
                    stales.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))
                {
                    eff_vals[best_ei] = 0.32;
                }
            }
        }
    }

    /// Strictly read-only expressive communicative action scoring over `comm_action_offset..+comm_vocab`.
    /// Combines learned `comm_policy` with optional developmental bidirectional grounding transfer
    /// (`con_to_sym` + `grounding_match`, strictly suppressed once direct speaking experience is confident).
    pub fn query_comm_action_scores(
        &self,
        salient_content: &[u8],
        act_effort: &[f32],
        tick: u64,
        seed: u64,
    ) -> Option<(usize, Vec<f32>, f32)> {
        let off = usize::from(self.cfg.comm_action_offset?);
        let n_comm = usize::from(self.cfg.comm_vocab);
        let cp = self.comm_policy.as_ref()?;
        if n_comm < 2
            || salient_content.len() != self.content_dim
            || off + n_comm > act_effort.len()
        {
            return None;
        }
        let g_auth = self.ground_gate.authority();
        let (rev_sc, rev_conf) = if self.cfg.use_ground_transfer && g_auth >= 0.25 {
            self.con_to_sym.query(salient_content)
        } else {
            (Vec::new(), 0.0)
        };
        let mut full_scores = vec![-1.0f32; act_effort.len()];
        let mut best_a = off;
        let mut best_s = f32::NEG_INFINITY;
        for s in 0..n_comm {
            let code = self.symbol_code(s as u16)?;
            let mut key = Vec::with_capacity(self.content_dim + code.len());
            key.extend_from_slice(salient_content);
            key.extend_from_slice(code);
            let (q_s, c_s) = cp.query_signed(&key);
            let transfer_prior =
                if self.cfg.use_ground_transfer && g_auth >= 0.25 && c_s < 0.45 && q_s >= -0.15 {
                    let rp = rev_sc.get(s).copied().unwrap_or(0.0).clamp(0.0, 1.0) * rev_conf;
                    let (m_sc, m_lift) = self.grounding_match(s as u16, salient_content);
                    let fp = if m_lift > 0.015 {
                        m_sc * (m_lift * 4.0).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    g_auth * (0.55 * rp + 0.45 * fp)
                } else {
                    0.0
                };
            // Mutual exclusivity: if THIS concept does not hold a positive claim on symbol `s` (`q_s < 0.25`)
            // while `s` is already actively bound to a DIFFERENT concept via successful speaking,
            // strongly prefer unassigned symbols rather than colliding on an established convention!
            let me_pen = if q_s < 0.25 && s < self.comm_sym_hits.len() && self.comm_sym_hits[s] >= 1
            {
                let c = self.content_dim;
                let row = &self.comm_sym_con[s * c..(s + 1) * c];
                let mse: f32 = row
                    .iter()
                    .zip(salient_content)
                    .map(|(&p, &b)| (p - f32::from(b)).powi(2))
                    .sum::<f32>()
                    / c.max(1) as f32;
                if mse > 0.14 { 0.95 } else { 0.0 }
            } else {
                0.0
            };
            // Gentle staleness recovery strictly for currently-negative candidates (`q_s < 0.0`),
            // capped below `0.0` (`<= -0.02`) so a stale failed word cleanly beats a recently-failed
            // muted word (`-0.20`) without EVER outranking a working positive convention (`> 0.0`)!
            let q_eff = if q_s < 0.0 {
                (q_s + 0.020 * cp.query_staleness(&key)).min(-0.02)
            } else {
                q_s
            };
            // Deterministic zero-jitter tie-break (< 0.03) so untried symbols explore cleanly.
            let mut h = tick.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ ((s as u64).wrapping_add(1)).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                ^ seed;
            let tie = 0.03 * sm_unit(&mut h);
            let a = off + s;
            let sc = q_eff + (1.0 - c_s) * 0.85 * transfer_prior - me_pen - act_effort[a] + tie;
            full_scores[a] = sc;
            if sc > best_s {
                best_s = sc;
                best_a = a;
            }
        }
        let auth = self
            .comm_gate
            .authority()
            .max(if self.cfg.use_ground_transfer {
                0.5 * g_auth
            } else {
                0.0
            });
        Some((best_a, full_scores, auth))
    }

    /// Strictly read-only diagnostic projection (`SymbolReadout`, zero state mutation).
    pub fn query_readout(&self, entity_ids_and_contents: &[(u32, &[u8])]) -> SymbolReadout {
        let active_call = self.wm_call;
        let active_speaker_trust = active_call.map_or(0.0, |c| self.speaker_trust(c.speaker_id));
        let predicted_directive_val = active_call
            .filter(|c| c.secondary.is_some())
            .map_or(0.0, |c| self.query_directive(c.primary).0);
        let top_grounded_entity = active_call.and_then(|c| {
            let sym_ref = c.secondary.unwrap_or(c.primary);
            entity_ids_and_contents
                .iter()
                .map(|&(id, ct)| {
                    let (sc, lift) = self.grounding_match(sym_ref, ct);
                    (id, if lift > 0.015 { sc } else { 0.0 })
                })
                .filter(|&(_, sc)| sc > 0.25)
                .max_by(|a, b| a.1.total_cmp(&b.1))
        });
        let mut recalled_symbols = Vec::new();
        for &(id, ct) in entity_ids_and_contents {
            if let Some((sym, conf)) = self.recall_symbol_for_content(ct) {
                recalled_symbols.push((id, sym, conf));
            }
        }
        SymbolReadout {
            active_call,
            active_speaker_trust,
            ground_auth: self.ground_gate.authority(),
            directive_auth: self.directive_gate.authority(),
            call_ctx_auth: self.call_ctx_gate.authority(),
            comm_auth: self.comm_gate.authority(),
            top_grounded_entity,
            predicted_directive_val,
            recalled_symbols,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relation::{EntityObs, RelConfig, RelGraph};

    fn pat16(bits: &[usize]) -> Vec<u8> {
        let mut v = vec![0u8; 16];
        for &b in bits {
            v[b] = 1;
        }
        v
    }

    fn mk_rel_2d(dx: i32, dy: i32) -> Vec<u8> {
        let d = dx.abs() + dy.abs();
        vec![
            u8::from(dx < 0),
            u8::from(dx == 0),
            u8::from(dx > 0),
            u8::from(dy < 0),
            u8::from(dy == 0),
            u8::from(dy > 0),
            u8::from(d == 1),
            u8::from(d == 2),
            u8::from((3..=4).contains(&d)),
            u8::from(d >= 5),
            u8::from(dx.abs() == 1),
            u8::from(dy.abs() == 1),
            u8::from(dx <= -2),
            u8::from(dx >= 2),
            u8::from(dy <= -2),
            u8::from(dy >= 2),
        ]
    }

    fn nu(rng: &mut u64) -> u32 {
        *rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*rng >> 32) as u32
    }

    fn normalize_ed_flag(v: &mut serde_json::Value) {
        match v {
            serde_json::Value::Object(map) => {
                if let Some(f) = map.get_mut("use_event_driven") {
                    *f = serde_json::Value::Bool(false);
                }
                for val in map.values_mut() {
                    normalize_ed_flag(val);
                }
            }
            serde_json::Value::Array(arr) => {
                for val in arr {
                    normalize_ed_flag(val);
                }
            }
            _ => {}
        }
    }

    struct MiniArena {
        sx: i32,
        sy: i32,
        objs: Vec<(u32, i32, i32, Vec<u8>)>,
        next_id: u32,
        rng: u64,
    }

    impl MiniArena {
        fn new(seed: u64) -> Self {
            Self {
                sx: 2,
                sy: 2,
                objs: Vec::new(),
                next_id: 1,
                rng: seed ^ 0x7171_2222,
            }
        }
        fn spawn_two(&mut self, c0: Vec<u8>, c1: Vec<u8>) {
            self.sx = 2;
            self.sy = 2;
            self.objs.clear();
            let slots = [(0, 2), (4, 2), (2, 0), (2, 4)];
            let i0 = (nu(&mut self.rng) % 4) as usize;
            let i1 = (i0 + 1 + (nu(&mut self.rng) % 3) as usize) % 4;
            let (x0, y0) = slots[i0];
            let (x1, y1) = slots[i1];
            let id0 = self.next_id;
            self.next_id += 1;
            let id1 = self.next_id;
            self.next_id += 1;
            self.objs.push((id0, x0, y0, c0));
            self.objs.push((id1, x1, y1, c1));
        }
        fn spawn_three(&mut self, c0: Vec<u8>, c1: Vec<u8>, c2: Vec<u8>) {
            self.sx = 2;
            self.sy = 2;
            self.objs.clear();
            let mut slots = [(0, 2), (4, 2), (2, 0), (2, 4)];
            for i in 0..3 {
                let j = i + (nu(&mut self.rng) as usize % (4 - i));
                slots.swap(i, j);
            }
            for (k, c) in [c0, c1, c2].into_iter().enumerate() {
                let id = self.next_id;
                self.next_id += 1;
                self.objs.push((id, slots[k].0, slots[k].1, c));
            }
        }
        fn obs(&self) -> Vec<EntityObs> {
            self.objs
                .iter()
                .map(|(id, x, y, c)| EntityObs {
                    id: *id,
                    content: c.clone(),
                    rel: mk_rel_2d(*x - self.sx, *y - self.sy),
                })
                .collect()
        }
        /// Moves agent; if an object is reached, removes it and respawns it elsewhere with a new ID,
        /// returning `Some(object_index_in_original_order)` or `None`.
        fn step(&mut self, a: u16) -> Option<Vec<u8>> {
            let (dx, dy) = match a % 4 {
                0 => (0, -1),
                1 => (0, 1),
                2 => (-1, 0),
                _ => (1, 0),
            };
            self.sx = (self.sx + dx).clamp(0, 4);
            self.sy = (self.sy + dy).clamp(0, 4);
            if let Some(idx) = self
                .objs
                .iter()
                .position(|o| o.1 == self.sx && o.2 == self.sy)
            {
                let (_, _, _, c) = self.objs.remove(idx);
                let id = self.next_id;
                self.next_id += 1;
                let rx = if self.sx < 2 { 4 } else { 0 };
                let ry = if self.sy < 2 { 4 } else { 0 };
                self.objs.push((id, rx, ry, c.clone()));
                Some(c)
            } else {
                None
            }
        }
    }

    #[test]
    fn symbol_s1_compositional_zeroshot_and_drongo_retraction_both_modes() {
        let pa = pat16(&[0, 1, 2, 3]);
        let pb = pat16(&[4, 5, 6, 7]);
        let pc = pat16(&[8, 9, 10, 11]);
        let pd = pat16(&[12, 13, 14, 15]);
        let (d_pos, d_neg, s_a, s_b, s_c) = (0u16, 1u16, 2u16, 3u16, 4u16);

        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let cfg = RelConfig::new(16, 16, 4, 9910, mode)
                .with_symbol(SymbolConfig::new(8).with_max_speakers(4));
            let mut g = RelGraph::new(cfg).unwrap();
            let mut rng = 9910u64 ^ 0x1111;

            // Phase 1a: Passive zero-utility grounding exposure of S_A<->A, S_B<->B, S_C<->C (NO reward for C!).
            let fixed_r = mk_rel_2d(1, 0);
            let e_init = vec![EntityObs {
                id: 1,
                content: pa.clone(),
                rel: fixed_r.clone(),
            }];
            g.reconnect_with_symbol(&e_init, None, None).unwrap();
            let ground_pairs = [(&pa, s_a), (&pb, s_b), (&pc, s_c)];
            for rep in 0..36usize {
                let (ct, sym) = ground_pairs[rep % 3];
                let e = vec![EntityObs {
                    id: 100 + rep as u32,
                    content: ct.clone(),
                    rel: fixed_r.clone(),
                }];
                g.step_with_symbol(
                    Some(&e),
                    None,
                    None,
                    None,
                    Some(SymbolCall::single(0, sym)),
                    None,
                    0.0,
                    0.0,
                    true,
                )
                .unwrap();
            }
            assert!(
                g.symbol().unwrap().ground_gate.authority() >= 0.70,
                "grounding failed to mature in {mode:?}: {}",
                g.symbol().unwrap().ground_gate.authority()
            );

            // Phase 1b: Compositional directive learning strictly on A and B (C NEVER gets any utility!).
            let mut arena = MiniArena::new(9910);
            for trial in 0..160usize {
                arena.spawn_two(pa.clone(), pb.clone());
                let want_pos = trial % 2 == 0;
                let ref_a = (trial / 2) % 2 == 0;
                let sp = ((trial / 4) % 2) as u16; // Both Speaker 0 and Speaker 1 speak BOTH D+ and D- on A and B!
                let call = SymbolCall::composed(
                    sp,
                    if want_pos { d_pos } else { d_neg },
                    if ref_a { s_a } else { s_b },
                );
                let obs0 = arena.obs();
                g.reconnect_with_symbol(&obs0, None, Some(call)).unwrap();
                for step_i in 0..24usize {
                    let obs = arena.obs();
                    let a = if trial < 80 || (nu(&mut rng) % 100) < 55 {
                        (nu(&mut rng) % 4) as u16
                    } else {
                        g.query_plan(&obs)
                            .unwrap()
                            .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
                    };
                    let hit = arena.step(a);
                    let u = if let Some(ref hc) = hit {
                        let is_ref = if ref_a { hc == &pa } else { hc == &pb };
                        if want_pos {
                            if is_ref { 1.0 } else { -1.0 }
                        } else if is_ref {
                            -1.0
                        } else {
                            1.0
                        }
                    } else {
                        0.0
                    };
                    let next_obs = arena.obs();
                    g.step_with_symbol(
                        Some(&next_obs),
                        None,
                        None,
                        None,
                        None,
                        Some(a),
                        u,
                        0.01,
                        true,
                    )
                    .unwrap();
                    if hit.is_some() || step_i == 23 {
                        break;
                    }
                }
            }
            let sym = g.symbol().unwrap();
            assert!(
                sym.directive_gate.authority() >= 0.50,
                "directive_gate={} wins={} losses={} dist={} uncomp={} rel_auth={} vanish={} sp0={} sp1={} d+={:?} d-={:?} in {mode:?}",
                sym.directive_gate.authority(),
                sym.directive_gate.wins,
                sym.directive_gate.losses,
                sym.directive_gate.distinguishable,
                sym.directive_gate.uncomparable_obs,
                g.rel_max_auth(),
                g.total_events(),
                sym.speaker_trust(0),
                sym.speaker_trust(1),
                sym.query_directive(d_pos),
                sym.query_directive(d_neg)
            );
            assert!(
                sym.speaker_trust(0) >= 0.50 && sym.speaker_trust(1) >= 0.50,
                "speaker trust sp0={} sp1={} in {mode:?}",
                sym.speaker_trust(0),
                sym.speaker_trust(1)
            );

            // Phase 2: STRICTLY FROZEN (`learn = false`) zero-shot compositional test on [C, D]!
            let fp_before = g.learned_fingerprint_bytes().unwrap();
            let (mut ok_cnt, n_eval) = (0usize, 24usize);
            for trial in 0..n_eval {
                arena.spawn_two(pc.clone(), pd.clone());
                let want_c = trial % 2 == 0;
                let call = SymbolCall::composed(0, if want_c { d_pos } else { d_neg }, s_c);
                let obs0 = arena.obs();
                g.reconnect_with_symbol(&obs0, None, Some(call)).unwrap();
                for _ in 0..16 {
                    let obs = arena.obs();
                    let a = g
                        .query_plan(&obs)
                        .unwrap()
                        .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action);
                    let hit = arena.step(a);
                    let next_obs = arena.obs();
                    g.step_with_symbol(
                        Some(&next_obs),
                        None,
                        None,
                        None,
                        None,
                        Some(a),
                        0.0,
                        0.01,
                        false,
                    )
                    .unwrap();
                    if let Some(hc) = hit {
                        let picked_c = hc == pc;
                        if picked_c == want_c {
                            ok_cnt += 1;
                        }
                        break;
                    }
                }
            }
            assert_eq!(
                g.learned_fingerprint_bytes().unwrap(),
                fp_before,
                "frozen Phase 2 drifted weights in {mode:?}"
            );
            let acc = ok_cnt as f32 / n_eval as f32;
            assert!(
                acc >= 0.80,
                "S1 frozen zero-shot compositional acc={acc:.2} ({ok_cnt}/{n_eval}) in {mode:?}"
            );

            // Phase 3: Autonomous Drongo deception — Speaker 1 gives false positive bait while
            // Speaker 0 stays honest; agent acts strictly via `query_plan` (zero coordinate scripts).
            let liar_pre_trust = g.symbol().unwrap().speaker_trust(1);
            let liar_pre_rets = g
                .symbol()
                .unwrap()
                .speaker_gate(1)
                .map_or(0, |gt| gt.retractions);
            for trial in 0..32usize {
                arena.spawn_two(pa.clone(), pb.clone());
                let is_liar = trial % 2 == 0;
                let sp = if is_liar { 1u16 } else { 0u16 };
                let ref_a = (trial / 2) % 2 == 0;
                let call = SymbolCall::composed(sp, d_pos, if ref_a { s_a } else { s_b });
                let obs0 = arena.obs();
                g.reconnect_with_symbol(&obs0, None, Some(call)).unwrap();
                for _ in 0..16 {
                    let obs = arena.obs();
                    let a = if (nu(&mut rng) % 100) < 15 {
                        (nu(&mut rng) % 4) as u16
                    } else {
                        g.query_plan(&obs)
                            .unwrap()
                            .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
                    };
                    let hit = arena.step(a);
                    let u = if let Some(ref hc) = hit {
                        let is_ref = if ref_a { hc == &pa } else { hc == &pb };
                        let honest_u = if is_ref { 1.0 } else { -1.0 };
                        if is_liar { -honest_u } else { honest_u }
                    } else {
                        0.0
                    };
                    let next_obs = arena.obs();
                    g.step_with_symbol(
                        Some(&next_obs),
                        None,
                        None,
                        None,
                        None,
                        Some(a),
                        u,
                        0.01,
                        true,
                    )
                    .unwrap();
                    if hit.is_some() {
                        break;
                    }
                }
            }
            let sym_end = g.symbol().unwrap();
            let liar_rets_delta = sym_end
                .speaker_gate(1)
                .map_or(0, |gt| gt.retractions)
                .saturating_sub(liar_pre_rets);
            assert!(
                liar_pre_trust >= 0.50 && liar_rets_delta >= 1 && sym_end.speaker_trust(1) <= 0.25,
                "Drongo speaker 1 not genuinely retracted: pre={liar_pre_trust:.2} end={:.2} rets_delta={liar_rets_delta} in {mode:?}",
                sym_end.speaker_trust(1)
            );
            assert!(
                sym_end.speaker_trust(0) >= 0.60,
                "Honest speaker 0 damaged: {} in {mode:?}",
                sym_end.speaker_trust(0)
            );
            assert!(
                sym_end.query_directive(d_pos).0 > 0.45 && sym_end.query_directive(d_neg).0 < -0.45,
                "Drongo corrupted shared directives in {mode:?}: d+={:?} d-={:?}",
                sym_end.query_directive(d_pos),
                sym_end.query_directive(d_neg)
            );
        }
    }

    #[test]
    fn symbol_s2_two_relgraph_partial_overlap_coordination_both_modes() {
        let pats = [
            pat16(&[0, 1, 2, 3]),
            pat16(&[4, 5, 6, 7]),
            pat16(&[8, 9, 10, 11]),
        ];
        let fixed_r = mk_rel_2d(1, 0);

        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            // Two independent RelGraph brains with different seeds and ZERO shared weights.
            let cfg_a = RelConfig::new(16, 16, 6, 9912, mode)
                .with_symbol(SymbolConfig::new(6).with_comm_actions(0, 6));
            let cfg_b = RelConfig::new(16, 16, 4, 9913, mode).with_symbol(SymbolConfig::new(6));
            let mut brain_a = RelGraph::new(cfg_a).unwrap();
            let mut brain_b = RelGraph::new(cfg_b).unwrap();
            let mut arena = MiniArena::new(9914);
            let mut rng = 9915u64;

            // Pre-mature B's spatial navigation with 18 neutral foraging steps so B can move cleanly.
            for t in 0..18usize {
                arena.spawn_three(pats[0].clone(), pats[1].clone(), pats[2].clone());
                let obs0 = arena.obs();
                brain_b.reconnect_with_symbol(&obs0, None, None).unwrap();
                for _ in 0..12 {
                    let obs = arena.obs();
                    let a = if t < 10 {
                        (nu(&mut rng) % 4) as u16
                    } else {
                        brain_b
                            .query_plan(&obs)
                            .unwrap()
                            .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
                    };
                    let hit = arena.step(a);
                    let next_obs = arena.obs();
                    brain_b
                        .step_with_symbol(
                            Some(&next_obs),
                            None,
                            None,
                            None,
                            None,
                            Some(a),
                            if hit.is_some() { 0.1 } else { 0.0 },
                            0.01,
                            true,
                        )
                        .unwrap();
                    if hit.is_some() {
                        break;
                    }
                }
            }

            let e_a0 = vec![EntityObs {
                id: 1,
                content: pats[0].clone(),
                rel: fixed_r.clone(),
            }];
            brain_a.reconnect_with_symbol(&e_a0, None, None).unwrap();
            let mut prev_sym_a: Option<u16> = None;
            let mut prev_u_a = 0.0f32;
            let (mut late_hits, mut late_shared, mut late_n) = (0usize, 0usize, 0usize);

            for trial in 0..260usize {
                let target = (nu(&mut rng) % 3) as usize;
                let e_a = vec![EntityObs {
                    id: 1,
                    content: pats[target].clone(),
                    rel: fixed_r.clone(),
                }];
                brain_a
                    .step_with_symbol(
                        Some(&e_a),
                        None,
                        None,
                        None,
                        None,
                        prev_sym_a,
                        prev_u_a,
                        0.01,
                        true,
                    )
                    .unwrap();
                let sym_a = brain_a
                    .query_plan(&e_a)
                    .unwrap()
                    .map_or((nu(&mut rng) % 6) as u16, |p| p.best_action);
                // Cross-species partial overlap channel: {0, 1, 2} heard by B; {3, 4, 5} muted!
                let call_b = (sym_a < 3).then_some(SymbolCall::single(0, sym_a));
                arena.spawn_three(pats[0].clone(), pats[1].clone(), pats[2].clone());
                let obs0 = arena.obs();
                brain_b.reconnect_with_symbol(&obs0, None, call_b).unwrap();
                let mut trial_u = -1.0f32;
                for _ in 0..18 {
                    let obs = arena.obs();
                    let eps = if trial < 60 { 6 } else { 0 };
                    let a = if (nu(&mut rng) % 100) < eps {
                        (nu(&mut rng) % 4) as u16
                    } else {
                        brain_b
                            .query_plan(&obs)
                            .unwrap()
                            .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
                    };
                    let hit = arena.step(a);
                    let u = if let Some(ref hc) = hit {
                        if hc == &pats[target] { 1.0 } else { -1.0 }
                    } else {
                        0.0
                    };
                    let next_obs = arena.obs();
                    brain_b
                        .step_with_symbol(
                            Some(&next_obs),
                            None,
                            None,
                            None,
                            None,
                            Some(a),
                            u,
                            0.01,
                            true,
                        )
                        .unwrap();
                    if hit.is_some() {
                        trial_u = u;
                        break;
                    }
                }
                prev_sym_a = Some(sym_a);
                prev_u_a = trial_u;
                if trial >= 200 {
                    late_n += 1;
                    if trial_u > 0.0 {
                        late_hits += 1;
                    }
                    if sym_a < 3 {
                        late_shared += 1;
                    }
                }
            }
            let hit_rate = late_hits as f32 / late_n as f32;
            let shared_rate = late_shared as f32 / late_n as f32;
            assert!(
                hit_rate >= 0.72 && shared_rate >= 0.75,
                "S2 coordination failed in {mode:?}: hit={hit_rate:.2} shared={shared_rate:.2} b_rel={} b_ctx={} b_ctx_w={} b_ev={} a_comm={} a_upd={}",
                brain_b.rel_max_auth(),
                brain_b.symbol().unwrap().call_ctx_gate.authority(),
                brain_b.symbol().unwrap().call_ctx_gate.wins,
                brain_b.total_events(),
                brain_a.symbol().unwrap().comm_gate.authority(),
                brain_a.symbol().unwrap().comm_action_updates
            );
        }
    }

    #[test]
    fn symbol_s3_bidirectional_ground_transfer_and_reversal_both_modes() {
        let pats = [
            pat16(&[0, 1, 2, 3]),
            pat16(&[4, 5, 6, 7]),
            pat16(&[8, 9, 10, 11]),
            pat16(&[12, 13, 14, 15]),
            pat16(&[0, 4, 8, 12]),
            pat16(&[1, 5, 9, 13]),
        ];
        let fixed_r = mk_rel_2d(1, 0);

        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let run_arm = |use_transfer: bool| -> (f32, f32) {
                let cfg = RelConfig::new(16, 16, 6, 9916, mode).with_symbol(
                    SymbolConfig::new(6)
                        .with_comm_actions(0, 6)
                        .with_ground_transfer(use_transfer),
                );
                let mut g = RelGraph::new(cfg).unwrap();
                let e0 = vec![EntityObs {
                    id: 1,
                    content: pats[0].clone(),
                    rel: fixed_r.clone(),
                }];
                g.reconnect_with_symbol(&e0, None, None).unwrap();

                // Phase 1: Pure passive listening (ZERO speaking actions, ZERO utility!).
                for t in 0..48usize {
                    let k = t % 6;
                    let e = vec![EntityObs {
                        id: 10 + t as u32,
                        content: pats[k].clone(),
                        rel: fixed_r.clone(),
                    }];
                    g.step_with_symbol(
                        Some(&e),
                        None,
                        None,
                        None,
                        Some(SymbolCall::single(0, k as u16)),
                        None,
                        0.0,
                        0.0,
                        true,
                    )
                    .unwrap();
                }
                assert_eq!(g.symbol().unwrap().comm_action_updates, 0);
                assert!(g.symbol().unwrap().ground_gate.authority() >= 0.70);

                // Phase 2: Switch to expressive speaking (first 30 trials).
                let mut rng = 9917u64;
                let mut prev_a: Option<u16> = None;
                let mut prev_u = 0.0f32;
                let mut early_hits = 0usize;
                for t in 0..30usize {
                    let k = (t + (nu(&mut rng) as usize % 6)) % 6;
                    let e = vec![EntityObs {
                        id: 1,
                        content: pats[k].clone(),
                        rel: fixed_r.clone(),
                    }];
                    g.step_with_symbol(
                        Some(&e),
                        None,
                        None,
                        None,
                        None,
                        prev_a,
                        prev_u,
                        0.01,
                        true,
                    )
                    .unwrap();
                    let a = g.query_plan(&e).unwrap().unwrap().best_action;
                    let hit = usize::from(a) == k;
                    if hit {
                        early_hits += 1;
                    }
                    prev_a = Some(a);
                    prev_u = if hit { 1.0 } else { -1.0 };
                }

                // Phase 3: Convention reversal `S_k -> (k + 1) % 6`.
                let mut rev_tail_hits = 0usize;
                let mut rev_tail_n = 0usize;
                for t in 0..72usize {
                    let k = t % 6;
                    let tgt = (k + 1) % 6;
                    let e = vec![EntityObs {
                        id: 1,
                        content: pats[k].clone(),
                        rel: fixed_r.clone(),
                    }];
                    g.step_with_symbol(
                        Some(&e),
                        None,
                        None,
                        None,
                        None,
                        prev_a,
                        prev_u,
                        0.01,
                        true,
                    )
                    .unwrap();
                    let a = g.query_plan(&e).unwrap().unwrap().best_action;
                    let hit = usize::from(a) == tgt;
                    if t >= 42 {
                        rev_tail_n += 1;
                        if hit {
                            rev_tail_hits += 1;
                        }
                    }
                    prev_a = Some(a);
                    prev_u = if hit { 1.0 } else { -1.0 };
                }
                (
                    early_hits as f32 / 30.0,
                    rev_tail_hits as f32 / rev_tail_n as f32,
                )
            };
            let (full_early, full_rev) = run_arm(true);
            let (notr_early, _) = run_arm(false);
            assert!(
                full_early - notr_early >= 0.20 && full_rev >= 0.80,
                "S3 failed in {mode:?}: full_early={full_early:.2} no_transfer={notr_early:.2} rev={full_rev:.2}"
            );
        }
    }

    #[test]
    fn symbol_s5_safety_walls_ed_ro_ckpt_actionless_missing_frozen_noise_both_modes() {
        let pa = pat16(&[0, 1, 2, 3]);
        let pb = pat16(&[4, 5, 6, 7]);
        let fixed_r = mk_rel_2d(1, 0);

        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            // 1. ED parity + RO + mid-run checkpoint + frozen + missing.
            let scfg = SymbolConfig::new(6).with_comm_actions(0, 4);
            let c0 = RelConfig::new(16, 16, 4, 9910, mode)
                .with_symbol(scfg)
                .with_event_driven(false);
            let c1 = c0.with_event_driven(true);
            let (mut g0, mut g1) = (RelGraph::new(c0).unwrap(), RelGraph::new(c1).unwrap());
            let e0 = vec![EntityObs {
                id: 1,
                content: pa.clone(),
                rel: fixed_r.clone(),
            }];
            g0.reconnect_with_symbol(&e0, None, Some(SymbolCall::composed(0, 0, 2)))
                .unwrap();
            g1.reconnect_with_symbol(&e0, None, Some(SymbolCall::composed(0, 0, 2)))
                .unwrap();
            let mut pa_act = None;
            let mut u = 0.0f32;
            for t in 1..=60usize {
                let ct = if t % 2 == 0 { &pa } else { &pb };
                let e = vec![EntityObs {
                    id: if t % 5 == 0 { 100 + t as u32 } else { 1 },
                    content: ct.clone(),
                    rel: fixed_r.clone(),
                }];
                let miss = t == 25;
                let call = if miss {
                    None
                } else if t % 3 == 0 {
                    Some(SymbolCall::composed(0, (t % 2) as u16, 2 + (t % 2) as u16))
                } else {
                    Some(SymbolCall::single(1, (t % 4) as u16))
                };
                let r0 = g0
                    .step_with_symbol(
                        (!miss).then_some(e.as_slice()),
                        None,
                        None,
                        None,
                        call,
                        pa_act,
                        u,
                        0.01,
                        true,
                    )
                    .unwrap();
                let r1 = g1
                    .step_with_symbol(
                        (!miss).then_some(e.as_slice()),
                        None,
                        None,
                        None,
                        call,
                        pa_act,
                        u,
                        0.01,
                        true,
                    )
                    .unwrap();
                assert_eq!(
                    r0, r1,
                    "Symbol ED step receipt mismatch at tick {t} in {mode:?}"
                );
                assert_eq!(
                    g0.query_plan(&e).unwrap(),
                    g1.query_plan(&e).unwrap(),
                    "Symbol ED plan mismatch at tick {t}"
                );
                assert_eq!(
                    g0.query_symbol_readout(&e).unwrap(),
                    g1.query_symbol_readout(&e).unwrap(),
                    "Symbol ED readout mismatch at tick {t}"
                );
                if miss {
                    assert_eq!(
                        g1.symbol().unwrap().active_call(),
                        None,
                        "missing did not clear wm_call"
                    );
                }
                pa_act = (!miss).then_some((t % 4) as u16);
                u = if t % 4 == 0 {
                    1.0
                } else if t % 4 == 2 {
                    -1.0
                } else {
                    0.0
                };
            }
            let mut j0: serde_json::Value =
                serde_json::from_slice(&g0.save_bytes().unwrap()).unwrap();
            let mut j1: serde_json::Value =
                serde_json::from_slice(&g1.save_bytes().unwrap()).unwrap();
            normalize_ed_flag(&mut j0);
            normalize_ed_flag(&mut j1);
            assert_eq!(j0, j1, "Symbol ED full state diverged in {mode:?}");

            // RO + Checkpoint + Frozen
            let snap = g1.save_bytes().unwrap();
            let fp0 = g1.learned_fingerprint_bytes().unwrap();
            let _ = g1.query_symbol_readout(&e0).unwrap();
            let _ = g1.query_plan(&e0).unwrap();
            assert_eq!(
                g1.save_bytes().unwrap(),
                snap,
                "query_symbol_readout/query_plan mutated state"
            );
            let mut g_ck = RelGraph::load_bytes(&snap).unwrap();
            let mut g_fr = RelGraph::load_bytes(&snap).unwrap();
            for t in 61..=85usize {
                let e = vec![EntityObs {
                    id: 1,
                    content: if t % 2 == 0 { pa.clone() } else { pb.clone() },
                    rel: fixed_r.clone(),
                }];
                let call = Some(SymbolCall::composed(0, 0, 2));
                let a = Some((t % 4) as u16);
                assert_eq!(
                    g1.step_with_symbol(Some(&e), None, None, None, call, a, 1.0, 0.01, true)
                        .unwrap(),
                    g_ck.step_with_symbol(Some(&e), None, None, None, call, a, 1.0, 0.01, true)
                        .unwrap()
                );
                g_fr.step_with_symbol(Some(&e), None, None, None, call, a, 1.0, 0.01, false)
                    .unwrap();
            }
            assert_eq!(g1.save_bytes().unwrap(), g_ck.save_bytes().unwrap());
            assert_eq!(
                g_fr.learned_fingerprint_bytes().unwrap(),
                fp0,
                "frozen learn=false drifted SymbolCortex"
            );

            // 2. Actionless wall (`prev_action = None` -> ZERO comm_action_updates & ZERO comm_gate).
            let mut ga =
                RelGraph::new(RelConfig::new(16, 16, 4, 9911, mode).with_symbol(scfg)).unwrap();
            ga.reconnect_with_symbol(&e0, None, None).unwrap();
            for t in 0..40usize {
                let e = vec![EntityObs {
                    id: 1,
                    content: if t % 2 == 0 { pa.clone() } else { pb.clone() },
                    rel: fixed_r.clone(),
                }];
                ga.step_with_symbol(Some(&e), None, None, None, None, None, 1.0, 0.01, true)
                    .unwrap();
            }
            assert_eq!(ga.action_updates(), 0);
            assert_eq!(ga.symbol().unwrap().comm_action_updates, 0);
            assert_eq!(ga.symbol().unwrap().comm_gate.authority(), 0.0);

            // 3. Random noise symbol wall (`ground_gate <= 0.05`, `directive_gate <= 0.05`, `call_ctx_gate <= 0.05`).
            let mut gn = RelGraph::new(
                RelConfig::new(16, 16, 4, 9912, mode).with_symbol(SymbolConfig::new(8)),
            )
            .unwrap();
            gn.reconnect_with_symbol(&e0, None, None).unwrap();
            let mut rng = 9913u64;
            for t in 0..240usize {
                let ct = if (nu(&mut rng) & 1) == 0 { &pa } else { &pb };
                let r_sym = (nu(&mut rng) % 8) as u16;
                let e = vec![EntityObs {
                    id: 200 + t as u32,
                    content: ct.clone(),
                    rel: fixed_r.clone(),
                }];
                gn.step_with_symbol(
                    Some(&e),
                    None,
                    None,
                    None,
                    Some(SymbolCall::single(0, r_sym)),
                    None,
                    0.0,
                    0.0,
                    true,
                )
                .unwrap();
            }
            let sn = gn.symbol().unwrap();
            assert!(
                sn.ground_gate.authority() <= 0.05
                    && sn.directive_gate.authority() <= 0.05
                    && sn.call_ctx_gate.authority() <= 0.05,
                "noise symbol leaked in {mode:?}: g={} d={} c={}",
                sn.ground_gate.authority(),
                sn.directive_gate.authority(),
                sn.call_ctx_gate.authority()
            );
        }
    }
}
