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
mod tests;
