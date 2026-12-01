//! Host-memory admission for speculative texture work and reusable upload storage.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        RETRY_UPLOAD_AT.fetch_max(crate::host::coarse_ms().saturating_add(500), Ordering::Relaxed);
    }
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

/// CPU-visible buffers not asked of the system, and asked and refused.
static BUFFERS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The end of the moment after a CPU-visible buffer was refused for want of
/// memory (its own: a texture refused does not start it), and the smallest
/// refused in it: smaller ones are still asked for.
static BUFFER_RETRY_AT: AtomicU64 = AtomicU64::new(0);
static REFUSED_FROM: AtomicU64 = AtomicU64::new(u64::MAX);

/// Whether a buffer of `size` is not asked for at `now`: in the moment after
/// one of `from` bytes or fewer was refused, those as large. Smaller ones
/// are asked for: when a 64 MB buffer was refused, buffers of 64 KB still
/// came, and refusing them too starved every list of its uploads.
fn refuses(now: u64, retry_at: u64, from: u64, size: u64) -> bool {
    now < retry_at && size >= from
}

/// Whether the `n`th of a repeated event is logged: the first and every
/// thousandth.
fn logged(n: u64) -> bool {
    n == 1 || n.is_multiple_of(1000)
}

/// Whether a CPU-visible buffer is not asked of the system now: in the
/// moment after one was refused for want of memory ([`buffer_failed`]),
/// the next ones as large are refused as well, and each refused call costs
/// the asking thread time. One run on 16 GB of RAM asked 184,000 times in
/// three minutes, 2,300 a second at the end, each followed by a warning.
/// Smaller ones are asked for ([`refuses`]).
/// `VICTORY_BUFFER_RETRY=1`: each is asked of the system, as before.
pub(crate) fn buffer_refused(kind: &'static str, size: u64) -> bool {
    static RETRY: OnceLock<bool> = OnceLock::new();
    if *RETRY.get_or_init(|| std::env::var("VICTORY_BUFFER_RETRY").is_ok_and(|v| v.trim() == "1"))
        || !refuses(
            crate::host::coarse_ms(),
            BUFFER_RETRY_AT.load(Ordering::Relaxed),
            REFUSED_FROM.load(Ordering::Relaxed),
            size,
        )
    {
        return false;
    }
    let n = BUFFERS[0].fetch_add(1, Ordering::Relaxed) + 1;
    if logged(n) {
        tracing::info!(
            kind,
            size,
            not_asked = n,
            "CPU-visible buffers not asked of the system in the moment after it ran out of memory, since the start (VICTORY_BUFFER_RETRY=1: asked)"
        );
    }
    true
}

/// A CPU-visible buffer the system refused: opens the moment of
/// [`allocation_error`] and logs the first and every thousandth.
pub(crate) fn buffer_failed(kind: &'static str, error: &windows::core::Error, size: u64) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        // A new moment starts from this size; one still open takes the
        // smaller of the two.
        let now = crate::host::coarse_ms();
        if now < BUFFER_RETRY_AT.load(Ordering::Relaxed) {
            REFUSED_FROM.fetch_min(size, Ordering::Relaxed);
        } else {
            REFUSED_FROM.store(size, Ordering::Relaxed);
        }
        BUFFER_RETRY_AT.fetch_max(now.saturating_add(500), Ordering::Relaxed);
    }
    allocation_error(error);
    let n = BUFFERS[1].fetch_add(1, Ordering::Relaxed) + 1;
    if logged(n) {
        tracing::warn!(error = %error, kind, size, refused = n, "no CPU-visible buffer (the first and every thousandth refusal logged)");
    }
}

fn sample_commit(now: u64) -> u64 {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some(status) = memory_status()
    {
        AVAILABLE_COMMIT.store(status.ullAvailPageFile, Ordering::Relaxed);
    }
    AVAILABLE_COMMIT.load(Ordering::Relaxed)
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh 64 MiB upload block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_upload_reserve(sample_commit(now), bake)
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_growth_reserve(sample_commit(now), bake)
}

/// The budgets of a smaller PC: with 32 GiB of RAM or less, or forced with
/// `VICTORY_RESIDENCY_LIMITED=1` (`=0` forces them off). On a 48 GiB PC with
/// a 12 GB RDNA2 card the driver still lost the device as the world streamed
/// in until these were forced on (Belobug fix loop, iterations 17-18).
pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| {
        let forced = std::env::var("VICTORY_RESIDENCY_LIMITED").ok();
        let limited = match forced.as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB),
        };
        if forced.is_some() {
            tracing::info!(limited, "host-memory budgets of a smaller PC (VICTORY_RESIDENCY_LIMITED)");
        }
        limited
    })
}

fn next_pressure(was: bool, physical: u64, commit: u64) -> bool {
    if was {
        physical < 5 * GIB || commit < 6 * GIB
    } else {
        physical <= 3 * GIB || commit <= 4 * GIB
    }
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh() {
    let Some(status) = memory_status() else { return };
    let (physical, commit) = (status.ullAvailPhys, status.ullAvailPageFile);
    HEADROOM.store(physical.min(commit), Ordering::Relaxed);
    let was = pressured();
    let pressure = next_pressure(was, physical, commit);
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(physical_free_mib = physical >> 20, available_commit_mib = commit >> 20, "host memory pressure cleared");
        }
    }
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

/// True when OS commit headroom is critically low (< 1.5 GiB) or an allocation
/// just failed with `E_OUTOFMEMORY`, requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 1536 * MIB
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(bytes: u64, pressure: bool, critical: bool, limited: bool, staging: u64) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_buffer_holds_back_only_those_as_large_for_its_moment() {
        let from = 64 << 20;
        // In the moment: 64 MB and larger are not asked for, 64 KB and 4 MB are.
        assert!(refuses(1000, 1500, from, 64 << 20));
        assert!(refuses(1000, 1500, from, 128 << 20));
        assert!(!refuses(1000, 1500, from, 64 << 10));
        assert!(!refuses(1000, 1500, from, 4 << 20));
        // After it every size is asked for again.
        assert!(!refuses(1500, 1500, from, 64 << 20));
        // No refusal yet: nothing is held back.
        assert!(!refuses(0, 0, u64::MAX, u64::MAX));
    }

    #[test]
    fn repeated_refusals_log_the_first_and_every_thousandth() {
        let said: Vec<u64> = (1..=3000).filter(|&n| logged(n)).collect();
        assert_eq!(said, [1, 1000, 2000, 3000]);
    }

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        assert!(next_pressure(false, 12 * GIB, 4 * GIB));
        assert!(next_pressure(false, 3 * GIB, 16 * GIB));
        assert!(next_pressure(true, 4 * GIB, 7 * GIB));
        assert!(next_pressure(true, 6 * GIB, 5 * GIB));
        assert!(!next_pressure(true, 5 * GIB, 6 * GIB));
        assert!(!next_pressure(false, 4 * GIB, 5 * GIB));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB - 1), 512 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }
}
