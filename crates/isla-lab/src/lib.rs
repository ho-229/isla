//! Shared deterministic concurrency helpers and canonical embodied worlds for `isla-lab`.

pub mod embodied_l4;

/// Deterministic pure-stdlib parallel seed mapper (`std::thread::scope`):
/// runs `f(0..count)` concurrently across `ISLA_THREADS` (default: available hardware
/// parallelism clamped to `1..=16`) worker threads and returns results in exact `0..count`
/// order for bit-identical aggregation.
pub fn par_map_seeds<T, F>(count: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if count == 0 {
        return Vec::new();
    }
    let workers = std::env::var("ISLA_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 16)))
        .clamp(1, count);
    if workers <= 1 {
        return (0..count).map(f).collect();
    }
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let mut slots: Vec<Option<T>> = (0..count).map(|_| None).collect();
    let per_worker: Vec<Vec<(usize, T)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut local = Vec::new();
                    loop {
                        let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= count {
                            break;
                        }
                        local.push((i, f(i)));
                    }
                    local
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("par_map_seeds worker panicked"))
            .collect()
    });
    for chunk in per_worker {
        for (i, v) in chunk {
            slots[i] = Some(v);
        }
    }
    slots
        .into_iter()
        .map(|o| o.expect("missing seed result"))
        .collect()
}
