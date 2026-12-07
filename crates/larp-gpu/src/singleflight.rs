//! One thread makes what many are short of; the others wait for it.
//!
//! [`run`] is the single-flight shape two caches share: the texture events'
//! 32 MiB upload arena ([`crate::texevents`]) and the heaps placed buffers
//! are cut from ([`crate::heaps`]).
//!
//! Several threads short of room at once used to make one each, and the
//! driver serialises those creations: twelve detiling workers making a 32 MiB
//! upload heap in the same millisecond measured 420-510 ms of frozen device,
//! with GPU utilisation at 0% while every title thread waited. Here one
//! thread makes it, the others wait on a condition variable and then cut
//! from what was made.

use std::sync::{Condvar, Mutex, MutexGuard};

fn lock<T>(state: &Mutex<T>) -> MutexGuard<'_, T> {
    state.lock().unwrap_or_else(|e| e.into_inner())
}

/// What an attempt at taking what a caller needs found.
pub(crate) enum Attempt<T, W> {
    /// What the caller needed is there.
    Ready(T),
    /// The caller must not go on (nothing it would do is wanted now).
    Denied,
    /// The caller is short of `W`: it has to be made, with no lock held.
    Need(W),
}

/// Gives a `run`'s claim up, however the section below ends: a `None` from
/// `make`, an early return, or a panic. Without it a failed creation would
/// leave `is_making` set and every other caller waiting forever.
struct Making<'a, S> {
    state: &'a Mutex<S>,
    ready: &'a Condvar,
    set: &'a dyn Fn(&mut S, bool),
    armed: bool,
}

impl<S> Drop for Making<'_, S> {
    fn drop(&mut self) {
        if self.armed {
            let mut state = lock(self.state);
            (self.set)(&mut state, false);
            self.ready.notify_all();
        }
    }
}

/// Runs `attempt` under `state`; when it is short of a `W`, has `make` make
/// it with the lock let go and `attempt` again with it — one caller making,
/// the others (`single_flight`) waiting on `ready` and trying again.
///
/// The made thing is handed to the attempt that follows, so a caller that
/// made an arena installs it in the same lock section that clears the claim:
/// a waiter must find what was made before it may make one of its own.
///
/// `single_flight` off is the old behaviour (every short caller makes its
/// own), kept for an A/B without a rebuild.
pub(crate) fn run<S, T, W, M>(
    state: &Mutex<S>,
    ready: &Condvar,
    single_flight: bool,
    is_making: impl Fn(&S) -> bool,
    set_making: impl Fn(&mut S, bool),
    mut attempt: impl FnMut(&mut S, Option<M>) -> Attempt<T, W>,
    mut make: impl FnMut(W) -> Option<M>,
) -> Option<T> {
    loop {
        let mut guard = lock(state);
        match attempt(&mut guard, None) {
            Attempt::Ready(taken) => return Some(taken),
            Attempt::Denied => return None,
            Attempt::Need(want) => {
                if single_flight && is_making(&guard) {
                    guard = ready.wait(guard).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                set_making(&mut guard, true);
                drop(guard);
                let mut making = Making { state, ready, set: &set_making, armed: true };
                let Some(made) = make(want) else { return None };
                // Install and let the waiters in under one lock: they must
                // find what was made before the claim is cleared.
                let outcome = {
                    let mut guard = lock(state);
                    let outcome = attempt(&mut guard, Some(made));
                    set_making(&mut guard, false);
                    ready.notify_all();
                    outcome
                };
                making.armed = false;
                match outcome {
                    Attempt::Ready(taken) => return Some(taken),
                    Attempt::Denied => return None,
                    // (the made thing did not serve this attempt: make what
                    // this one asks for instead)
                    Attempt::Need(_) => continue,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Attempt, run};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex};

    /// The 32 MiB arena shape: one buffer of `LEN` bytes cut in `CUT` steps.
    #[derive(Default)]
    struct Arena {
        making: bool,
        used: Option<u64>,
    }

    const LEN: u64 = 1024;
    const CUT: u64 = 64;

    #[test]
    fn a_failed_make_gives_the_claim_up_for_the_waiters() {
        // No caller may make anything: each takes its turn, gives the claim
        // up on the way out, and the next one is let in. A leaked claim
        // would leave the later callers waiting for ever.
        let state = Mutex::new(Arena::default());
        let ready = Condvar::new();
        let makes = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let (state, ready, makes) = (&state, &ready, &makes);
                handles.push(scope.spawn(move || {
                    run(
                        state,
                        ready,
                        true,
                        |s: &Arena| s.making,
                        |s: &mut Arena, m: bool| s.making = m,
                        |_s: &mut Arena, _made: Option<()>| -> Attempt<u64, ()> { Attempt::Need(()) },
                        |()| {
                            makes.fetch_add(1, Ordering::SeqCst);
                            None
                        },
                    )
                }));
            }
            for h in handles {
                assert!(h.join().expect("no panic").is_none(), "nothing was made");
            }
        });
        assert_eq!(makes.load(Ordering::SeqCst), 4, "each caller took its turn");
    }

    #[test]
    fn the_old_parallel_shape_still_serves_every_caller() {
        // `single_flight` off: every caller short of room makes its own, as
        // before this (the A/B switch).
        let state = Mutex::new(Arena::default());
        let ready = Condvar::new();
        let makes = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let (state, ready, makes) = (&state, &ready, &makes);
                handles.push(scope.spawn(move || {
                    run(
                        state,
                        ready,
                        false,
                        |s: &Arena| s.making,
                        |s: &mut Arena, m: bool| s.making = m,
                        |s: &mut Arena, made: Option<()>| {
                            if made.is_some() {
                                s.used = Some(0);
                            }
                            let Some(used) = s.used else { return Attempt::Need(()) };
                            if used + CUT > LEN {
                                return Attempt::Need(());
                            }
                            s.used = Some(used + CUT);
                            Attempt::Ready(used)
                        },
                        |()| {
                            makes.fetch_add(1, Ordering::SeqCst);
                            Some(())
                        },
                    )
                    .expect("a cut")
                }));
            }
            for h in handles {
                assert!(h.join().expect("no panic") < LEN);
            }
        });
        assert!(makes.load(Ordering::SeqCst) >= 1);
    }
}
