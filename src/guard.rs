//! The trainer, Metal graph and reference decoder live in one process. Retain
//! the same flock as LocalAI workers until all model work has finished.
use anyhow::{Context, Result, ensure};
use std::{
    fs::{self, File, OpenOptions},
    path::PathBuf,
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

const GIB: u64 = 1 << 30;
const RSS_LIMIT: u64 = 3 * GIB;
const MIN_FREE: u64 = 7 * GIB / 2;

fn query(cmd: &str, args: &[&str]) -> Result<String> {
    let r = Command::new(cmd).args(args).env("LC_ALL", "C").output()?;
    ensure!(r.status.success(), "{cmd} failed");
    Ok(String::from_utf8(r.stdout)?)
}

fn available(vm: &str) -> Result<u64> {
    let digits = |s: &str| {
        s.split(|c: char| !c.is_ascii_digit())
            .find(|s| !s.is_empty())
            .context("invalid vm_stat")?
            .parse::<u64>()
            .map_err(anyhow::Error::from)
    };
    let page = digits(vm.lines().next().context("no page size")?)?;
    let mut count = 0;
    for field in ["Pages free:", "Pages inactive:", "Pages speculative:"] {
        count += digits(
            vm.lines()
                .find_map(|s| s.strip_prefix(field))
                .context("missing vm_stat counter")?,
        )?;
    }
    Ok(count * page)
}

pub fn cache_budget() -> Result<usize> {
    Ok(disk()?.saturating_sub(41 * GIB) as usize)
}

fn disk() -> Result<u64> {
    let data = query("/bin/df", &["-Pk", "."])?;
    Ok(data
        .lines()
        .nth(1)
        .and_then(|l| l.split_whitespace().nth(3))
        .context("no available disk counter")?
        .parse::<u64>()?
        * 1024)
}

fn power() -> Result<bool> {
    Ok(query("/usr/bin/pmset", &["-g", "batt"])?
        .lines()
        .next()
        .is_some_and(|s| s.contains("AC Power")))
}

fn current_rss() -> Result<u64> {
    let mut info = std::mem::MaybeUninit::<libc::proc_taskinfo>::uninit();
    let len = std::mem::size_of::<libc::proc_taskinfo>() as i32;
    // SAFETY: libproc fills precisely this structure for PROC_PIDTASKINFO.
    // Only read the initialized output on a full-sized successful return.
    let bytes = unsafe {
        libc::proc_pidinfo(
            libc::getpid(),
            libc::PROC_PIDTASKINFO,
            0,
            info.as_mut_ptr().cast(),
            len,
        )
    };
    ensure!(bytes == len, "cannot observe process RSS");
    Ok(unsafe { info.assume_init() }.pti_resident_size)
}

pub struct Guard {
    _file: File,
    peak: Arc<AtomicU64>,
    done: mpsc::Sender<()>,
    watcher: Option<thread::JoinHandle<()>>,
}

impl Guard {
    pub fn acquire(wait: bool) -> Result<Self> {
        let dir = PathBuf::from(std::env::var_os("HOME").context("missing HOME")?)
            .join("Library/Application Support/LocalAI/resources");
        fs::create_dir_all(&dir)?;
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .read(true)
            .open(dir.join("heavy.lock"))?;
        let mut announced = false;
        loop {
            if let Err(e) = file.try_lock() {
                if !wait || !matches!(e, std::fs::TryLockError::WouldBlock) {
                    return Err(e).context("LocalAI heavy.lock unavailable; use --wait to queue");
                }
                if !announced {
                    eprintln!("Waiting for LocalAI heavy.lock ...");
                }
                file.lock()?;
            }
            let free = available(&query("/usr/bin/vm_stat", &[])?)?;
            let ac = power()?;
            let storage = disk()?;
            if ac && free >= MIN_FREE && storage >= 40 * GIB {
                break;
            }
            file.unlock()?;
            ensure!(
                wait,
                "need AC, 3.5 GiB available memory and 40 GiB free disk (AC {ac}, RAM {:.2} GiB, disk {:.2} GiB)",
                free as f64 / GIB as f64,
                storage as f64 / GIB as f64
            );
            if !announced {
                eprintln!("Waiting for AC, 3.5 GiB available memory and 40 GiB free disk ...");
                announced = true;
            }
            thread::sleep(Duration::from_secs(5));
        }
        let initial = current_rss()?;
        ensure!(initial < RSS_LIMIT, "initial RSS already at 3 GiB limit");
        let peak = Arc::new(AtomicU64::new(initial));
        let sample = peak.clone();
        let (done, stop) = mpsc::channel();
        let interval = Duration::from_millis(100);
        let watcher = thread::spawn(move || {
            while stop.recv_timeout(interval) == Err(mpsc::RecvTimeoutError::Timeout) {
                let rss = current_rss().unwrap_or(RSS_LIMIT);
                if rss >= RSS_LIMIT {
                    eprintln!("stopping because RSS is unobservable or exceeded 3 GiB");
                    std::process::exit(75);
                }
                sample.fetch_max(rss, Ordering::Relaxed);
            }
        });
        Ok(Self {
            _file: file,
            peak,
            done,
            watcher: Some(watcher),
        })
    }
    pub fn peak(&self) -> u64 {
        self.peak.load(Ordering::Relaxed)
    }

    pub fn before_save(&self) -> Result<()> {
        ensure!(
            power()? && disk()? >= 41 * GIB,
            "AC or 40 GiB disk reserve lost before export"
        );
        Ok(())
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        let _ = self.done.send(());
        if let Some(t) = self.watcher.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn page_size_and_flock_are_respected() {
        let vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 42.\nPages inactive:  65.\nPages speculative: 1.\n";
        assert_eq!(available(vm).unwrap(), 108 * 16384);
        assert!(available("invalid").is_err());
        let file = tempfile::NamedTempFile::new().unwrap();
        use std::os::fd::AsRawFd;
        // SAFETY: The temporary file outlives this flock. The other open file
        // description must contend with the syscall used by the Python workers.
        let r = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        assert_eq!(r, 0);
        assert!(matches!(
            file.reopen().unwrap().try_lock(),
            Err(std::fs::TryLockError::WouldBlock)
        ));
        assert!(current_rss().unwrap() > 0);
    }
}
