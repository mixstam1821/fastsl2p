//! Byte access to remote (http/https) and local resources, with range reads and retries.
//!
//! Every reference is either an `http(s)://` URL or a local path (`file://` URLs too), so the
//! same COG / STAC code reads cloud data and local copies. HTTP goes through `ureq` (rustls,
//! system proxy settings from the environment: HTTPS_PROXY, ALL_PROXY, NO_PROXY).

use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Duration;

const RETRIES: u32 = 4;

fn agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        let cfg = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(20)))
            .timeout_global(Some(Duration::from_secs(180)))
            .proxy(ureq::Proxy::try_from_env())
            .user_agent(concat!("fastsl2p/", env!("CARGO_PKG_VERSION")))
            .http_status_as_error(false)
            .build();
        ureq::Agent::new_with_config(cfg)
    })
}

/// Whether `r` is an http(s) URL.
pub fn is_url(r: &str) -> bool {
    r.starts_with("http://") || r.starts_with("https://")
}

fn local_path(r: &str) -> PathBuf {
    PathBuf::from(r.strip_prefix("file://").unwrap_or(r))
}

/// Resolves `href` relative to `base` (a URL or a local file path), like a browser does.
pub fn resolve(base: &str, href: &str) -> String {
    if is_url(href) || href.starts_with("file://") || (!is_url(base) && std::path::Path::new(href).is_absolute()) {
        return href.to_string();
    }
    if is_url(base) {
        if let Some(rest) = href.strip_prefix('/') {
            // absolute path on the same host
            let scheme_end = base.find("://").map(|i| i + 3).unwrap_or(0);
            let host_end = base[scheme_end..].find('/').map(|i| scheme_end + i).unwrap_or(base.len());
            return format!("{}/{}", &base[..host_end], rest);
        }
        let dir = &base[..base.rfind('/').map(|i| i + 1).unwrap_or(base.len())];
        return format!("{dir}{href}");
    }
    local_path(base).parent().map(|d| d.join(href).to_string_lossy().into_owned()).unwrap_or_else(|| href.to_string())
}

fn retry<T>(what: &str, mut f: impl FnMut() -> Result<T, (bool, String)>) -> Result<T, String> {
    let mut wait = Duration::from_millis(500);
    for attempt in 0..=RETRIES {
        match f() {
            Ok(v) => return Ok(v),
            Err((retriable, e)) => {
                if !retriable || attempt == RETRIES {
                    return Err(format!("{what}: {e}"));
                }
                std::thread::sleep(wait);
                wait *= 2;
            }
        }
    }
    unreachable!()
}

fn status_error(code: u16) -> (bool, String) {
    // 429 / 5xx are worth retrying; 4xx are not
    (code == 429 || code >= 500, format!("HTTP {code}"))
}

/// The whole resource.
pub fn get(r: &str) -> Result<Vec<u8>, String> {
    if !is_url(r) {
        let p = local_path(r);
        return std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()));
    }
    retry(r, || {
        let mut resp = agent().get(r).call().map_err(|e| (true, e.to_string()))?;
        let code = resp.status().as_u16();
        if code != 200 {
            return Err(status_error(code));
        }
        resp.body_mut().with_config().limit(u64::MAX).read_to_vec().map_err(|e| (true, e.to_string()))
    })
}

/// `len` bytes from `offset` (fewer only at the end of the resource).
pub fn get_range(r: &str, offset: u64, len: u64) -> Result<Vec<u8>, String> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if !is_url(r) {
        let p = local_path(r);
        let mut f = std::fs::File::open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        f.seek(SeekFrom::Start(offset)).map_err(|e| format!("{}: {e}", p.display()))?;
        let mut buf = Vec::with_capacity(len as usize);
        f.take(len).read_to_end(&mut buf).map_err(|e| format!("{}: {e}", p.display()))?;
        return Ok(buf);
    }
    retry(r, || {
        let mut resp = agent().get(r).header("Range", &format!("bytes={}-{}", offset, offset + len - 1)).call().map_err(|e| (true, e.to_string()))?;
        let code = resp.status().as_u16();
        let body = |resp: &mut ureq::http::Response<ureq::Body>| resp.body_mut().with_config().limit(u64::MAX).read_to_vec().map_err(|e| (true, e.to_string()));
        match code {
            206 => body(&mut resp),
            // server ignored the range: take the slice of the whole body
            200 => {
                let all = body(&mut resp)?;
                let s = (offset as usize).min(all.len());
                Ok(all[s..(s + len as usize).min(all.len())].to_vec())
            }
            416 => Ok(Vec::new()),
            c => Err(status_error(c)),
        }
    })
}

/// POSTs a JSON body, returns the response body.
pub fn post_json(url: &str, body: &str) -> Result<Vec<u8>, String> {
    retry(url, || {
        let mut resp = agent().post(url).header("Content-Type", "application/json").header("Accept", "application/geo+json, application/json").send(body).map_err(|e| (true, e.to_string()))?;
        let code = resp.status().as_u16();
        if code != 200 {
            let msg = resp.body_mut().read_to_string().unwrap_or_default();
            let (r, e) = status_error(code);
            return Err((r, format!("{e} {}", msg.chars().take(300).collect::<String>())));
        }
        resp.body_mut().with_config().limit(u64::MAX).read_to_vec().map_err(|e| (true, e.to_string()))
    })
}

#[cfg(test)]
mod tests {
    use super::resolve;

    #[test]
    fn resolving() {
        assert_eq!(resolve("https://h.org/a/b/item.json", "B03.tif"), "https://h.org/a/b/B03.tif");
        assert_eq!(resolve("https://h.org/a/b/item.json", "/x/B03.tif"), "https://h.org/x/B03.tif");
        assert_eq!(resolve("https://h.org/a/item.json", "https://s3/x.tif"), "https://s3/x.tif");
        assert_eq!(resolve("/data/stac/item.json", "cogs/B03.tif"), "/data/stac/cogs/B03.tif");
    }
}
