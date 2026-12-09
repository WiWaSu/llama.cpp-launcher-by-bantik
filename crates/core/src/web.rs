//! Поиск и чтение страниц для агента. Адреса локальной сети запрещены.
use std::{net::IpAddr, sync::OnceLock, time::Duration};

use anyhow::{bail, Context, Result};
use regex::Regex;
use reqwest::{redirect::Policy, Client, Url};
use serde_json::Value;

const PAGE_LIMIT: usize = 8000;
const USER_AGENT: &str = "Mozilla/5.0 (compatible; llm-launcher)";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SearchKind {
    Brave,
    Tavily,
    Searxng,
}

pub fn search_kind(key: &str) -> Option<SearchKind> {
    let key = key.trim();
    if key.is_empty() {
        None
    } else if key.starts_with("http://") || key.starts_with("https://") {
        Some(SearchKind::Searxng)
    } else if key.starts_with("tvly-") {
        Some(SearchKind::Tavily)
    } else {
        Some(SearchKind::Brave)
    }
}

fn client() -> Result<Client> {
    Ok(Client::builder()
        .user_agent(USER_AGENT)
        .redirect(Policy::none())
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(30))
        .build()?)
}

pub async fn search(key: &str, query: &str) -> Result<String> {
    let key = key.trim();
    let client = client()?;
    let items: Vec<(String, String, String)> = match search_kind(key) {
        None => bail!("web search is not configured, use fetch_url with a known address"),
        Some(SearchKind::Brave) => {
            let v: Value = client
                .get("https://api.search.brave.com/res/v1/web/search")
                .query(&[("q", query), ("count", "8")])
                .header("X-Subscription-Token", key)
                .header("Accept", "application/json")
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            collect(&v["web"]["results"], "description")
        }
        Some(SearchKind::Tavily) => {
            let v: Value = client
                .post("https://api.tavily.com/search")
                .bearer_auth(key)
                .json(&serde_json::json!({ "query": query, "max_results": 8 }))
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            collect(&v["results"], "content")
        }
        Some(SearchKind::Searxng) => {
            let v: Value = client
                .get(format!("{}/search", key.trim_end_matches('/')))
                .query(&[("q", query), ("format", "json")])
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            collect(&v["results"], "content").into_iter().take(8).collect()
        }
    };
    if items.is_empty() {
        return Ok("No results.".into());
    }
    Ok(items
        .into_iter()
        .map(|(t, u, d)| format!("{}\n{u}\n{}", strip_tags(&t), limit(&strip_tags(&d), 400)))
        .collect::<Vec<_>>()
        .join("\n\n"))
}

fn collect(list: &Value, snippet: &str) -> Vec<(String, String, String)> {
    list.as_array()
        .map(|a| {
            a.iter()
                .map(|r| {
                    let s = |k: &str| r[k].as_str().unwrap_or_default().to_owned();
                    (s("title"), s("url"), s(snippet))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn is_public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => !(v4.is_loopback() || v4.is_private() || v4.is_link_local() || v4.is_unspecified() || v4.is_broadcast() || v4.octets()[0] == 0),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_public(IpAddr::V4(v4));
            }
            let first = v6.segments()[0];
            !(v6.is_loopback() || v6.is_unspecified() || (first & 0xfe00) == 0xfc00 || (first & 0xffc0) == 0xfe80)
        }
    }
}

pub async fn fetch(url: &str) -> Result<String> {
    let client = client()?;
    let mut url = Url::parse(url).context("bad url")?;
    for _ in 0..6 {
        if !matches!(url.scheme(), "http" | "https") {
            bail!("only http and https addresses are allowed");
        }
        let host = url.host_str().context("url without host")?.to_owned();
        let port = url.port_or_known_default().unwrap_or(80);
        let addrs: Vec<_> = tokio::net::lookup_host((host.as_str(), port))
            .await
            .with_context(|| format!("host {host} not found"))?
            .collect();
        if addrs.is_empty() || addrs.iter().any(|a| !is_public(a.ip())) {
            bail!("local and private network addresses are blocked");
        }
        let resp = client.get(url.clone()).send().await?;
        let status = resp.status();
        if status.is_redirection() {
            let loc = resp.headers().get("location").and_then(|v| v.to_str().ok()).context("redirect without location")?;
            url = url.join(loc)?;
            continue;
        }
        if !status.is_success() {
            bail!("HTTP {}", status.as_u16());
        }
        let ctype = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_owned();
        if !ctype.is_empty() && !["text/", "json", "xml"].iter().any(|t| ctype.contains(t)) {
            bail!("not a text page ({ctype})");
        }
        let body = resp.text().await?;
        let text = if ctype.contains("html") || (ctype.is_empty() && body.to_ascii_lowercase().contains("<html")) {
            let title = re(r"(?is)<title[^>]*>(.*?)</title>").captures(&body).map(|c| strip_tags(&c[1]).trim().to_owned()).unwrap_or_default();
            format!("Title: {title}\n\n{}", html_to_text(&body))
        } else {
            body
        };
        return Ok(format!("URL: {url}\n{}", limit(&text, PAGE_LIMIT)));
    }
    bail!("too many redirects")
}

fn re(pattern: &'static str) -> Regex {
    Regex::new(pattern).expect("static regex")
}

fn tag_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| re(r#"<(?:[^>"']|"[^"]*"|'[^']*')*>"#))
}

pub fn strip_tags(html: &str) -> String {
    decode_entities(&tag_re().replace_all(html, ""))
}

fn decode_entities(s: &str) -> String {
    static R: OnceLock<Regex> = OnceLock::new();
    let r = R.get_or_init(|| re(r"&(#x[0-9a-fA-F]+|#[0-9]+|[a-zA-Z]+);"));
    r.replace_all(s, |c: &regex::Captures| {
        let e = &c[1];
        let ch = if let Some(hex) = e.strip_prefix("#x").or_else(|| e.strip_prefix("#X")) {
            u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
        } else if let Some(dec) = e.strip_prefix('#') {
            dec.parse().ok().and_then(char::from_u32)
        } else {
            match e {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some(' '),
                "mdash" => Some('—'),
                "ndash" => Some('–'),
                "hellip" => Some('…'),
                "laquo" => Some('«'),
                "raquo" => Some('»'),
                "copy" => Some('©'),
                _ => None,
            }
        };
        ch.map(String::from).unwrap_or_else(|| c[0].to_owned())
    })
    .into_owned()
}

pub fn html_to_text(html: &str) -> String {
    let mut h = html.to_owned();
    for tag in ["script", "style", "noscript", "svg", "head", "nav", "footer", "form", "iframe"] {
        let r = Regex::new(&format!(r"(?is)<{tag}\b.*?</{tag}>")).expect("tag regex");
        h = r.replace_all(&h, " ").into_owned();
    }
    if let Some(c) = re(r"(?is)<main\b[^>]*>(.*)</main>").captures(&h) {
        h = c[1].to_owned();
    } else if let Some(c) = re(r"(?is)<article\b[^>]*>(.*)</article>").captures(&h) {
        h = c[1].to_owned();
    }
    let pre = re(r"(?is)<pre\b.*?</pre>");
    let ws = re(r"\s+");
    let li = re(r"(?i)<li\b[^>]*>");
    let block = re(r"(?i)<br\s*/?>|</(p|div|li|tr|h[1-6]|blockquote|section|table|ul|ol)>");
    let br = re(r"(?i)<br\s*/?>");
    let trim = re(r"(?m)^ +| +$");
    let mut out = String::new();
    let mut last = 0;
    let plain = |s: &str, out: &mut String| {
        let s = ws.replace_all(s, " ");
        let s = li.replace_all(&s, "\n- ");
        let s = block.replace_all(&s, "\n");
        out.push_str(&trim.replace_all(&strip_tags(&s), ""));
    };
    for m in pre.find_iter(&h) {
        plain(&h[last..m.start()], &mut out);
        out.push('\n');
        out.push_str(&strip_tags(&br.replace_all(m.as_str(), "\n")));
        out.push('\n');
        last = m.end();
    }
    plain(&h[last..], &mut out);
    let out = re(r"(?m)^[-|»· \t]+$").replace_all(&out, "");
    re(r"\n{3,}").replace_all(&out, "\n\n").trim().to_owned()
}

pub fn limit(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_owned();
    }
    let cut: String = s.chars().take(max).collect();
    format!("{cut}\n…(cut, {} chars total)", s.chars().count())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_cleanup_keeps_text_and_code() {
        let html = r#"<html><head><title>T</title></head><body><nav>menu</nav><main><h1>Head</h1><p>One &amp; two</p><pre>  indented
code</pre><ul><li>a</li><li>b</li></ul></main><script>x()</script></body></html>"#;
        let t = html_to_text(html);
        assert!(t.contains("Head"));
        assert!(t.contains("One & two"));
        assert!(t.contains("  indented\ncode"));
        assert!(t.contains("- a"));
        assert!(!t.contains("menu"));
        assert!(!t.contains("x()"));
    }

    #[test]
    fn attributes_with_angle_brackets_are_stripped() {
        assert_eq!(strip_tags(r#"<span data-x='{"a":">"}'>ok</span>"#), "ok");
    }

    #[test]
    fn private_addresses_are_blocked() {
        assert!(!is_public("127.0.0.1".parse().expect("ip")));
        assert!(!is_public("192.168.1.1".parse().expect("ip")));
        assert!(!is_public("10.0.0.5".parse().expect("ip")));
        assert!(!is_public("::1".parse().expect("ip")));
        assert!(!is_public("fd00::1".parse().expect("ip")));
        assert!(is_public("8.8.8.8".parse().expect("ip")));
    }

    #[test]
    fn search_kind_detection() {
        assert_eq!(search_kind(""), None);
        assert_eq!(search_kind("tvly-abc"), Some(SearchKind::Tavily));
        assert_eq!(search_kind("http://localhost:8888"), Some(SearchKind::Searxng));
        assert_eq!(search_kind("BSAxyz"), Some(SearchKind::Brave));
    }
}
