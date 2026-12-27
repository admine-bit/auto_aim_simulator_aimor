//! Optional simulation-side evidence, never used to authorize/retry a request.
use std::io::Write;
use std::sync::{Mutex, OnceLock};

fn write_line(sink: &OnceLock<Option<Mutex<std::fs::File>>>, env_key: &str, mut row: serde_json::Value) {
    let Some(sink) = sink.get_or_init(|| {
        let path = std::env::var_os(env_key)?;
        match std::fs::OpenOptions::new().create(true).append(true).open(path) {
            Ok(file) => Some(Mutex::new(file)),
            Err(error) => { eprintln!("{env_key} unavailable: {error}"); None }
        }
    }) else { return; };
    row["wall_ns"] = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos().to_string()).unwrap_or_default().into();
    if let Ok(mut file) = sink.lock() {
        if let Ok(mut bytes) = serde_json::to_vec(&row) {
            bytes.push(b'\n');
            if let Err(error) = file.write_all(&bytes) { eprintln!("{env_key} write failed: {error}"); }
        }
    }
}

pub fn emit(row: serde_json::Value) {
    static SINK: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
    write_line(&SINK, "DAEDALUS_FIRE_TRACE", row);
}

pub fn emit_scenario(row: serde_json::Value) {
    static SINK: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
    write_line(&SINK, "DAEDALUS_EVAL_SCENARIO", row);
}

pub fn scenario_enabled() -> bool {
    std::env::var_os("DAEDALUS_EVAL_SCENARIO").is_some()
}
