use std::cmp::Ordering;
use std::collections::{BTreeMap, VecDeque};
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use bevy::prelude::*;
use bevy::window::{CursorGrabMode, CursorOptions, PrimaryWindow};
use bevy_inspector_egui::bevy_egui::{
    egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, Vec2},
    EguiContexts, EguiPrimaryContextPass, PrimaryEguiContext,
};
use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use serde_json::Value;

use crate::capture::{PreviewCamera, PreviewImageNode};
use crate::components::MainCamera;
use crate::config::{SimulationConfig, WaveformConfig};
use crate::systems::ballistic_hud::HudRoot;

const MAX_UDP_DATAGRAM_BYTES: usize = 65_507;
const CHANNEL_QUEUE_CAPACITY: usize = 2048;
const MAX_DRAIN_PER_FRAME: usize = 512;
const MAX_PANES: usize = 8;
const MIN_DOCK_HEIGHT: f32 = 160.0;
const MIN_PREVIEW_AREA_HEIGHT: f32 = 90.0;
const SPLITTER_THICKNESS: f32 = 6.0;
const JUSTFLOAT_TAIL: [u8; 4] = [0x00, 0x00, 0x80, 0x7F];
const TIME_WINDOW_PRESETS: &[(f64, &str)] = &[
    (2.0, "2s"),
    (5.0, "5s"),
    (10.0, "10s"),
    (20.0, "20s"),
    (30.0, "30s"),
    (60.0, "60s"),
];
const PACKET_TIME_FIELDS: &[&str] = &["1t", "command_time_s", "time", "timestamp", "t"];

// PlotJuggler / Tableau 10 style high-contrast palette on dark plot canvas.
const SERIES_PALETTE: &[Color32] = &[
    Color32::from_rgb(31, 169, 255),  // cyan-blue
    Color32::from_rgb(255, 112, 67),  // orange-red
    Color32::from_rgb(76, 217, 100),  // green
    Color32::from_rgb(255, 204, 0),   // amber
    Color32::from_rgb(191, 90, 242),  // violet
    Color32::from_rgb(255, 69, 138),  // magenta
    Color32::from_rgb(90, 200, 250),  // sky
    Color32::from_rgb(255, 159, 10),  // orange
    Color32::from_rgb(172, 224, 98),  // lime
    Color32::from_rgb(200, 200, 210), // silver
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamFormat {
    None,
    Json,
    VofaJustFloat,
}

impl StreamFormat {
    fn label(self) -> &'static str {
        match self {
            Self::None => "idle",
            Self::Json => "JSON",
            Self::VofaJustFloat => "VOFA",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParsedPacket {
    pub format: StreamFormat,
    pub packet_time: Option<f64>,
    pub values: Vec<(String, f64)>,
}

#[derive(Debug)]
struct IncomingPacket {
    received_at: Instant,
    parsed: ParsedPacket,
}

pub struct ChannelSeries {
    pub name: String,
    pub color: Color32,
    pub samples: VecDeque<(f64, f64)>,
    pub last_value: f64,
    pub min_all: f64,
    pub max_all: f64,
}

impl ChannelSeries {
    fn new(name: String, color: Color32) -> Self {
        Self {
            name,
            color,
            samples: VecDeque::new(),
            last_value: 0.0,
            min_all: f64::INFINITY,
            max_all: f64::NEG_INFINITY,
        }
    }

    fn push(&mut self, t: f64, value: f64, max_samples: usize) {
        if !t.is_finite() || !value.is_finite() {
            return;
        }
        self.samples.push_back((t, value));
        while self.samples.len() > max_samples.max(10) {
            self.samples.pop_front();
        }
        self.last_value = value;
        self.min_all = self.min_all.min(value);
        self.max_all = self.max_all.max(value);
    }

    fn trim(&mut self, max_samples: usize) {
        while self.samples.len() > max_samples.max(10) {
            self.samples.pop_front();
        }
    }

    fn clear(&mut self) {
        self.samples.clear();
        self.min_all = f64::INFINITY;
        self.max_all = f64::NEG_INFINITY;
    }

    fn value_at(&self, t: f64) -> Option<(f64, f64)> {
        if self.samples.is_empty() {
            return None;
        }
        // Binary search on monotonically increasing timestamps.
        let idx = self.samples.partition_point(|&(st, _)| st < t);
        if idx == 0 {
            return self.samples.front().copied();
        }
        if idx >= self.samples.len() {
            return self.samples.back().copied();
        }
        let prev = self.samples[idx - 1];
        let next = self.samples[idx];
        if (t - prev.0) <= (next.0 - t) {
            Some(prev)
        } else {
            Some(next)
        }
    }
}

#[derive(Clone, Debug)]
pub struct PlotPane {
    pub channels: Vec<String>,
    pub y_range: Option<(f64, f64)>,
    pub weight: f32,
}

impl Default for PlotPane {
    fn default() -> Self {
        Self {
            channels: Vec::new(),
            y_range: None,
            weight: 1.0,
        }
    }
}

pub struct WaveformBuffer {
    pub channels: BTreeMap<String, ChannelSeries>,
    pub sorted_names: Vec<String>,
    pub max_samples: usize,
    pub use_packet_time: bool,
    pub start_instant: Option<Instant>,
    pub last_packet_at: Option<Instant>,
    pub last_packet_time_raw: Option<f64>,
    pub last_t: f64,
    pub total_packets: u64,
    pub dropped_packets: u64,
    pub format: StreamFormat,
    recent_packet_times: VecDeque<Instant>,
    next_color_idx: usize,
}

impl WaveformBuffer {
    pub fn new(max_samples: usize, use_packet_time: bool) -> Self {
        Self {
            channels: BTreeMap::new(),
            sorted_names: Vec::new(),
            max_samples: max_samples.max(10),
            use_packet_time,
            start_instant: None,
            last_packet_at: None,
            last_packet_time_raw: None,
            last_t: 0.0,
            total_packets: 0,
            dropped_packets: 0,
            format: StreamFormat::None,
            recent_packet_times: VecDeque::new(),
            next_color_idx: 0,
        }
    }

    pub fn set_max_samples(&mut self, max_samples: usize) {
        let max_samples = max_samples.max(10);
        if self.max_samples != max_samples {
            self.max_samples = max_samples;
            for series in self.channels.values_mut() {
                series.trim(max_samples);
            }
        }
    }

    pub fn clear(&mut self) {
        for series in self.channels.values_mut() {
            series.clear();
        }
        self.start_instant = None;
        self.last_packet_time_raw = None;
        self.last_t = 0.0;
        self.total_packets = 0;
        self.recent_packet_times.clear();
    }

    pub fn ingest(&mut self, received_at: Instant, parsed: ParsedPacket) {
        let start = *self.start_instant.get_or_insert(received_at);
        let wall_t = received_at.saturating_duration_since(start).as_secs_f64();

        let sample_t = if self.use_packet_time {
            if let Some(pkt_t) = parsed.packet_time.filter(|v| v.is_finite()) {
                // If vision restarts and packet time jumps backwards, rebase time so curves keep going.
                if let Some(prev) = self.last_packet_time_raw {
                    if pkt_t + 0.5 < prev {
                        self.start_instant = Some(received_at);
                        for series in self.channels.values_mut() {
                            series.clear();
                        }
                        self.last_t = 0.0;
                    }
                }
                self.last_packet_time_raw = Some(pkt_t);
                if pkt_t >= self.last_t || self.total_packets == 0 {
                    pkt_t
                } else {
                    self.last_t
                }
            } else {
                wall_t.max(self.last_t)
            }
        } else {
            wall_t.max(self.last_t)
        };

        self.last_t = sample_t;
        self.last_packet_at = Some(received_at);
        self.format = parsed.format;
        self.total_packets += 1;
        self.recent_packet_times.push_back(received_at);
        while self
            .recent_packet_times
            .front()
            .is_some_and(|t| received_at.saturating_duration_since(*t) > Duration::from_secs(2))
        {
            self.recent_packet_times.pop_front();
        }

        let mut added_channel = false;
        for (name, value) in parsed.values {
            if !value.is_finite() {
                continue;
            }
            if let Some(series) = self.channels.get_mut(&name) {
                series.push(sample_t, value, self.max_samples);
            } else {
                let color = SERIES_PALETTE[self.next_color_idx % SERIES_PALETTE.len()];
                self.next_color_idx += 1;
                let mut series = ChannelSeries::new(name.clone(), color);
                series.push(sample_t, value, self.max_samples);
                self.channels.insert(name, series);
                added_channel = true;
            }
        }
        if added_channel {
            self.sorted_names = self.channels.keys().cloned().collect();
            self.sorted_names.sort_by(|a, b| natural_cmp(a, b));
        }
    }

    pub fn packet_rate_hz(&self, now: Instant) -> f64 {
        let window = Duration::from_secs(2);
        let count = self
            .recent_packet_times
            .iter()
            .filter(|t| now.saturating_duration_since(**t) <= window)
            .count();
        if count <= 1 {
            return 0.0;
        }
        let oldest = self
            .recent_packet_times
            .iter()
            .find(|t| now.saturating_duration_since(**t) <= window)
            .copied()
            .unwrap_or(now);
        let span = now.saturating_duration_since(oldest).as_secs_f64();
        if span <= 1e-3 {
            0.0
        } else {
            (count as f64 - 1.0) / span
        }
    }
}

struct UdpListener {
    bind_addr: String,
    rx: Receiver<IncomingPacket>,
    stop: Arc<AtomicBool>,
    dropped: Arc<std::sync::atomic::AtomicU64>,
    thread: Option<JoinHandle<()>>,
    error: Option<String>,
}

impl UdpListener {
    fn start(bind_addr: &str) -> Self {
        let (tx, rx) = bounded(CHANNEL_QUEUE_CAPACITY);
        let stop = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(std::sync::atomic::AtomicU64::new(0));

        let addr: SocketAddr = match bind_addr.parse() {
            Ok(a) => a,
            Err(e) => {
                return Self {
                    bind_addr: bind_addr.to_string(),
                    rx,
                    stop,
                    dropped,
                    thread: None,
                    error: Some(format!("invalid bind address: {e}")),
                };
            }
        };

        let socket = match UdpSocket::bind(addr) {
            Ok(s) => s,
            Err(e) => {
                return Self {
                    bind_addr: bind_addr.to_string(),
                    rx,
                    stop,
                    dropped,
                    thread: None,
                    error: Some(format!("bind {addr} failed: {e}")),
                };
            }
        };

        let _ = socket.set_read_timeout(Some(Duration::from_millis(100)));
        let stop_flag = stop.clone();
        let dropped_counter = dropped.clone();
        let thread = thread::Builder::new()
            .name("waveform-udp".to_string())
            .spawn(move || udp_receiver_loop(socket, tx, stop_flag, dropped_counter))
            .ok();

        if thread.is_some() {
            info!("[waveform] listening for vision UDP telemetry on {addr}");
        }

        Self {
            bind_addr: bind_addr.to_string(),
            rx,
            stop,
            dropped,
            thread,
            error: None,
        }
    }
}

impl Drop for UdpListener {
    fn drop(&mut self) {
        self.stop.store(true, AtomicOrdering::Release);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn udp_receiver_loop(
    socket: UdpSocket,
    tx: Sender<IncomingPacket>,
    stop: Arc<AtomicBool>,
    dropped: Arc<std::sync::atomic::AtomicU64>,
) {
    let mut buf = vec![0u8; MAX_UDP_DATAGRAM_BYTES];
    while !stop.load(AtomicOrdering::Acquire) {
        match socket.recv_from(&mut buf) {
            Ok((len, _src)) => {
                let received_at = Instant::now();
                if let Some(parsed) = parse_datagram(&buf[..len]) {
                    match tx.try_send(IncomingPacket {
                        received_at,
                        parsed,
                    }) {
                        Ok(()) => {}
                        Err(TrySendError::Full(_)) => {
                            dropped.fetch_add(1, AtomicOrdering::Relaxed);
                        }
                        Err(TrySendError::Disconnected(_)) => break,
                    }
                }
            }
            Err(err)
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.kind() == std::io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(err) => {
                warn!("[waveform] UDP recv error: {err}");
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

pub fn parse_datagram(data: &[u8]) -> Option<ParsedPacket> {
    if data.is_empty() {
        return None;
    }
    if let Some(parsed) = parse_vofa_justfloat(data) {
        return Some(parsed);
    }
    parse_json_packet(data)
}

fn parse_vofa_justfloat(data: &[u8]) -> Option<ParsedPacket> {
    if data.len() < JUSTFLOAT_TAIL.len() + 4 {
        return None;
    }
    if !data.ends_with(&JUSTFLOAT_TAIL) {
        return None;
    }
    let payload = &data[..data.len() - JUSTFLOAT_TAIL.len()];
    if !payload.len().is_multiple_of(4) {
        return None;
    }
    let count = payload.len() / 4;
    let mut values = Vec::with_capacity(count);
    for (idx, chunk) in payload.chunks_exact(4).enumerate() {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
        if v.is_finite() {
            values.push((format!("CH{idx}"), v));
        }
    }
    if values.is_empty() {
        return None;
    }
    Some(ParsedPacket {
        format: StreamFormat::VofaJustFloat,
        packet_time: None,
        values,
    })
}

fn parse_json_packet(data: &[u8]) -> Option<ParsedPacket> {
    let value: Value = serde_json::from_slice(data).ok()?;
    let mut values = Vec::new();
    flatten_json("", &value, &mut values);
    if values.is_empty() {
        return None;
    }
    let packet_time = PACKET_TIME_FIELDS.iter().find_map(|key| {
        values
            .iter()
            .find(|(name, v)| name == key && v.is_finite())
            .map(|(_, v)| *v)
    });
    Some(ParsedPacket {
        format: StreamFormat::Json,
        packet_time,
        values,
    })
}

fn flatten_json(prefix: &str, value: &Value, out: &mut Vec<(String, f64)>) {
    match value {
        Value::Number(num) => {
            if let Some(v) = num.as_f64() {
                if v.is_finite() && !prefix.is_empty() {
                    out.push((prefix.to_string(), v));
                }
            }
        }
        Value::Bool(b) => {
            if !prefix.is_empty() {
                out.push((prefix.to_string(), if *b { 1.0 } else { 0.0 }));
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                let path = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}/{k}")
                };
                flatten_json(&path, v, out);
            }
        }
        Value::Array(items) => {
            for (idx, v) in items.iter().enumerate() {
                let path = if prefix.is_empty() {
                    format!("CH{idx}")
                } else {
                    format!("{prefix}/{idx}")
                };
                flatten_json(&path, v, out);
            }
        }
        Value::Null | Value::String(_) => {}
    }
}

fn split_num_prefix(s: &str) -> (Option<u64>, &str) {
    let end = s.bytes().take_while(|c| c.is_ascii_digit()).count();
    if end > 0 {
        (s[..end].parse::<u64>().ok(), &s[end..])
    } else {
        (None, s)
    }
}

/// Natural numeric-prefix sort so `2gimbal_yaw` precedes `10plan_yaw`.
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    match (split_num_prefix(a), split_num_prefix(b)) {
        ((Some(na), ra), (Some(nb), rb)) => na.cmp(&nb).then_with(|| ra.cmp(rb)),
        ((Some(_), _), (None, _)) => Ordering::Less,
        ((None, _), (Some(_), _)) => Ordering::Greater,
        ((None, _), (None, _)) => a.cmp(b),
    }
}

#[derive(Resource)]
pub struct WaveformState {
    pub open: bool,
    pub paused: bool,
    pub live_follow: bool,
    pub time_window_s: f64,
    pub x_range: Option<(f64, f64)>,
    pub search: String,
    pub active_pane: usize,
    pub panes: Vec<PlotPane>,
    pub buffer: WaveformBuffer,
    listener: UdpListener,
    auto_populated: bool,
    hovered_time: Option<f64>,
    pub show_sidebar: bool,
    pub panel_height: f32,
    pub default_panel_height: f32,
    pub split_horizontal: bool,
    pub maximized_pane: Option<usize>,
    pub pre_maximize_height: f32,
    pub last_screen_h: f32,
    pub last_screen_w: f32,
    released_cursor_on_start: bool,
}

impl WaveformState {
    pub fn from_config(cfg: &WaveformConfig) -> Self {
        let default_h = cfg.panel_height.clamp(MIN_DOCK_HEIGHT, 900.0);
        Self {
            open: cfg.open_on_start,
            paused: false,
            live_follow: true,
            time_window_s: cfg.time_window_s.clamp(0.5, 300.0),
            x_range: None,
            search: String::new(),
            active_pane: 0,
            panes: vec![PlotPane::default()],
            buffer: WaveformBuffer::new(cfg.max_samples, cfg.use_packet_time),
            listener: UdpListener::start(&cfg.bind),
            auto_populated: false,
            hovered_time: None,
            show_sidebar: true,
            panel_height: if cfg.open_on_start { default_h } else { 0.0 },
            default_panel_height: default_h,
            split_horizontal: true,
            maximized_pane: None,
            pre_maximize_height: default_h,
            last_screen_h: 980.0,
            last_screen_w: 1600.0,
            released_cursor_on_start: false,
        }
    }

    fn apply_config(&mut self, cfg: &WaveformConfig) {
        self.buffer.set_max_samples(cfg.max_samples);
        self.buffer.use_packet_time = cfg.use_packet_time;
        self.default_panel_height = cfg.panel_height.clamp(MIN_DOCK_HEIGHT, 900.0);
        if self.listener.bind_addr != cfg.bind {
            self.listener = UdpListener::start(&cfg.bind);
        }
    }

    pub fn add_plot_pane(&mut self) {
        if self.panes.len() >= MAX_PANES {
            return;
        }
        self.maximized_pane = None;
        self.panes.push(PlotPane::default());
        self.active_pane = self.panes.len() - 1;
        // When adding panes makes existing space tight, grow the dock so the preview shrinks cleanly.
        let count = self.panes.len();
        let avail_plot_w = if self.show_sidebar {
            (self.last_screen_w - 255.0).max(240.0)
        } else {
            (self.last_screen_w - 24.0).max(240.0)
        };
        if self.split_horizontal && count > 2 && avail_plot_w / (count as f32) < 320.0 {
            self.split_horizontal = false;
        }
        let max_h = self.last_screen_h.max(MIN_DOCK_HEIGHT);
        if !self.split_horizontal {
            let needed = (count as f32 * 165.0 + 52.0).min(max_h);
            if self.panel_height < needed {
                self.panel_height = needed;
            }
        } else if count >= 2 && self.panel_height < self.default_panel_height {
            self.panel_height = self.default_panel_height.min(max_h);
        }
    }

    pub fn remove_plot_pane(&mut self, idx: usize) {
        if self.panes.len() <= 1 || idx >= self.panes.len() {
            return;
        }
        self.panes.remove(idx);
        if let Some(max_idx) = self.maximized_pane {
            if max_idx == idx {
                self.maximized_pane = None;
                self.panel_height = self.pre_maximize_height.clamp(MIN_DOCK_HEIGHT, self.last_screen_h.max(MIN_DOCK_HEIGHT));
            } else if max_idx > idx {
                self.maximized_pane = Some(max_idx - 1);
            }
        }
        if self.active_pane >= self.panes.len() {
            self.active_pane = self.panes.len().saturating_sub(1);
        }
    }

    pub fn toggle_maximize_pane(&mut self, idx: usize) {
        if idx >= self.panes.len() {
            return;
        }
        if self.maximized_pane == Some(idx) {
            self.maximized_pane = None;
            self.panel_height = self
                .pre_maximize_height
                .clamp(MIN_DOCK_HEIGHT, self.last_screen_h.max(MIN_DOCK_HEIGHT));
        } else {
            if self.maximized_pane.is_none() {
                self.pre_maximize_height = self.panel_height.max(MIN_DOCK_HEIGHT);
            }
            self.maximized_pane = Some(idx);
            self.active_pane = idx;
            self.panel_height = self.last_screen_h.max(MIN_DOCK_HEIGHT);
        }
    }

    pub fn adjust_pane_splitter(&mut self, idx: usize, delta_px: f32, total_px: f32) {
        if idx + 1 >= self.panes.len() || total_px <= 1.0 {
            return;
        }
        let sum_w: f32 = self.panes.iter().map(|p| p.weight.max(0.2)).sum();
        let dw = (delta_px / total_px) * sum_w;
        let pair = self.panes[idx].weight.max(0.2) + self.panes[idx + 1].weight.max(0.2);
        let min_w = (pair * 0.15).max(0.2);
        let new_a = (self.panes[idx].weight + dw).clamp(min_w, (pair - min_w).max(min_w));
        self.panes[idx].weight = new_a;
        self.panes[idx + 1].weight = (pair - new_a).max(min_w);
    }

    pub fn equalize_pane_weights(&mut self) {
        for pane in &mut self.panes {
            pane.weight = 1.0;
        }
    }

    fn drain_incoming(&mut self) {
        self.buffer.dropped_packets = self.listener.dropped.load(AtomicOrdering::Relaxed);
        let mut drained = 0usize;
        while drained < MAX_DRAIN_PER_FRAME {
            match self.listener.rx.try_recv() {
                Ok(pkt) => {
                    self.buffer.ingest(pkt.received_at, pkt.parsed);
                    drained += 1;
                }
                Err(_) => break,
            }
        }
        // On first incoming stream, auto-select a helpful default pair so the plot is alive right away.
        if !self.auto_populated && !self.buffer.sorted_names.is_empty() {
            self.auto_populated = true;
            if self.panes.iter().all(|p| p.channels.is_empty()) {
                let preferred_yaw = ["2gimbal_yaw", "10plan_yaw", "6real_yaw"];
                let preferred_pitch = ["4gimbal_pitch", "13plan_pitch", "8real_pitch"];
                let yaw: Vec<String> = preferred_yaw
                    .iter()
                    .filter(|k| self.buffer.channels.contains_key(**k))
                    .map(|k| (*k).to_string())
                    .collect();
                let pitch: Vec<String> = preferred_pitch
                    .iter()
                    .filter(|k| self.buffer.channels.contains_key(**k))
                    .map(|k| (*k).to_string())
                    .collect();
                if !yaw.is_empty() && !pitch.is_empty() {
                    self.panes = vec![
                        PlotPane {
                            channels: yaw,
                            y_range: None,
                            weight: 1.0,
                        },
                        PlotPane {
                            channels: pitch,
                            y_range: None,
                            weight: 1.0,
                        },
                    ];
                } else {
                    for name in self.buffer.sorted_names.iter().take(2) {
                        self.panes[0].channels.push(name.clone());
                    }
                }
            }
        }
    }

    fn toggle_channel_in_pane(&mut self, pane_idx: usize, name: &str) {
        if self.panes.is_empty() {
            self.panes.push(PlotPane::default());
        }
        let idx = pane_idx.min(self.panes.len() - 1);
        let pane = &mut self.panes[idx];
        if let Some(pos) = pane.channels.iter().position(|c| c == name) {
            pane.channels.remove(pos);
        } else {
            pane.channels.push(name.to_string());
        }
        pane.y_range = None;
    }

    fn toggle_channel_in_active_pane(&mut self, name: &str) {
        self.toggle_channel_in_pane(self.active_pane, name);
    }

    fn add_channel_to_pane(&mut self, pane_idx: usize, name: &str) {
        if self.panes.is_empty() {
            self.panes.push(PlotPane::default());
        }
        let idx = pane_idx.min(self.panes.len() - 1);
        let pane = &mut self.panes[idx];
        if !pane.channels.iter().any(|c| c == name) {
            pane.channels.push(name.to_string());
            pane.y_range = None;
        }
    }

    fn reset_view(&mut self) {
        self.live_follow = true;
        self.paused = false;
        self.x_range = None;
        for pane in &mut self.panes {
            pane.y_range = None;
        }
    }

    fn current_x_range(&self) -> (f64, f64) {
        if let Some((x0, x1)) = self.x_range {
            if x1 > x0 {
                return (x0, x1);
            }
        }
        let end = self.buffer.last_t;
        let span = self.time_window_s.max(0.5);
        let start = (end - span).max(0.0);
        (start, (start + span).max(end))
    }

    fn apply_preset(&mut self, preset: &str) {
        let pick = |names: &[&str], buf: &WaveformBuffer| -> Vec<String> {
            names
                .iter()
                .filter(|n| buf.channels.contains_key(**n))
                .map(|n| (*n).to_string())
                .collect()
        };
        let new_panes = match preset {
            "Yaw/Pitch" => vec![
                PlotPane {
                    channels: pick(&["2gimbal_yaw", "6real_yaw", "7target_yaw", "10plan_yaw"], &self.buffer),
                    y_range: None,
                    weight: 1.0,
                },
                PlotPane {
                    channels: pick(
                        &["4gimbal_pitch", "8real_pitch", "9target_pitch", "13plan_pitch"],
                        &self.buffer,
                    ),
                    y_range: None,
                    weight: 1.0,
                },
            ],
            "Vel/Acc" => vec![
                PlotPane {
                    channels: pick(&["3gimbal_yaw_vel", "11plan_yaw_vel", "23w"], &self.buffer),
                    y_range: None,
                    weight: 1.0,
                },
                PlotPane {
                    channels: pick(&["5gimbal_pitch_vel", "12plan_yaw_acc", "15plan_pitch_acc"], &self.buffer),
                    y_range: None,
                    weight: 1.0,
                },
            ],
            "Fire/Dist" => vec![
                PlotPane {
                    channels: pick(&["16fire", "18kaihuo"], &self.buffer),
                    y_range: None,
                    weight: 1.0,
                },
                PlotPane {
                    channels: pick(&["17dist", "19target_z", "21target_x"], &self.buffer),
                    y_range: None,
                    weight: 1.0,
                },
            ],
            _ => return,
        };
        if new_panes.iter().any(|p| !p.channels.is_empty()) {
            self.panes = new_panes;
            self.active_pane = 0;
            self.maximized_pane = None;
        }
    }
}

#[derive(Resource, Default, Clone, Copy, Debug)]
pub struct UiInputCapture {
    pub wants_pointer: bool,
    pub wants_keyboard: bool,
}

pub struct WaveformPlugin;

impl Plugin for WaveformPlugin {
    fn build(&self, app: &mut App) {
        let config = app.world().resource::<SimulationConfig>().waveform.clone();
        app.init_resource::<UiInputCapture>()
            .insert_resource(WaveformState::from_config(&config))
            .add_systems(
                Update,
                (
                    ensure_primary_egui_context,
                    toggle_waveform_hotkey,
                    ingest_waveform_packets,
                    sync_preview_layout,
                ),
            )
            .add_systems(EguiPrimaryContextPass, draw_waveform_ui);
    }
}

/// Ensures egui renders onto the visible `PreviewCamera` when Talos/ROS2 capture disables `MainCamera`.
fn ensure_primary_egui_context(
    mut commands: Commands,
    existing: Query<Entity, With<PrimaryEguiContext>>,
    preview_cam: Query<Entity, With<PreviewCamera>>,
    main_cam: Query<Entity, With<MainCamera>>,
) {
    if !existing.is_empty() {
        return;
    }
    if let Ok(preview) = preview_cam.single() {
        commands.entity(preview).insert(PrimaryEguiContext);
    } else if let Ok(main) = main_cam.single() {
        commands.entity(main).insert(PrimaryEguiContext);
    }
}

fn toggle_waveform_hotkey(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut state: ResMut<WaveformState>,
    mut cursor_options: Single<&mut CursorOptions>,
) {
    if !state.released_cursor_on_start {
        state.released_cursor_on_start = true;
        if state.open {
            cursor_options.visible = true;
            cursor_options.grab_mode = CursorGrabMode::None;
        }
    }
    if keyboard.just_pressed(KeyCode::F4) {
        state.open = !state.open;
        if state.open {
            cursor_options.visible = true;
            cursor_options.grab_mode = CursorGrabMode::None;
            if state.panel_height < 140.0 {
                state.panel_height = state.default_panel_height;
            }
        } else {
            state.panel_height = 0.0;
        }
    }
}

/// Sizes the video preview and optical scope HUD cleanly in the upper region above the waveform dock.
fn sync_preview_layout(
    mut commands: Commands,
    config: Res<SimulationConfig>,
    state: Res<WaveformState>,
    window: Single<&Window, With<PrimaryWindow>>,
    preview_cam: Query<Entity, With<PreviewCamera>>,
    mut preview_nodes: Query<
        (Entity, &mut Node, Option<&UiTargetCamera>),
        (With<PreviewImageNode>, Without<HudRoot>),
    >,
    mut hud_roots: Query<&mut Node, (With<HudRoot>, Without<PreviewImageNode>)>,
    mut last_logged: Local<(u32, u32, i32, bool)>,
) {
    let win_w = window.width().max(1.0);
    let win_h = window.height().max(1.0);
    let dock_h = if state.open {
        state.panel_height.clamp(0.0, win_h)
    } else {
        0.0
    };
    let avail_h = (win_h - dock_h).max(0.0);
    let hide_preview = state.open && avail_h < MIN_PREVIEW_AREA_HEIGHT;
    let aspect = config.capture.color.width.max(1) as f32 / config.capture.color.height.max(1) as f32;
    let scale = if state.open {
        config.waveform.preview_scale.clamp(0.4, 1.0)
    } else {
        1.0
    };
    let safe_avail_h = avail_h.max(1.0);
    let mut target_h = safe_avail_h * scale;
    let mut target_w = target_h * aspect;
    if target_w > win_w * scale {
        target_w = win_w * scale;
        target_h = target_w / aspect;
    }
    let left = ((win_w - target_w) * 0.5).max(0.0);
    let top = ((safe_avail_h - target_h) * 0.5).max(0.0);
    let target_camera = preview_cam.single().ok();
    let mut preview_count = 0usize;

    for (entity, mut node, current_target) in preview_nodes.iter_mut() {
        preview_count += 1;
        node.position_type = PositionType::Absolute;
        node.display = if hide_preview {
            Display::None
        } else {
            Display::Flex
        };
        node.left = Val::Px(left);
        node.top = Val::Px(top);
        node.width = Val::Px(target_w);
        node.height = Val::Px(target_h);
        if let Some(cam) = target_camera {
            if current_target.is_none_or(|t| t.0 != cam) {
                commands.entity(entity).insert(UiTargetCamera(cam));
            }
        }
    }
    for mut node in hud_roots.iter_mut() {
        node.position_type = PositionType::Absolute;
        node.left = Val::Px(left);
        node.top = Val::Px(top);
        node.width = Val::Px(if hide_preview { 0.0 } else { target_w });
        node.height = Val::Px(if hide_preview { 0.0 } else { target_h });
    }

    let sig = (win_w.round() as u32, win_h.round() as u32, dock_h.round() as i32, preview_count > 0);
    if *last_logged != sig {
        *last_logged = sig;
        info!(
            "[waveform] layout win={:.0}x{:.0} phys={}x{} sf={:.2} dock={:.0} preview=({:.0},{:.0} {:.0}x{:.0}) preview_nodes={} preview_cam={}",
            win_w,
            win_h,
            window.physical_width(),
            window.physical_height(),
            window.scale_factor(),
            dock_h,
            left,
            top,
            target_w,
            target_h,
            preview_count,
            target_camera.is_some(),
        );
    }
}

fn ingest_waveform_packets(
    config: Res<SimulationConfig>,
    mut state: ResMut<WaveformState>,
) {
    if config.is_changed() {
        state.apply_config(&config.waveform);
    }
    state.drain_incoming();
}

fn draw_waveform_ui(
    mut contexts: EguiContexts,
    mut state: ResMut<WaveformState>,
    mut ui_capture: ResMut<UiInputCapture>,
) {
    let Ok(ctx) = contexts.ctx_mut() else {
        ui_capture.wants_pointer = false;
        ui_capture.wants_keyboard = false;
        return;
    };

    let now = Instant::now();
    let hz = state.buffer.packet_rate_hz(now);

    if !state.open {
        state.panel_height = 0.0;
        // Compact corner pill so the user can see live telemetry rate and open with one click or F4.
        egui::Area::new(egui::Id::new("waveform_collapsed_pill"))
            .anchor(Align2::RIGHT_TOP, Vec2::new(-12.0, 12.0))
            .show(ctx, |ui| {
                let frame = egui::Frame::default()
                    .fill(Color32::from_rgba_unmultiplied(18, 22, 28, 220))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(70, 82, 98)))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::symmetric(8, 4));
                frame.show(ui, |ui| {
                    let dot_color = if hz > 0.5 {
                        Color32::from_rgb(76, 217, 100)
                    } else {
                        Color32::from_rgb(130, 140, 155)
                    };
                    let label = format!(
                        "Waveform  {:.0} Hz  ({} ch)  [F4]",
                        hz,
                        state.buffer.channels.len()
                    );
                    ui.horizontal(|ui| {
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::new(8.0, 8.0), Sense::hover());
                        ui.painter().circle_filled(dot_rect.center(), 3.5, dot_color);
                        if ui
                            .add(egui::Button::new(label).frame(false))
                            .clicked()
                        {
                            state.open = true;
                            state.panel_height = state.default_panel_height;
                        }
                    });
                });
            });
        ui_capture.wants_pointer = ctx.is_pointer_over_egui() || ctx.egui_wants_pointer_input();
        ui_capture.wants_keyboard = ctx.egui_wants_keyboard_input();
        return;
    }

    let screen = ctx.content_rect();
    state.last_screen_w = screen.width().max(320.0);
    state.last_screen_h = screen.height().max(240.0);
    if state.maximized_pane.is_some() {
        state.panel_height = state.last_screen_h;
    } else {
        state.panel_height = state
            .panel_height
            .clamp(MIN_DOCK_HEIGHT, state.last_screen_h);
    }
    let dock_h = state.panel_height;

    let dock_frame = egui::Frame::default()
        .fill(Color32::from_rgb(16, 19, 24))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 66, 80)))
        .inner_margin(egui::Margin::symmetric(8, 4));

    #[allow(deprecated)]
    let panel_response = egui::Panel::bottom("waveform_dock")
        .resizable(false)
        .exact_size(dock_h)
        .frame(dock_frame)
        .show(ctx, |ui| {
            // Top drag handle bar: drag UP to grow waveform dock (auto-shrinking video preview).
            let (bar_rect, bar_resp) = ui.allocate_exact_size(
                Vec2::new(ui.available_width().max(120.0), 8.0),
                Sense::click_and_drag(),
            );
            let bar_active = bar_resp.hovered() || bar_resp.dragged();
            if bar_active {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
            }
            let grip_color = if bar_active {
                Color32::from_rgb(90, 175, 255)
            } else {
                Color32::from_rgb(72, 84, 102)
            };
            ui.painter().line_segment(
                [
                    Pos2::new(bar_rect.center().x - 36.0, bar_rect.center().y),
                    Pos2::new(bar_rect.center().x + 36.0, bar_rect.center().y),
                ],
                Stroke::new(2.0_f32, grip_color),
            );
            if bar_resp.dragged() {
                state.maximized_pane = None;
                state.panel_height = (state.panel_height - bar_resp.drag_delta().y)
                    .clamp(MIN_DOCK_HEIGHT, state.last_screen_h);
            }
            if bar_resp.double_clicked() {
                state.maximized_pane = None;
                let expanded = (state.last_screen_h * 0.82).max(MIN_DOCK_HEIGHT);
                if (state.panel_height - expanded).abs() < 24.0 {
                    state.panel_height = state.default_panel_height;
                } else {
                    state.panel_height = expanded;
                }
            }
            bar_resp.on_hover_text("Drag to resize waveform area (double-click to toggle expand)");

            draw_toolbar(ui, &mut state, now, hz);
            ui.separator();

            let available_h = ui.available_height().max(90.0);
            ui.horizontal_top(|ui| {
                if state.show_sidebar {
                    ui.allocate_ui_with_layout(
                        Vec2::new(235.0, available_h),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| draw_channel_sidebar(ui, &mut state),
                    );
                    ui.separator();
                }

                ui.allocate_ui_with_layout(
                    Vec2::new(ui.available_width().max(240.0), available_h),
                    egui::Layout::top_down(egui::Align::LEFT),
                    |ui| draw_plot_stack(ui, &mut state),
                );
            });
        });

    let _ = panel_response;
    ui_capture.wants_pointer = ctx.is_pointer_over_egui() || ctx.egui_wants_pointer_input();
    ui_capture.wants_keyboard = ctx.egui_wants_keyboard_input();
    if !state.paused && state.live_follow && hz > 0.0 {
        ctx.request_repaint();
    }
}

fn draw_toolbar(ui: &mut egui::Ui, state: &mut WaveformState, now: Instant, hz: f64) {
    ui.horizontal_wrapped(|ui| {
        let side_label = if state.show_sidebar { "Hide Ch" } else { "Show Ch" };
        if ui.button(side_label).clicked() {
            state.show_sidebar = !state.show_sidebar;
        }

        let pause_label = if state.paused { "Resume" } else { "Pause" };
        if ui.button(pause_label).clicked() {
            state.paused = !state.paused;
            if state.paused {
                state.x_range = Some(state.current_x_range());
                state.live_follow = false;
            } else {
                state.live_follow = true;
                state.x_range = None;
            }
        }

        if ui
            .selectable_label(state.live_follow && !state.paused, "Live")
            .clicked()
        {
            state.live_follow = true;
            state.paused = false;
            state.x_range = None;
        }

        if ui.button("Auto Y").clicked() {
            for pane in &mut state.panes {
                pane.y_range = None;
            }
        }

        if ui.button("Reset").clicked() {
            state.reset_view();
        }

        if ui.button("Clear").clicked() {
            state.buffer.clear();
            state.x_range = None;
            state.live_follow = true;
            state.hovered_time = None;
        }

        ui.separator();
        ui.label("Win:");
        for &(secs, label) in TIME_WINDOW_PRESETS {
            let selected = (state.time_window_s - secs).abs() < 1e-3 && state.x_range.is_none();
            if ui.selectable_label(selected, label).clicked() {
                state.time_window_s = secs;
                if state.live_follow {
                    state.x_range = None;
                } else {
                    let (_, end) = state.current_x_range();
                    let start = (end - secs).max(0.0);
                    state.x_range = Some((start, start + secs));
                }
            }
        }

        ui.separator();
        if state.panes.len() < MAX_PANES && ui.button("+ Plot").clicked() {
            state.add_plot_pane();
        }
        let split_label = if state.split_horizontal { "Layout: Row" } else { "Layout: Col" };
        if ui.button(split_label).clicked() {
            state.split_horizontal = !state.split_horizontal;
        }
        if state.panes.len() > 1 && ui.button("Equalize").clicked() {
            state.equalize_pane_weights();
        }
        if let Some(max_idx) = state.maximized_pane {
            if ui.button("Restore").clicked() {
                state.toggle_maximize_pane(max_idx);
            }
        }
        if ui.button("Hide (F4)").clicked() {
            state.open = false;
            state.maximized_pane = None;
            state.panel_height = 0.0;
        }

        ui.separator();
        if let Some(err) = &state.listener.error {
            ui.colored_label(Color32::from_rgb(255, 95, 86), format!("UDP ERROR: {err}"));
        } else {
            let age_text = state
                .buffer
                .last_packet_at
                .map(|t| format!("{:.1}s ago", now.saturating_duration_since(t).as_secs_f64()))
                .unwrap_or_else(|| "waiting".to_string());
            let status_color = if hz > 0.5 {
                Color32::from_rgb(76, 217, 100)
            } else {
                Color32::from_rgb(160, 170, 185)
            };
            ui.colored_label(
                status_color,
                format!(
                    "UDP {} | {} | {:.1} Hz | {} pkt | {} | {} ch",
                    state.listener.bind_addr,
                    state.buffer.format.label(),
                    hz,
                    state.buffer.total_packets,
                    age_text,
                    state.buffer.channels.len(),
                ),
            );
            if state.buffer.dropped_packets > 0 {
                ui.colored_label(
                    Color32::from_rgb(255, 190, 50),
                    format!("drop {}", state.buffer.dropped_packets),
                );
            }
        }
    });
}

fn draw_channel_sidebar(ui: &mut egui::Ui, state: &mut WaveformState) {
    ui.horizontal(|ui| {
        ui.label("Search:");
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .desired_width(120.0)
                .hint_text("filter..."),
        );
        if !state.search.is_empty() && ui.small_button("x").clicked() {
            state.search.clear();
        }
    });

    // Quick PlotJuggler-like group buttons for common imca vision fields.
    if state.buffer.channels.contains_key("2gimbal_yaw")
        || state.buffer.channels.contains_key("10plan_yaw")
    {
        ui.horizontal_wrapped(|ui| {
            ui.label("Group:");
            for preset in ["Yaw/Pitch", "Vel/Acc", "Fire/Dist"] {
                if ui.small_button(preset).clicked() {
                    state.apply_preset(preset);
                }
            }
        });
    }

    let active_idx = state.active_pane.min(state.panes.len().saturating_sub(1));
    ui.horizontal_wrapped(|ui| {
        ui.label(format!("Target #{}", active_idx + 1));
        if state.panes.len() < MAX_PANES && ui.small_button("+ Plot").clicked() {
            state.add_plot_pane();
        }
        if ui.small_button("Clear Plot").clicked() {
            if let Some(pane) = state.panes.get_mut(active_idx) {
                pane.channels.clear();
                pane.y_range = None;
            }
        }
    });

    ui.separator();

    let query = state.search.trim().to_ascii_lowercase();
    let names = state.buffer.sorted_names.clone();

    egui::ScrollArea::vertical()
        .id_salt("waveform_channel_list")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if names.is_empty() {
                ui.colored_label(
                    Color32::from_rgb(155, 165, 180),
                    "Waiting for UDP packets...\nJSON (Plotter::plot) or\nVOFA JustFloat supported.",
                );
                return;
            }
            for name in names {
                if !query.is_empty() && !name.to_ascii_lowercase().contains(&query) {
                    continue;
                }
                let (color, last_value) = match state.buffer.channels.get(&name) {
                    Some(ch) => (ch.color, ch.last_value),
                    None => continue,
                };
                let mut checked = state
                    .panes
                    .get(active_idx)
                    .is_some_and(|p| p.channels.contains(&name));
                ui.horizontal(|ui| {
                    let (swatch, _) =
                        ui.allocate_exact_size(Vec2::new(8.0, 12.0), Sense::hover());
                    ui.painter().rect_filled(swatch, CornerRadius::same(2), color);
                    if ui.checkbox(&mut checked, "").changed() {
                        state.toggle_channel_in_active_pane(&name);
                    }
                    let text_resp = ui
                        .add(
                            egui::Button::selectable(
                                checked,
                                egui::RichText::new(&name).small().monospace(),
                            )
                            .sense(Sense::click_and_drag()),
                        )
                        .on_hover_text(format!("{name}: {last_value:.6}\nClick to toggle or drag onto any plot"));
                    if text_resp.clicked() {
                        state.toggle_channel_in_active_pane(&name);
                    }
                    if text_resp.drag_started() {
                        egui::DragAndDrop::set_payload(ui.ctx(), name.clone());
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.colored_label(
                            Color32::from_rgb(185, 195, 208),
                            egui::RichText::new(format_value(last_value))
                                .small()
                                .monospace(),
                        );
                    });
                });
            }
        });
}

fn draw_plot_stack(ui: &mut egui::Ui, state: &mut WaveformState) {
    let total_w = ui.available_width().max(200.0);
    let total_h = ui.available_height().max(90.0);
    let visible_indices: Vec<usize> = match state.maximized_pane {
        Some(idx) if idx < state.panes.len() => vec![idx],
        _ => (0..state.panes.len()).collect(),
    };
    let pane_count = visible_indices.len().max(1);
    let horizontal = state.split_horizontal && pane_count > 1;
    let total_splitters = (pane_count.saturating_sub(1)) as f32 * SPLITTER_THICKNESS;
    let weight_sum: f32 = visible_indices
        .iter()
        .map(|&i| state.panes[i].weight.max(0.2))
        .sum::<f32>()
        .max(0.2);
    let usable_w = (total_w - if horizontal { total_splitters } else { 0.0 }).max(140.0);
    let usable_h = (total_h - if horizontal { 0.0 } else { total_splitters }).max(80.0);

    let (mut x_min, mut x_max) = state.current_x_range();
    let mut new_x_range: Option<(f64, f64)> = None;
    let mut remove_pane: Option<usize> = None;
    let mut toggle_max_pane: Option<usize> = None;
    let mut drop_channel: Option<(usize, String)> = None;
    let mut splitter_drag: Option<(usize, f32, f32)> = None;
    let mut equalize_requested = false;
    let mut dock_height_delta = 0.0_f32;
    let mut next_hover_time: Option<f64> = None;
    let mut pointer_inside_any = false;
    let dragging_channel = egui::DragAndDrop::payload::<String>(ui.ctx()).is_some();

    let render_pane = |ui: &mut egui::Ui,
                       pane_idx: usize,
                       state: &mut WaveformState,
                       x_min: &mut f64,
                       x_max: &mut f64,
                       new_x_range: &mut Option<(f64, f64)>,
                       remove_pane: &mut Option<usize>,
                       toggle_max_pane: &mut Option<usize>,
                       drop_channel: &mut Option<(usize, String)>,
                       splitter_drag: &mut Option<(usize, f32, f32)>,
                       dock_height_delta: &mut f32,
                       next_hover_time: &mut Option<f64>,
                       pointer_inside_any: &mut bool,
                       pane_w: f32,
                       pane_h: f32,
                       show_x_labels: bool,
                       horizontal: bool,
                       usable_w: f32| {
        let is_active = pane_idx == state.active_pane;
        let is_maximized = state.maximized_pane == Some(pane_idx);
        let pane_rect_outer = ui.available_rect_before_wrap();
        let approx_rect = Rect::from_min_size(pane_rect_outer.min, Vec2::new(pane_w, pane_h));
        let is_drop_target = dragging_channel
            && ui
                .input(|i| i.pointer.hover_pos())
                .is_some_and(|p| approx_rect.contains(p));
        let border_color = if is_drop_target {
            Color32::from_rgb(76, 217, 100)
        } else if is_active {
            Color32::from_rgb(64, 156, 255)
        } else {
            Color32::from_rgb(56, 64, 76)
        };
        let frame = egui::Frame::default()
            .fill(Color32::from_rgb(17, 20, 25))
            .stroke(Stroke::new(
                if is_active || is_drop_target { 1.5_f32 } else { 1.0_f32 },
                border_color,
            ))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(egui::Margin::symmetric(6, 4));

        let inner_w = (pane_w - 14.0).max(120.0);
        let inner_h = (pane_h - 10.0).max(66.0);
        let outer_alloc = ui.allocate_ui_with_layout(
            Vec2::new(pane_w, pane_h),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                let mut canvas_top_y = 0.0_f32;
                let frame_resp = frame.show(ui, |ui| {
                    ui.set_max_width(inner_w);
                    ui.set_min_width(inner_w);
                    // Pane header: active selector + active channel pills + Max/Remove buttons.
                    let header_resp = ui.horizontal_wrapped(|ui| {
                        let title = if is_maximized {
                            format!("Plot #{} [MAX]", pane_idx + 1)
                        } else {
                            format!("Plot #{}", pane_idx + 1)
                        };
                        if ui.selectable_label(is_active, title).clicked() {
                            state.active_pane = pane_idx;
                        }
                        let mut remove_channel: Option<String> = None;
                        for ch_name in &state.panes[pane_idx].channels {
                            let (color, val) = state
                                .buffer
                                .channels
                                .get(ch_name)
                                .map(|s| (s.color, s.last_value))
                                .unwrap_or((Color32::GRAY, f64::NAN));
                            let pill =
                                egui::RichText::new(format!("{ch_name}: {}", format_value(val)))
                                    .small()
                                    .monospace()
                                    .color(color);
                            if ui
                                .add(egui::Button::new(pill).small())
                                .on_hover_text("Click to remove from this plot")
                                .clicked()
                            {
                                remove_channel = Some(ch_name.clone());
                            }
                        }
                        if let Some(ch_name) = remove_channel {
                            state.panes[pane_idx].channels.retain(|c| c != &ch_name);
                            state.panes[pane_idx].y_range = None;
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if state.panes.len() > 1 && ui.small_button("x").clicked() {
                                *remove_pane = Some(pane_idx);
                            }
                            let max_label = if is_maximized { "Restore" } else { "Max" };
                            if ui
                                .small_button(max_label)
                                .on_hover_text("Expand this curve area (auto-hides video preview)")
                                .clicked()
                            {
                                *toggle_max_pane = Some(pane_idx);
                            }
                            if state.panes[pane_idx].y_range.is_some()
                                && ui.small_button("Auto Y").clicked()
                            {
                                state.panes[pane_idx].y_range = None;
                            }
                        });
                    });
                    if header_resp.response.double_clicked() {
                        *toggle_max_pane = Some(pane_idx);
                    }
                    canvas_top_y = header_resp.response.rect.bottom();

                    // Plot canvas.
                    let canvas_h = (inner_h - (canvas_top_y - ui.min_rect().top()) - 4.0).max(46.0);
                    let canvas_size = Vec2::new(inner_w, canvas_h);
                    let (outer_rect, response) =
                        ui.allocate_exact_size(canvas_size, Sense::click_and_drag());

                    if response.clicked() || response.drag_started() {
                        state.active_pane = pane_idx;
                    }
                    if response.double_clicked() {
                        state.panes[pane_idx].y_range = None;
                        state.live_follow = true;
                        state.paused = false;
                        state.x_range = None;
                        let (nx0, nx1) = state.current_x_range();
                        *x_min = nx0;
                        *x_max = nx1;
                    }

                    let left_pad = 54.0;
                    let right_pad = 10.0;
                    let top_pad = 6.0;
                    let bottom_pad = 18.0;
                    let plot_rect = Rect::from_min_max(
                        Pos2::new(outer_rect.left() + left_pad, outer_rect.top() + top_pad),
                        Pos2::new(
                            (outer_rect.right() - right_pad)
                                .max(outer_rect.left() + left_pad + 20.0),
                            (outer_rect.bottom() - bottom_pad)
                                .max(outer_rect.top() + top_pad + 20.0),
                        ),
                    );

                    // Compute Y range (auto-fit visible points when not locked).
                    let (y_min, y_max) = match state.panes[pane_idx].y_range {
                        Some((lo, hi)) if hi > lo => (lo, hi),
                        _ => compute_y_bounds(
                            &state.buffer,
                            &state.panes[pane_idx].channels,
                            *x_min,
                            *x_max,
                        ),
                    };

                    // Pan & zoom interaction inside canvas.
                    if response.dragged() {
                        let delta = response.drag_delta();
                        let x_span = (*x_max - *x_min).max(1e-6);
                        let y_span = (y_max - y_min).max(1e-9);
                        let dx = -(delta.x as f64 / plot_rect.width().max(1.0) as f64) * x_span;
                        let dy = (delta.y as f64 / plot_rect.height().max(1.0) as f64) * y_span;
                        *new_x_range = Some((*x_min + dx, *x_max + dx));
                        if delta.y.abs() > 0.5 {
                            state.panes[pane_idx].y_range = Some((y_min + dy, y_max + dy));
                        }
                        state.live_follow = false;
                    }

                    if response.hovered() {
                        *pointer_inside_any = true;
                        let (scroll_y, shift) =
                            ui.input(|i| (i.smooth_scroll_delta.y, i.modifiers.shift));
                        if scroll_y.abs() > 0.1 {
                            let zoom = (-scroll_y * 0.0025).exp() as f64;
                            let hover = response.hover_pos().unwrap_or(plot_rect.center());
                            if shift {
                                let frac_y = ((plot_rect.bottom() - hover.y)
                                    / plot_rect.height().max(1.0))
                                .clamp(0.0, 1.0) as f64;
                                let anchor = y_min + frac_y * (y_max - y_min);
                                let new_span = ((y_max - y_min) * zoom).clamp(1e-6, 1e12);
                                let new_lo = anchor - frac_y * new_span;
                                state.panes[pane_idx].y_range = Some((new_lo, new_lo + new_span));
                            } else {
                                let frac_x = ((hover.x - plot_rect.left())
                                    / plot_rect.width().max(1.0))
                                .clamp(0.0, 1.0) as f64;
                                let anchor = *x_min + frac_x * (*x_max - *x_min);
                                let new_span = ((*x_max - *x_min) * zoom).clamp(0.2, 600.0);
                                let new_lo = (anchor - frac_x * new_span).max(0.0);
                                *new_x_range = Some((new_lo, new_lo + new_span));
                                state.live_follow = false;
                            }
                        }
                        if let Some(pos) = response.hover_pos() {
                            if plot_rect.contains(pos) {
                                let frac = ((pos.x - plot_rect.left())
                                    / plot_rect.width().max(1.0)) as f64;
                                *next_hover_time = Some(*x_min + frac * (*x_max - *x_min));
                            }
                        }
                    }

                    paint_plot_canvas(
                        ui,
                        plot_rect,
                        &state.buffer,
                        &state.panes[pane_idx].channels,
                        *x_min,
                        *x_max,
                        y_min,
                        y_max,
                        state.hovered_time,
                        show_x_labels,
                    );

                    // Corner resize grip: drag up/down to grow dock (shrink video preview);
                    // drag left/right to widen/narrow this pane relative to its neighbor.
                    let grip_rect = Rect::from_min_max(
                        Pos2::new(outer_rect.right() - 14.0, outer_rect.bottom() - 14.0),
                        outer_rect.right_bottom(),
                    );
                    let grip_id = ui.id().with(("pane_resize_grip", pane_idx));
                    let grip_resp = ui.interact(grip_rect, grip_id, Sense::drag());
                    let grip_color = if grip_resp.hovered() || grip_resp.dragged() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeNwSe);
                        Color32::from_rgb(90, 175, 255)
                    } else {
                        Color32::from_rgb(86, 98, 116)
                    };
                    let p = ui.painter();
                    for offset in [4.0_f32, 8.0_f32, 12.0_f32] {
                        p.line_segment(
                            [
                                Pos2::new(grip_rect.right() - offset, grip_rect.bottom() - 1.0),
                                Pos2::new(grip_rect.right() - 1.0, grip_rect.bottom() - offset),
                            ],
                            Stroke::new(1.2_f32, grip_color),
                        );
                    }
                    if grip_resp.dragged() {
                        let d = grip_resp.drag_delta();
                        if d.y.abs() > 0.1 {
                            *dock_height_delta -= d.y;
                        }
                        if horizontal && d.x.abs() > 0.1 && pane_idx + 1 < state.panes.len() {
                            *splitter_drag = Some((pane_idx, d.x, usable_w));
                        } else if horizontal && d.x.abs() > 0.1 && pane_idx > 0 {
                            *splitter_drag = Some((pane_idx - 1, d.x, usable_w));
                        }
                    }
                    grip_resp.on_hover_text("Drag to resize curve area (auto-shrinks video preview)");
                });

                // Check channel drag-and-drop onto this plot pane.
                if let Some(payload) = egui::DragAndDrop::payload::<String>(ui.ctx()) {
                    let released = ui.input(|i| i.pointer.any_released());
                    let over = ui
                        .input(|i| i.pointer.hover_pos())
                        .is_some_and(|p| frame_resp.response.rect.contains(p));
                    if released && over {
                        *drop_channel = Some((pane_idx, (*payload).clone()));
                        egui::DragAndDrop::clear_payload(ui.ctx());
                    }
                }
            },
        );
        let _ = outer_alloc;
    };

    if horizontal {
        ui.horizontal_top(|ui| {
            for (pos, &pane_idx) in visible_indices.iter().enumerate() {
                let w = (usable_w * state.panes[pane_idx].weight.max(0.2) / weight_sum).max(120.0);
                render_pane(
                    ui,
                    pane_idx,
                    state,
                    &mut x_min,
                    &mut x_max,
                    &mut new_x_range,
                    &mut remove_pane,
                    &mut toggle_max_pane,
                    &mut drop_channel,
                    &mut splitter_drag,
                    &mut dock_height_delta,
                    &mut next_hover_time,
                    &mut pointer_inside_any,
                    w,
                    usable_h,
                    true,
                    true,
                    usable_w,
                );
                if pos + 1 < visible_indices.len() {
                    let (s_rect, s_resp) = ui.allocate_exact_size(
                        Vec2::new(SPLITTER_THICKNESS, usable_h),
                        Sense::click_and_drag(),
                    );
                    let active = s_resp.hovered() || s_resp.dragged();
                    if active {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                    }
                    let color = if active {
                        Color32::from_rgb(90, 175, 255)
                    } else {
                        Color32::from_rgb(52, 62, 76)
                    };
                    ui.painter().line_segment(
                        [
                            Pos2::new(s_rect.center().x, s_rect.top() + 8.0),
                            Pos2::new(s_rect.center().x, s_rect.bottom() - 8.0),
                        ],
                        Stroke::new(2.0_f32, color),
                    );
                    if s_resp.dragged() {
                        splitter_drag = Some((pane_idx, s_resp.drag_delta().x, usable_w));
                    }
                    if s_resp.double_clicked() {
                        equalize_requested = true;
                    }
                    s_resp.on_hover_text("Drag to resize adjacent plots (double-click to equalize)");
                }
            }
        });
    } else {
        for (pos, &pane_idx) in visible_indices.iter().enumerate() {
            let h = (usable_h * state.panes[pane_idx].weight.max(0.2) / weight_sum).max(76.0);
            let show_x = pos == visible_indices.len() - 1;
            render_pane(
                ui,
                pane_idx,
                state,
                &mut x_min,
                &mut x_max,
                &mut new_x_range,
                &mut remove_pane,
                &mut toggle_max_pane,
                &mut drop_channel,
                &mut splitter_drag,
                &mut dock_height_delta,
                &mut next_hover_time,
                &mut pointer_inside_any,
                usable_w,
                h,
                show_x,
                false,
                usable_w,
            );
            if pos + 1 < visible_indices.len() {
                let (s_rect, s_resp) = ui.allocate_exact_size(
                    Vec2::new(usable_w, SPLITTER_THICKNESS),
                    Sense::click_and_drag(),
                );
                let active = s_resp.hovered() || s_resp.dragged();
                if active {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
                }
                let color = if active {
                    Color32::from_rgb(90, 175, 255)
                } else {
                    Color32::from_rgb(52, 62, 76)
                };
                ui.painter().line_segment(
                    [
                        Pos2::new(s_rect.left() + 8.0, s_rect.center().y),
                        Pos2::new(s_rect.right() - 8.0, s_rect.center().y),
                    ],
                    Stroke::new(2.0_f32, color),
                );
                if s_resp.dragged() {
                    splitter_drag = Some((pane_idx, s_resp.drag_delta().y, usable_h));
                }
                if s_resp.double_clicked() {
                    equalize_requested = true;
                }
                s_resp.on_hover_text("Drag to resize adjacent plots (double-click to equalize)");
            }
        }
    }

    if equalize_requested {
        state.equalize_pane_weights();
    }
    if let Some((idx, delta, total)) = splitter_drag {
        state.adjust_pane_splitter(idx, delta, total);
    }
    if dock_height_delta.abs() > 0.1 {
        state.maximized_pane = None;
        state.panel_height =
            (state.panel_height + dock_height_delta).clamp(MIN_DOCK_HEIGHT, state.last_screen_h);
    }
    if let Some((idx, ch_name)) = drop_channel {
        state.add_channel_to_pane(idx, &ch_name);
        state.active_pane = idx;
    }
    if let Some(idx) = toggle_max_pane {
        state.toggle_maximize_pane(idx);
    }
    if let Some(idx) = remove_pane {
        state.remove_plot_pane(idx);
    }
    if let Some(range) = new_x_range {
        state.x_range = Some(range);
    }
    state.hovered_time = if pointer_inside_any {
        next_hover_time
    } else {
        None
    };
}

fn compute_y_bounds(
    buffer: &WaveformBuffer,
    channels: &[String],
    x_min: f64,
    x_max: f64,
) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for name in channels {
        let Some(series) = buffer.channels.get(name) else {
            continue;
        };
        let start = series.samples.partition_point(|&(t, _)| t < x_min);
        let end = series.samples.partition_point(|&(t, _)| t <= x_max);
        for &(_, v) in series.samples.iter().skip(start).take(end.saturating_sub(start)) {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        return (-1.0, 1.0);
    }
    let span = hi - lo;
    if span < 1e-6 {
        let pad = lo.abs().max(1.0) * 0.2;
        (lo - pad, hi + pad)
    } else {
        let pad = span * 0.1;
        (lo - pad, hi + pad)
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_plot_canvas(
    ui: &mut egui::Ui,
    rect: Rect,
    buffer: &WaveformBuffer,
    channels: &[String],
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    hovered_time: Option<f64>,
    show_x_labels: bool,
) {
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(2), Color32::from_rgb(11, 14, 18));

    let grid_stroke = Stroke::new(1.0_f32, Color32::from_rgb(33, 39, 48));
    let axis_font = FontId::monospace(10.0);
    let label_color = Color32::from_rgb(138, 150, 166);

    let x_span = (x_max - x_min).max(1e-6);
    let y_span = (y_max - y_min).max(1e-9);
    let to_screen = |t: f64, v: f64| -> Pos2 {
        let nx = ((t - x_min) / x_span) as f32;
        let ny = ((v - y_min) / y_span) as f32;
        Pos2::new(
            rect.left() + nx * rect.width(),
            rect.bottom() - ny * rect.height(),
        )
    };

    // Horizontal grid & Y tick labels.
    let y_ticks = 4usize;
    for i in 0..=y_ticks {
        let frac = i as f64 / y_ticks as f64;
        let val = y_min + frac * y_span;
        let y = rect.bottom() - frac as f32 * rect.height();
        painter.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], grid_stroke);
        painter.text(
            Pos2::new(rect.left() - 5.0, y),
            Align2::RIGHT_CENTER,
            format_axis_value(val),
            axis_font.clone(),
            label_color,
        );
    }

    // Highlight zero line when visible.
    if y_min < 0.0 && y_max > 0.0 {
        let zy = to_screen(x_min, 0.0).y;
        painter.line_segment(
            [Pos2::new(rect.left(), zy), Pos2::new(rect.right(), zy)],
            Stroke::new(1.0_f32, Color32::from_rgb(65, 76, 92)),
        );
    }

    // Vertical grid & X tick labels.
    let x_ticks = (rect.width() / 110.0).clamp(3.0, 10.0) as usize;
    for i in 0..=x_ticks {
        let frac = i as f64 / x_ticks as f64;
        let t = x_min + frac * x_span;
        let x = rect.left() + frac as f32 * rect.width();
        painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], grid_stroke);
        if show_x_labels {
            painter.text(
                Pos2::new(x, rect.bottom() + 3.0),
                Align2::CENTER_TOP,
                format!("{t:.1}s"),
                axis_font.clone(),
                label_color,
            );
        }
    }

    // Curves clipped strictly inside plot rect.
    let plot_painter = ui.painter_at(rect);
    if channels.is_empty() {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            "Select channels from the left panel",
            FontId::proportional(12.0),
            Color32::from_rgb(105, 118, 134),
        );
    } else {
        for name in channels {
            let Some(series) = buffer.channels.get(name) else {
                continue;
            };
            if series.samples.is_empty() {
                continue;
            }
            let start = series
                .samples
                .partition_point(|&(t, _)| t < x_min)
                .saturating_sub(1);
            let end = (series.samples.partition_point(|&(t, _)| t <= x_max) + 1)
                .min(series.samples.len());
            if end <= start {
                continue;
            }
            let points: Vec<Pos2> = series
                .samples
                .iter()
                .skip(start)
                .take(end - start)
                .map(|&(t, v)| to_screen(t, v))
                .collect();
            if points.len() >= 2 {
                plot_painter.add(egui::Shape::line(points, Stroke::new(1.5_f32, series.color)));
            } else if let Some(&pt) = points.first() {
                plot_painter.circle_filled(pt, 2.5, series.color);
            }
        }
    }

    // Crosshair & exact readout tooltip.
    if let Some(ht) = hovered_time {
        if ht >= x_min && ht <= x_max && !channels.is_empty() {
            let hx = to_screen(ht, y_min).x;
            plot_painter.line_segment(
                [Pos2::new(hx, rect.top()), Pos2::new(hx, rect.bottom())],
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(220, 230, 245, 120)),
            );

            let mut lines = vec![(Color32::from_rgb(220, 230, 245), format!("t = {ht:.3} s"))];
            for name in channels {
                if let Some(series) = buffer.channels.get(name) {
                    if let Some((st, sv)) = series.value_at(ht) {
                        if st >= x_min && st <= x_max {
                            let pt = to_screen(st, sv);
                            plot_painter.circle_filled(pt, 3.0, series.color);
                        }
                        lines.push((series.color, format!("{name}: {}", format_value(sv))));
                    }
                }
            }

            let box_w = 190.0_f32;
            let line_h = 13.0_f32;
            let box_h = lines.len() as f32 * line_h + 8.0;
            let bx = if hx + 12.0 + box_w > rect.right() {
                (hx - 12.0 - box_w).max(rect.left() + 4.0)
            } else {
                hx + 12.0
            };
            let tip_rect = Rect::from_min_size(Pos2::new(bx, rect.top() + 6.0), Vec2::new(box_w, box_h));
            plot_painter.rect_filled(
                tip_rect,
                CornerRadius::same(4),
                Color32::from_rgba_unmultiplied(12, 15, 20, 225),
            );
            plot_painter.rect_stroke(
                tip_rect,
                CornerRadius::same(4),
                Stroke::new(1.0_f32, Color32::from_rgb(72, 84, 102)),
                egui::StrokeKind::Inside,
            );
            for (i, (color, text)) in lines.into_iter().enumerate() {
                plot_painter.text(
                    Pos2::new(tip_rect.left() + 6.0, tip_rect.top() + 4.0 + i as f32 * line_h),
                    Align2::LEFT_TOP,
                    text,
                    FontId::monospace(10.5),
                    color,
                );
            }
        }
    }

    painter.rect_stroke(
        rect,
        CornerRadius::same(2),
        Stroke::new(1.0_f32, Color32::from_rgb(48, 56, 68)),
        egui::StrokeKind::Inside,
    );
}

fn format_value(v: f64) -> String {
    if !v.is_finite() {
        return "NaN".to_string();
    }
    let abs = v.abs();
    if abs >= 1000.0 {
        format!("{v:.1}")
    } else if abs >= 10.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.3}")
    }
}

fn format_axis_value(v: f64) -> String {
    let abs = v.abs();
    if abs >= 1000.0 {
        format!("{v:.0}")
    } else if abs >= 10.0 {
        format!("{v:.1}")
    } else if abs >= 0.1 || abs == 0.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.3}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_flat_json_and_extracts_time_field() {
        let raw = br#"{"1t":1.25,"2gimbal_yaw":12.5,"16fire":1,"flag":true,"skip":"text","nil":null}"#;
        let parsed = parse_datagram(raw).expect("should parse json");
        assert_eq!(parsed.format, StreamFormat::Json);
        assert_eq!(parsed.packet_time, Some(1.25));
        assert!(parsed.values.contains(&("2gimbal_yaw".to_string(), 12.5)));
        assert!(parsed.values.contains(&("16fire".to_string(), 1.0)));
        assert!(parsed.values.contains(&("flag".to_string(), 1.0)));
        assert!(!parsed.values.iter().any(|(k, _)| k == "skip" || k == "nil"));
    }

    #[test]
    fn parses_nested_json_paths() {
        let raw = br#"{"pose":{"x":1.5,"arr":[2.0,3.0]},"t":4.0}"#;
        let parsed = parse_datagram(raw).expect("should parse nested json");
        assert_eq!(parsed.packet_time, Some(4.0));
        assert!(parsed.values.contains(&("pose/x".to_string(), 1.5)));
        assert!(parsed.values.contains(&("pose/arr/0".to_string(), 2.0)));
        assert!(parsed.values.contains(&("pose/arr/1".to_string(), 3.0)));
    }

    #[test]
    fn parses_vofa_justfloat_frames_and_rejects_bad_tail() {
        let mut frame = Vec::new();
        for v in [1.5_f32, -2.25, 3.0] {
            frame.extend_from_slice(&v.to_le_bytes());
        }
        frame.extend_from_slice(&JUSTFLOAT_TAIL);
        let parsed = parse_datagram(&frame).expect("should parse vofa");
        assert_eq!(parsed.format, StreamFormat::VofaJustFloat);
        assert_eq!(parsed.values.len(), 3);
        assert_eq!(parsed.values[0], ("CH0".to_string(), 1.5));
        assert_eq!(parsed.values[1], ("CH1".to_string(), -2.25));

        let mut bad = frame.clone();
        *bad.last_mut().unwrap() = 0x00;
        assert!(parse_datagram(&bad).is_none());
        assert!(parse_datagram(&JUSTFLOAT_TAIL).is_none());
    }

    #[test]
    fn natural_sort_orders_numeric_prefixes_like_plotjuggler() {
        let mut names = vec!["10plan_yaw", "2gimbal_yaw", "1t", "23w", "alpha"];
        names.sort_by(|a, b| natural_cmp(a, b));
        assert_eq!(names, vec!["1t", "2gimbal_yaw", "10plan_yaw", "23w", "alpha"]);
    }

    #[test]
    fn buffer_evicts_old_samples_and_resets_on_backwards_packet_time() {
        let mut buf = WaveformBuffer::new(10, true);
        let t0 = Instant::now();
        for i in 0..15 {
            let p = ParsedPacket {
                format: StreamFormat::Json,
                packet_time: Some(i as f64 * 0.1),
                values: vec![("1t".to_string(), i as f64 * 0.1), ("x".to_string(), i as f64)],
            };
            buf.ingest(t0 + Duration::from_millis(i * 10), p);
        }
        assert_eq!(buf.channels["x"].samples.len(), 10);
        assert_eq!(buf.channels["x"].last_value, 14.0);

        // Vision restart jumps packet time back to 0.0 -> resets curve cleanly.
        let restart = ParsedPacket {
            format: StreamFormat::Json,
            packet_time: Some(0.0),
            values: vec![("1t".to_string(), 0.0), ("x".to_string(), 99.0)],
        };
        buf.ingest(t0 + Duration::from_millis(200), restart);
        assert_eq!(buf.channels["x"].samples.len(), 1);
        assert_eq!(buf.channels["x"].last_value, 99.0);
    }

    #[test]
    fn udp_listener_receives_json_and_vofa_over_loopback() {
        let probe = UdpSocket::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);

        let mut state = WaveformState::from_config(&WaveformConfig {
            enabled: true,
            open_on_start: true,
            bind: addr.to_string(),
            time_window_s: 10.0,
            max_samples: 100,
            use_packet_time: true,
            panel_height: 340.0,
            preview_scale: 0.92,
        });
        assert!(state.listener.error.is_none());

        let sender = UdpSocket::bind("127.0.0.1:0").unwrap();
        sender
            .send_to(br#"{"1t":0.5,"2gimbal_yaw":11.0,"10plan_yaw":12.0}"#, addr)
            .unwrap();
        let mut vofa = Vec::new();
        vofa.extend_from_slice(&4.25_f32.to_le_bytes());
        vofa.extend_from_slice(&JUSTFLOAT_TAIL);
        sender.send_to(&vofa, addr).unwrap();

        let deadline = Instant::now() + Duration::from_secs(2);
        while state.buffer.total_packets < 2 && Instant::now() < deadline {
            state.drain_incoming();
            thread::sleep(Duration::from_millis(10));
        }

        assert_eq!(state.buffer.total_packets, 2);
        assert_eq!(state.buffer.channels["2gimbal_yaw"].last_value, 11.0);
        assert_eq!(state.buffer.channels["CH0"].last_value, 4.25);
        assert!(state.panes[0].channels.contains(&"2gimbal_yaw".to_string()));
    }

    #[test]
    fn panes_support_add_auto_grow_splitter_resize_and_maximize_restore() {
        let mut state = WaveformState::from_config(&WaveformConfig {
            enabled: true,
            open_on_start: true,
            bind: "127.0.0.1:0".to_string(),
            time_window_s: 10.0,
            max_samples: 100,
            use_packet_time: true,
            panel_height: 340.0,
            preview_scale: 0.92,
        });
        state.last_screen_w = 1600.0;
        state.last_screen_h = 980.0;
        state.split_horizontal = false;

        let initial_h = state.panel_height;
        state.add_plot_pane();
        state.add_plot_pane();
        assert_eq!(state.panes.len(), 3);
        assert!(state.panel_height > initial_h);

        state.adjust_pane_splitter(0, 120.0, 600.0);
        assert!(state.panes[0].weight > state.panes[1].weight);
        state.equalize_pane_weights();
        assert_eq!(state.panes[0].weight, 1.0);
        assert_eq!(state.panes[1].weight, 1.0);

        let before_max = state.panel_height;
        state.toggle_maximize_pane(1);
        assert_eq!(state.maximized_pane, Some(1));
        assert_eq!(state.panel_height, 980.0);
        state.toggle_maximize_pane(1);
        assert_eq!(state.maximized_pane, None);
        assert!((state.panel_height - before_max).abs() < 1e-3);

        state.remove_plot_pane(2);
        assert_eq!(state.panes.len(), 2);
    }
}
