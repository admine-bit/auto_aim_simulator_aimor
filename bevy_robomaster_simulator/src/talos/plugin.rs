use crate::capture::driver::{CaptureConfig, CapturedFrameKind};
use crate::capture::{IMAGE_HEIGHT, IMAGE_WIDTH};
use crate::components::{
    Controlled, InfantryChassis, InfantryGimbal, InfantryLaunchOffset, SubscribeAutoAim,
};
use crate::config::SimulationConfig;
use crate::systems::{GimbalAimTarget, GimbalAimTracker, request_projectile};
use crate::talos::capture::{
    TalosCaptureContext, TalosCapturePlugin, TalosFrameStamp, advance_talos_frame_stamp,
    publish_talos_runtime_state_system,
};
use bevy::prelude::*;
use bevy::render::render_resource::TextureFormat;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use talos_ipc::*;

#[derive(Resource)]
pub struct ShmSubscriberRes(pub Arc<Mutex<ShmSubscriber>>);

#[derive(Resource, Deref, DerefMut)]
pub struct TalosEnabled(pub AtomicBool);

pub struct TalosPluginConfig {
    pub width: u32,
    pub height: u32,
    pub fov_y: f32,
    pub texture_format: TextureFormat,
}

impl Default for TalosPluginConfig {
    fn default() -> Self {
        let config = SimulationConfig::default();
        Self {
            width: IMAGE_WIDTH,
            height: IMAGE_HEIGHT,
            fov_y: config.camera.fov.to_radians(),
            texture_format: TextureFormat::Rgba8UnormSrgb,
        }
    }
}

#[derive(Default)]
pub struct TalosPlugin {
    pub config: TalosPluginConfig,
}

impl Plugin for TalosPlugin {
    fn build(&self, app: &mut App) {
        let publisher = match ShmPublisher::create() {
            Ok(p) => {
                info!("talos shm created");
                p
            }
            Err(e) => {
                error!("cannot create talos shm: {}", e);
                return;
            }
        };

        let publisher = Arc::new(Mutex::new(publisher));

        let capture_config = CaptureConfig {
            width: self.config.width,
            height: self.config.height,
            texture_format: self.config.texture_format,
            frame_kind: CapturedFrameKind::Rgb8,
        };

        let capture_context = TalosCaptureContext {
            publisher: publisher.clone(),
            fov_y: self.config.fov_y,
        };

        app.init_resource::<TalosFrameStamp>()
            .init_resource::<crate::components::ProjectileFireFeedback>();

        app.add_plugins(TalosCapturePlugin {
            config: capture_config,
            context: capture_context,
        });

        match ShmSubscriber::connect() {
            Ok(subscriber) => {
                info!("connected to talos-cpp");
                app.insert_resource(ShmSubscriberRes(Arc::new(Mutex::new(subscriber))));
            }
            Err(_) => {
                info!("could not connect to talos-cpp");
            }
        }

        app.insert_resource(TalosEnabled(AtomicBool::new(true)));
        app.add_systems(Last, (advance_talos_frame_stamp, heartbeat_system));
        app.add_systems(
            Last,
            publish_talos_runtime_state_system.after(advance_talos_frame_stamp),
        );
        app.add_systems(
            Last,
            crate::talos::ground_truth::publish_ground_truth_system
                .after(publish_talos_runtime_state_system),
        );
        app.add_systems(
            Last,
            process_subscription,
        );
    }
}

fn process_subscription(
    context: Option<Res<ShmSubscriberRes>>,
    mut commands: Commands,
    enabled: Res<SubscribeAutoAim>,
    mut last_enabled: Local<Option<bool>>,
) {
    let active=enabled.load(Ordering::Acquire);
    if *last_enabled!=Some(active) {
        crate::fire_trace::emit(serde_json::json!({"event":"subscription","enabled":active}));
        *last_enabled=Some(active);
    }
    if !active { return; }
    let Some(ctx) = context else {
        return;
    };
    let Some(cmd) = recv_gimbal_cmd(&ctx) else {
        return;
    };
    commands.queue(move |world: &mut World| { apply_talos_command(world,cmd); });
}

pub(crate) fn apply_talos_command(world: &mut World, cmd: GimbalCmd) {
    let sim_ns=world.get_resource::<Time<Virtual>>().map(|t|t.elapsed().as_nanos().to_string());
    let frame=world.get_resource::<TalosFrameStamp>().map(|f|f.frame_seq);
    crate::fire_trace::emit(serde_json::json!({"event":"consume", "source":"talos",
        "request_id":cmd.timestamp_ns.to_string(),"fire":cmd.fire_advice,
        "distance":cmd.distance_m,"sim_ns":sim_ns,"frame":frame}));
    if !cmd.yaw_deg.is_finite() || !cmd.pitch_deg.is_finite() || !cmd.distance_m.is_finite() {
        crate::fire_trace::emit(serde_json::json!({"event":"command_reject","request_id":cmd.timestamp_ns.to_string(),
            "reason":"invalid_command","source":"talos"}));
        return;
    }
    let mut query=world.query_filtered::<(Entity,Option<&mut GimbalAimTracker>),
        (With<Controlled>,With<InfantryGimbal>,Without<InfantryChassis>,Without<InfantryLaunchOffset>)>();
    let Ok((gimbal_entity,tracker))=query.single_mut(world) else {
        crate::fire_trace::emit(serde_json::json!({"event":"command_reject","request_id":cmd.timestamp_ns.to_string(),
            "reason":"gimbal_missing_or_multiple","source":"talos"}));
        return;
    };
    // No solution from the solver: drop the target so the PID loop stops driving.
    if cmd.distance_m == -1.0 {
        world.entity_mut(gimbal_entity).remove::<GimbalAimTracker>();
        crate::fire_trace::emit(serde_json::json!({"event":"command_reject","request_id":cmd.timestamp_ns.to_string(),
            "reason":"no_control_target","source":"talos"}));
        return;
    }
    let target = target_from_talos_degrees(cmd.yaw_deg, cmd.pitch_deg);
    match tracker {
        Some(mut tracker) => tracker.retarget(target),
        None => {
            world
                .entity_mut(gimbal_entity)
                .insert(GimbalAimTracker::new(target));
        }
    }
    if cmd.fire_advice == 1 { request_projectile(world,"talos",cmd.timestamp_ns); }
}

pub(crate) fn publish_fire_toggle(world: &World, toggle: u8) {
    if let Some(context) = world.get_resource::<TalosCaptureContext>() {
        if let Ok(mut publisher) = context.publisher.lock() {
            publisher.publish_fire_toggle(toggle);
        }
    }
}

/// Talos carries the desired muzzle-frame Euler angles directly. Its pitch is already shifted
/// for the simulator's local `+Y` launch axis (`-90°` is horizontal, `-80°` is 10° upward), so
/// applying `from_solver_degrees` here would negate/shift the pitch a second time.
fn target_from_talos_degrees(yaw_deg: f32, pitch_deg: f32) -> GimbalAimTarget {
    GimbalAimTarget {
        yaw: yaw_deg.to_radians(),
        pitch: pitch_deg.to_radians(),
    }
}

fn heartbeat_system(context: Option<Res<TalosCaptureContext>>) {
    if let Some(ctx) = context {
        if let Ok(mut publisher) = ctx.publisher.lock() {
            publisher.update_heartbeat();
        }
    }
}

pub fn publish_pose(
    context: &TalosCaptureContext,
    index: PoseIndex,
    position: [f32; 3],
    quaternion: [f32; 4],
    frame_seq: u64,
    timestamp_ns: u64,
) {
    if let Ok(mut publisher) = context.publisher.lock() {
        publisher.publish_pose(index, position, quaternion, frame_seq, timestamp_ns);
    }
}

pub fn recv_gimbal_cmd(subscriber: &ShmSubscriberRes) -> Option<GimbalCmd> {
    subscriber.0.lock().ok()?.recv_gimbal_cmd()
}

pub const M_ALIGN_MAT3: Mat3 = Mat3::from_cols(
    Vec3::new(0.0, -1.0, 0.0), // M[0,0], M[1,0], M[2,0]
    Vec3::new(0.0, 0.0, 1.0),  // M[0,1], M[1,1], M[2,1]
    Vec3::new(-1.0, 0.0, 0.0), // M[0,2], M[1,2], M[2,2]
);

#[inline]
pub fn to_ros(bevy_transform: Transform) -> Transform {
    let new_rotation = to_ros_quat(bevy_transform.rotation);
    let new_translation = to_ros_translation(bevy_transform.translation);
    Transform::from_translation(new_translation).with_rotation(new_rotation)
}

pub fn to_ros_translation(vec3: Vec3) -> Vec3 {
    let align_rot_mat = M_ALIGN_MAT3;
    let new_translation = align_rot_mat * vec3;
    new_translation
}

pub fn to_ros_quat(quat: Quat) -> Quat {
    let align_rot_mat = M_ALIGN_MAT3;
    let align_quat = Quat::from_mat3(&align_rot_mat);
    let new_rotation = align_quat * quat * align_quat.inverse();
    new_rotation
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn talos_pitch_is_already_a_muzzle_frame_angle() {
        for elevation_deg in [-20.0_f32, 0.0, 10.0, 45.0] {
            let talos_pitch_deg = elevation_deg - 90.0;
            let talos_target = target_from_talos_degrees(15.0, talos_pitch_deg);
            let solver_target = GimbalAimTarget::from_solver_degrees(15.0, elevation_deg);

            assert!((talos_target.yaw - solver_target.yaw).abs() < 1e-6);
            assert!((talos_target.pitch - solver_target.pitch).abs() < 1e-6);
        }
    }
}
