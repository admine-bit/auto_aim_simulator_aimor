use avian3d::prelude::*;
use bevy::input::gamepad::{GamepadRumbleIntensity, GamepadRumbleRequest};
use bevy::prelude::*;
use core::{f32::consts::PI, time::Duration};
use bevy::ecs::system::RunSystemOnce;

use crate::components::{
    Controlled, DartLaunch, DartProjectile, DartSetting, GameLayer, Infantry, InfantryChassis,
    InfantryGimbal, InfantryLaunchOffset, ProjectileCooldown, ProjectileLifetime,
    ProjectileSetting,
};
use crate::config::SimulationConfig;
use crate::robomaster::prelude::{Projectile, RuneBullet};
use crate::statistic::ProjectileStatistics;
use crate::systems::{ControllerState, request_controller_rumble};

/// Shared with the HUD so its prediction starts at exactly the actual launch position.
pub(crate) fn projectile_launch_geometry(
    infantry: &Transform,
    gimbal: &GlobalTransform,
    launch_offset: &Transform,
) -> (Vec3, Vec3) {
    (
        infantry.translation + gimbal.rotation() * launch_offset.translation,
        (gimbal.rotation() * launch_offset.rotation)
            .mul_vec3(Vec3::Y)
            .normalize_or_zero(),
    )
}

pub fn setup_projectile(
    mut commands: Commands,
    config: Res<SimulationConfig>,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.insert_resource(ProjectileSetting(
        meshes.add(Sphere::new(config.projectile.diameter / 2.0)),
        materials.add(StandardMaterial {
            base_color: Color::srgba(0.132866, 1.0, 0.132869, 0.85),
            emissive: LinearRgba::new(0.132866, 1.0, 0.132869, 0.85),
            emissive_exposure_weight: -1.0,
            alpha_mode: AlphaMode::Opaque,
            ..default()
        }),
    ));
    commands.insert_resource(DartSetting(
        asset_server.load(GltfAssetLabel::Scene(0).from_asset("DART.glb")),
    ));
}

pub fn projectile_launch(world: &mut World) {
    request_projectile(world, "manual", 0);
}

/// All entry points share this world's cooldown and the virtual gameplay clock.
/// Rejected requests are dropped. Zero cooldown permits every valid request.
pub fn request_projectile(world: &mut World, source: &str, request_id: u64) -> bool {
    let now = world.get_resource::<Time<Virtual>>().map(|t| t.elapsed());
    let next = world.get_resource::<ProjectileCooldown>().map(|c| c.next_allowed);
    let reject = |reason: &str| {
        crate::fire_trace::emit(serde_json::json!({"event":"launch", "source":source,
            "request_id":request_id.to_string(), "result":reason,
            "sim_ns":now.map(|t|t.as_nanos().to_string()),
            "next_allowed_ns":next.map(|t|t.as_nanos().to_string())}));
        false
    };
    if let Some(reason) = crate::eval_scenario::launch_gate_reason(world) {
        return reject(reason);
    }
    let (Some(now), Some(next)) = (now,next) else { return reject("missing_resource"); };
    let Some(config) = world.get_resource::<SimulationConfig>().cloned() else { return reject("missing_config"); };
    let Ok(duration) = ProjectileCooldown::duration(config.projectile.cooldown) else { return reject("invalid_cooldown"); };
    if now < next { return reject("cooldown"); }
    let Some(next_allowed) = now.checked_add(duration) else { return reject("invalid_cooldown"); };
    if !world.contains_resource::<ProjectileStatistics>() { return reject("missing_statistics"); }
    let Some(setting) = world.get_resource::<ProjectileSetting>() else { return reject("missing_setting"); };
    let handles=(setting.0.clone(),setting.1.clone());
    let mut infantry_query=world.query_filtered::<(&Transform,&LinearVelocity,&AngularVelocity), (With<Infantry>,With<Controlled>)>();
    let Ok((infantry,linear,angular))=infantry_query.single(world) else { return reject("infantry_missing_or_multiple"); };
    let (infantry,linear,angular)=(*infantry,*linear,*angular);
    let mut gimbal_query=world.query_filtered::<&GlobalTransform,(With<Controlled>,With<InfantryGimbal>,Without<InfantryChassis>)>();
    let Ok(gimbal)=gimbal_query.single(world) else { return reject("gimbal_missing_or_multiple"); };
    let gimbal=*gimbal;
    let mut offset_query=world.query_filtered::<&Transform,(With<Controlled>,With<InfantryLaunchOffset>)>();
    let Ok(offset)=offset_query.single(world) else { return reject("muzzle_missing_or_multiple"); };
    let (origin,direction)=projectile_launch_geometry(&infantry,&gimbal,offset);
    if !origin.is_finite() || !direction.is_finite() || !linear.0.is_finite() || !angular.0.is_finite() ||
        !infantry.rotation.is_finite() || !gimbal.rotation().is_finite() || !offset.rotation.is_finite() {
        return reject("nonfinite_geometry");
    }
    if direction==Vec3::ZERO { return reject("zero_direction"); }
    let p=&config.projectile;
    if ![p.speed,p.mass,p.diameter,p.lifetime,p.friction,p.linear_damping].iter().all(|v|v.is_finite()) ||
        p.speed<=0.0 || p.mass<=0.0 || p.diameter<=0.0 || p.lifetime<=0.0 || p.friction<0.0 || p.linear_damping<0.0 {
        return reject("invalid_projectile_config");
    }
    let vel=linear.0+direction*p.speed;
    if !vel.is_finite() { return reject("nonfinite_velocity"); }
    // Spawn immediately in the exclusive world. No deferred spawn can fail after cooldown/count commit.
    let entity=world.spawn((
        RigidBody::Dynamic,
        (Collider::sphere(p.diameter/2.0),SweptCcd::default(),SpeculativeMargin(0.001)),
        Mass(p.mass),Friction::new(p.friction),Restitution::new(0.3),LinearDamping(p.linear_damping),
        GameLayer::projectile_collision_layers(true),Mesh3d(handles.0),MeshMaterial3d(handles.1),
        LinearVelocity(vel),angular,Transform::IDENTITY.with_translation(origin),
        ProjectileLifetime(Timer::from_seconds(p.lifetime,TimerMode::Once)),
        Projectile,RuneBullet{diameter_m:p.diameter},
    )).id();
    world.resource_mut::<ProjectileCooldown>().next_allowed=next_allowed;
    world.resource_mut::<ProjectileStatistics>().increase_launch();
    crate::eval_scenario::commit_spawned_shot(world);
    // No rejection path reaches this commit: receiving a request, cooldown failure,
    // or a later target impact must never manufacture a fire acknowledgement.
    world.init_resource::<crate::components::ProjectileFireFeedback>();
    let toggle = {
        let mut feedback = world.resource_mut::<crate::components::ProjectileFireFeedback>();
        feedback.toggle ^= 1;
        feedback.toggle
    };
    #[cfg(feature = "talos")]
    crate::talos::plugin::publish_fire_toggle(world, toggle);
    crate::fire_trace::emit(serde_json::json!({"event":"launch", "source":source,
        "request_id":request_id.to_string(), "result":"spawned", "projectile":entity.to_bits().to_string(),
        "sim_ns":now.as_nanos().to_string(),"previous_next_ns":next.as_nanos().to_string(),
        "next_allowed_ns":next_allowed.as_nanos().to_string(),
        "launch_count":world.resource::<ProjectileStatistics>().launch_count,"fire_toggle":toggle}));
    if world.contains_resource::<Messages<GamepadRumbleRequest>>() {
        if let Err(error)=world.run_system_once(projectile_rumble) { warn!("projectile rumble unavailable: {error}"); }
    }
    true
}

fn projectile_rumble(
    controller: Option<Res<ControllerState>>,
    mut rumble_requests: MessageWriter<GamepadRumbleRequest>,
) {
    request_controller_rumble(
        controller.as_deref(),
        &mut rumble_requests,
        GamepadRumbleIntensity {
            strong_motor: 0.45,
            weak_motor: 0.2,
        },
        Duration::from_millis(80),
    );
}

pub fn projectile_aerodynamics(
    config: Res<SimulationConfig>,
    mut projectiles: Query<Forces, (With<Projectile>, Without<DartProjectile>)>,
) {
    let aero = &config.projectile.aerodynamics;
    if !aero.enabled {
        return;
    }

    let diameter = config.projectile.diameter;
    if diameter <= 0.0 {
        return;
    }
    let air_density = aero.air_density.max(0.0);
    let drag_coefficient = aero.drag_coefficient.max(0.0);
    if air_density == 0.0 || drag_coefficient == 0.0 {
        return;
    }

    let area = PI * (diameter * 0.5).powi(2);
    let wind = Vec3::new(aero.wind[0], aero.wind[1], aero.wind[2]);
    let k = 0.5 * air_density * drag_coefficient * area;

    for mut forces in projectiles.iter_mut() {
        let v_rel = forces.linear_velocity() - wind;
        let speed = v_rel.length();
        if speed <= 1e-3 {
            continue;
        }
        forces.apply_force(-k * speed * v_rel);
    }
}

pub fn dart_launch(
    mut commands: Commands,
    config: Res<SimulationConfig>,
    mut stats: ResMut<ProjectileStatistics>,
    controller: Option<Res<ControllerState>>,
    mut rumble_requests: MessageWriter<GamepadRumbleRequest>,
    setting: Res<DartSetting>,
    launchers: Query<&GlobalTransform, With<DartLaunch>>,
) {
    const DART_FORWARD: Vec3 = Vec3::Y;
    const DART_MODEL_FORWARD: Vec3 = Vec3::NEG_Y;
    const DART_SPEED_MPS: f32 = 17.0;
    const DART_MASS_KG: f32 = 0.25;
    const DART_COLLIDER_RADIUS_M: f32 = 0.001;
    const DART_COLLIDER_LENGTH_M: f32 = 0.001;
    const DART_SPAWN_OFFSET_M: f32 = 0.00;

    let Ok(launcher) = launchers.single() else {
        return;
    };

    let direction = launcher
        .rotation()
        .mul_vec3(DART_FORWARD)
        .normalize_or_zero();
    if direction == Vec3::ZERO {
        return;
    }

    stats.increase_launch();

    let transform =
        Transform::from_translation(launcher.translation() + direction * DART_SPAWN_OFFSET_M)
            .with_rotation(
                launcher.rotation() * Quat::from_rotation_arc(DART_MODEL_FORWARD, DART_FORWARD),
            );
    let voxel = |size| {
        ColliderConstructorHierarchy::new(ColliderConstructor::VoxelizedTrimeshFromMesh {
            voxel_size: size,
            fill_mode: FillMode::FloodFill {
                detect_cavities: true,
            },
        })
        .with_default_layers(GameLayer::projectile_collision_layers(true))
    };
    commands.spawn((
        RigidBody::Dynamic,
        voxel(0.005),
        Mass(DART_MASS_KG),
        Friction::new(config.projectile.friction),
        Restitution::new(0.55),
        LinearDamping(config.projectile.linear_damping),
        GameLayer::projectile_collision_layers(true),
        WorldAssetRoot(setting.0.clone()),
        transform,
        LinearVelocity(direction * DART_SPEED_MPS),
        ProjectileLifetime(Timer::from_seconds(
            config.projectile.lifetime,
            TimerMode::Once,
        )),
        Projectile,
        DartProjectile,
    ));
    request_controller_rumble(
        controller.as_deref(),
        &mut rumble_requests,
        GamepadRumbleIntensity {
            strong_motor: 0.65,
            weak_motor: 0.35,
        },
        Duration::from_millis(140),
    );
}

pub fn cleanup_projectiles(
    time: Res<Time>,
    virtual_time: Res<Time<Virtual>>,
    mut commands: Commands,
    mut projectiles: Query<(Entity, &mut ProjectileLifetime)>,
) {
    for (entity, mut lifetime) in &mut projectiles {
        lifetime.tick(time.delta());
        if lifetime.is_finished() {
            crate::fire_trace::emit(serde_json::json!({
                "event": "terminal",
                "projectile": entity.to_bits().to_string(),
                "state": "miss_confirmed",
                "reason": "expired",
                "sim_ns": virtual_time.elapsed().as_nanos().to_string(),
            }));
            commands.entity(entity).despawn();
        }
    }
}

#[cfg(test)]
#[path = "projectile_tests.rs"]
mod tests;
