use super::*;
use bevy::asset::AssetPlugin;
use bevy::ecs::system::RunSystemOnce;
use crate::robomaster::prelude::{INFANTRY_THREE_CONFIG, Team};

fn fixture() -> App {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, AssetPlugin::default()))
        .add_message::<GamepadRumbleRequest>()
        .insert_resource(SimulationConfig::default())
        .init_resource::<ProjectileStatistics>()
        .insert_resource(ProjectileSetting(Handle::default(), Handle::default()))
        .init_resource::<ProjectileCooldown>();
    app.world_mut().spawn((Controlled, Infantry::new(Team::Red, INFANTRY_THREE_CONFIG),
        Transform::IDENTITY, LinearVelocity::ZERO, AngularVelocity::ZERO));
    app.world_mut().spawn((Controlled, InfantryGimbal::default(), GlobalTransform::IDENTITY));
    app.world_mut().spawn((Controlled, InfantryLaunchOffset, Transform::IDENTITY));
    app.finish();
    app.cleanup();
    app
}

#[test]
fn sparse_first_request_spawns_one_real_entity() {
    let mut app = fixture();
    app.world_mut().resource_mut::<Time<Virtual>>().advance_by(Duration::from_millis(10));
    app.world_mut().run_system_once(projectile_launch).unwrap();
    app.world_mut().flush();
    assert_eq!(app.world().resource::<ProjectileStatistics>().launch_count, 1);
    let world = app.world_mut();
    assert_eq!(world.query_filtered::<Entity, With<RuneBullet>>().iter(world).count(), 1);
}

fn count(app: &mut App) -> u32 {
    let world=app.world_mut();
    let entities=world.query_filtered::<Entity,With<RuneBullet>>().iter(world).count() as u32;
    assert_eq!(entities,world.resource::<ProjectileStatistics>().launch_count);
    entities
}
fn advance(app: &mut App, dt: Duration) {
    app.world_mut().resource_mut::<Time<Virtual>>().advance_by(dt);
}
fn cooldown(app: &App) -> Duration {
    ProjectileCooldown::duration(app.world().resource::<SimulationConfig>().projectile.cooldown).unwrap()
}
fn request(app: &mut App, source: &str) -> bool { request_projectile(app.world_mut(),source,42) }

#[test]
fn fire_feedback_changes_only_on_a_committed_normal_projectile_spawn() {
    let mut app = fixture();
    assert!(request(&mut app, "talos"));
    assert_eq!(app.world().resource::<crate::components::ProjectileFireFeedback>().toggle, 1);
    assert!(!request(&mut app, "manual"));
    assert_eq!(app.world().resource::<crate::components::ProjectileFireFeedback>().toggle, 1);
    let cd = cooldown(&app);
    advance(&mut app, cd);
    let setting = app.world_mut().remove_resource::<ProjectileSetting>().unwrap();
    assert!(!request(&mut app, "talos"));
    assert_eq!(app.world().resource::<crate::components::ProjectileFireFeedback>().toggle, 1);
    app.world_mut().insert_resource(setting);
    assert!(request(&mut app, "manual"));
    assert_eq!(app.world().resource::<crate::components::ProjectileFireFeedback>().toggle, 0);
    advance(&mut app, cd);
    assert!(request(&mut app, "ros"));
    assert_eq!(app.world().resource::<crate::components::ProjectileFireFeedback>().toggle, 1);
    assert_eq!(count(&mut app), 3);
}

#[test]
fn cooldown_first_after_idle_and_exact_duration_boundaries() {
    let mut app=fixture();
    advance(&mut app,Duration::from_secs(100));
    assert!(request(&mut app,"manual"));
    let cd=cooldown(&app);
    advance(&mut app,cd-Duration::from_nanos(1));
    assert!(!request(&mut app,"talos")); assert_eq!(count(&mut app),1);
    advance(&mut app,Duration::from_nanos(1));
    assert!(request(&mut app,"ros")); assert_eq!(count(&mut app),2);
    advance(&mut app,cd+Duration::from_nanos(1));
    assert!(request(&mut app,"manual"));
    advance(&mut app,Duration::from_secs(100));
    assert!(request(&mut app,"talos"));
    assert!(!request(&mut app,"manual")); assert!(!request(&mut app,"ros"));
    assert_eq!(count(&mut app),4);
}

#[test]
fn cooldown_continuous_frequencies_share_game_time_and_never_catch_up() {
    for step in [Duration::from_millis(1),Duration::from_millis(10),Duration::from_millis(33)] {
        let mut app=fixture(); let cd=cooldown(&app); let mut last=None; let mut total=0;
        for i in 0..400 {
            advance(&mut app,step);
            let now=app.world().resource::<Time<Virtual>>().elapsed();
            if request(&mut app,if i%2==0 {"manual"} else {"talos"}) {
                if let Some(previous)=last {
                    assert!(now-previous>=cd);
                    assert!(now-previous<cd+step,"the first eligible request must not be skipped");
                }
                last=Some(now);total+=1;
            }
            assert!(!request(&mut app,"ros"),"positive cooldown gives at most one same-frame spawn");
        }
        assert!(total>=6,"continuous eligible requests must actually generate projectiles");
        assert_eq!(count(&mut app),total);
        advance(&mut app,Duration::from_secs(30));
        assert!(request(&mut app,"talos"));
        assert!(!request(&mut app,"talos"));
        assert_eq!(count(&mut app),total+1);
    }
}

#[test]
fn cooldown_failed_generation_is_transactional_and_queries_do_not_panic() {
    for failure in 0..7 {
        let mut app=fixture();
        match failure {
            0 => { app.world_mut().remove_resource::<ProjectileSetting>(); },
            1 => { let w=app.world_mut();let e=w.query_filtered::<Entity,With<InfantryLaunchOffset>>().single(w).unwrap();w.despawn(e); },
            2 => { app.world_mut().spawn((Controlled,InfantryGimbal::default(),GlobalTransform::IDENTITY)); },
            3 => { let w=app.world_mut();let mut q=w.query_filtered::<&mut Transform,With<InfantryLaunchOffset>>();q.single_mut(w).unwrap().rotation=Quat::from_xyzw(0.,0.,0.,0.); },
            4 => { let w=app.world_mut();let mut q=w.query_filtered::<&mut Transform,With<Infantry>>();q.single_mut(w).unwrap().translation.x=f32::NAN; },
            5 => { app.world_mut().resource_mut::<SimulationConfig>().projectile.mass=f32::NAN; },
            _ => { app.world_mut().remove_resource::<ProjectileStatistics>(); },
        }
        assert!(!request(&mut app,"talos"));
        assert_eq!(app.world().resource::<ProjectileCooldown>().next_allowed,Duration::ZERO);
        let world=app.world_mut();assert_eq!(world.query_filtered::<Entity,With<RuneBullet>>().iter(world).count(),0);
        if let Some(stats)=world.get_resource::<ProjectileStatistics>() { assert_eq!(stats.launch_count,0); }
    }
    let mut app=fixture();let setting=app.world_mut().remove_resource::<ProjectileSetting>().unwrap();
    assert!(!request(&mut app,"manual"));app.world_mut().insert_resource(setting);
    assert!(request(&mut app,"manual"));assert_eq!(count(&mut app),1);
}

#[test]
fn cooldown_zero_and_illegal_configuration() {
    let mut app=fixture();app.world_mut().resource_mut::<SimulationConfig>().projectile.cooldown=0.;
    assert!(request(&mut app,"manual"));assert!(request(&mut app,"talos"));assert!(request(&mut app,"ros"));
    assert_eq!(count(&mut app),3);
    for value in [-1.,f32::NAN,f32::INFINITY,f32::NEG_INFINITY] {
        assert!(ProjectileCooldown::duration(value).is_err());
        app.world_mut().resource_mut::<SimulationConfig>().projectile.cooldown=value;
        assert!(!request(&mut app,"manual"));assert_eq!(count(&mut app),3);
    }
}

#[test]
fn cooldown_pause_resume_and_time_scaling_use_virtual_clock() {
    let mut app=fixture();assert!(request(&mut app,"manual"));
    let cd=cooldown(&app);
    app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    app.update();
    app.world_mut().resource_mut::<Time<Virtual>>().pause();
    app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(Duration::from_secs(10)));
    app.update();
    assert!(!request(&mut app,"talos"));
    app.world_mut().resource_mut::<Time<Virtual>>().unpause();
    app.world_mut().resource_mut::<Time<Virtual>>().set_relative_speed(0.5);
    app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(cd));app.update();
    assert!(!request(&mut app,"talos"));
    app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(cd+Duration::from_nanos(2)));app.update();
    assert!(request(&mut app,"talos"));assert_eq!(count(&mut app),2);
}

#[cfg(feature="talos")]
#[test]
fn cooldown_actual_talos_and_manual_entry_share_one_world_scope() {
    use crate::talos::plugin::apply_talos_command;
    let mut app=fixture();
    let cmd=talos_ipc::GimbalCmd{timestamp_ns:12,fire_advice:1,distance_m:1.,..default()};
    apply_talos_command(app.world_mut(),cmd);assert_eq!(count(&mut app),1);
    app.world_mut().run_system_once(projectile_launch).unwrap();assert_eq!(count(&mut app),1);
    let cd=cooldown(&app);advance(&mut app,cd);
    app.world_mut().run_system_once(projectile_launch).unwrap();assert_eq!(count(&mut app),2);
    apply_talos_command(app.world_mut(),cmd);assert_eq!(count(&mut app),2);
    advance(&mut app,Duration::from_secs(5));
    apply_talos_command(app.world_mut(),talos_ipc::GimbalCmd{distance_m:-1.,..cmd});
    assert_eq!(count(&mut app),2);
    apply_talos_command(app.world_mut(),cmd);assert_eq!(count(&mut app),3);
}
