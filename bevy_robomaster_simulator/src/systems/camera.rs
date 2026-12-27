use bevy::input::mouse::MouseMotion;
use bevy::prelude::*;
use bevy::window::{CursorGrabMode, CursorOptions};
use std::f32::consts::PI;

use crate::components::{
    CameraMode, Controlled, FollowingType, Infantry, InfantryGimbal, InfantryLaunchOffset,
    InfantryViewOffset, MainCamera,
};
use crate::config::SimulationConfig;
use crate::systems::ControllerState;

fn set_cursor_captured(cursor_options: &mut CursorOptions, captured: bool) {
    cursor_options.visible = !captured;
    cursor_options.grab_mode = if captured {
        CursorGrabMode::Locked
    } else {
        CursorGrabMode::None
    };
}

pub fn should_capture_cursor_on_startup(eval_spec_active: bool) -> bool {
    !eval_spec_active
}

pub fn capture_cursor_on_startup(
    config: Res<SimulationConfig>,
    mut cursor_options: Single<&mut CursorOptions>,
) {
    let capture = !config.radar_station.is_enabled()
        && should_capture_cursor_on_startup(crate::eval_scenario::spec_active());
    set_cursor_captured(&mut cursor_options, capture);
}

pub fn should_capture_cursor(
    currently_captured: bool,
    escape_just_pressed: bool,
    shift_pressed: bool,
    left_just_pressed: bool,
    ui_wants_pointer: bool,
) -> Option<bool> {
    if escape_just_pressed {
        return Some(false);
    }
    if !currently_captured && shift_pressed && left_just_pressed && !ui_wants_pointer {
        return Some(true);
    }
    None
}

pub fn cursor_capture_controls(
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    keyboard: Res<ButtonInput<KeyCode>>,
    ui_capture: Option<Res<crate::waveform::UiInputCapture>>,
    mut cursor_options: Single<&mut CursorOptions>,
) {
    if crate::eval_scenario::spec_active() {
        return;
    }
    let shift_pressed =
        keyboard.pressed(KeyCode::ShiftLeft) || keyboard.pressed(KeyCode::ShiftRight);
    let currently_captured = cursor_options.grab_mode != CursorGrabMode::None;
    let ui_wants_pointer = ui_capture.is_some_and(|c| c.wants_pointer);

    if let Some(captured) = should_capture_cursor(
        currently_captured,
        keyboard.just_pressed(KeyCode::Escape),
        shift_pressed,
        mouse_buttons.just_pressed(MouseButton::Left),
        ui_wants_pointer,
    ) {
        set_cursor_captured(&mut cursor_options, captured);
    }
}

pub fn following_controls(mut mode: ResMut<CameraMode>, controller: Res<ControllerState>) {
    if controller.controlled.switch_camera_just_pressed {
        mode.0 = match mode.0 {
            FollowingType::Free => FollowingType::Robot,
            FollowingType::Robot => FollowingType::ThirdPerson,
            FollowingType::ThirdPerson => FollowingType::Free,
        };
    }
}

pub fn update_camera_follow(
    camera_query: Single<(&mut Transform, &MainCamera), Without<Controlled>>,
    infantry: Single<&Transform, (With<Infantry>, With<Controlled>)>,
    gimbal: Single<&Transform, (With<Controlled>, With<InfantryGimbal>)>,
    view_offset: Single<&Transform, (With<Controlled>, With<InfantryViewOffset>)>,
    launch_offset: Single<&Transform, (With<Controlled>, With<InfantryLaunchOffset>)>,
    mode: Res<CameraMode>,
) {
    let gimbal_transform = gimbal.into_inner();
    let (mut camera_transform, camera_offset) = camera_query.into_inner();

    match mode.0 {
        FollowingType::Robot => {
            let view_offset_transform = view_offset.into_inner();
            let gimbal_world_rotation = infantry.rotation * gimbal_transform.rotation;
            let view_offset_world = gimbal_world_rotation * view_offset_transform.translation;

            camera_transform.translation = infantry.translation + view_offset_world;
            camera_transform.rotation = (gimbal_world_rotation
                * launch_offset.rotation
                * Quat::from_euler(EulerRot::ZYX, 0.0, 0.0, PI / 2.0))
            .normalize()
        }
        FollowingType::ThirdPerson => {
            let base_transform = infantry.into_inner();
            let offset = base_transform.rotation * camera_offset.follow_offset;
            camera_transform.translation = base_transform.translation + offset;
            camera_transform.look_at(base_transform.translation, Vec3::Y);
        }
        FollowingType::Free => {}
    }
}

pub fn freecam_controls(
    time: Res<Time>,
    mode: Res<CameraMode>,
    config: Res<SimulationConfig>,
    mut mouse_motion_events: MessageReader<MouseMotion>,
    keyboard: Res<ButtonInput<KeyCode>>,
    cursor_options: Single<&CursorOptions>,
    camera_query: Single<&mut Transform, (With<MainCamera>, Without<Infantry>)>,
) {
    if mode.0 != FollowingType::Free {
        return;
    }

    let delta = time.delta_secs();
    let mut camera_transform = camera_query.into_inner();

    let mut mouse_delta = Vec2::ZERO;
    for event in mouse_motion_events.read() {
        mouse_delta += event.delta;
    }

    if mouse_delta != Vec2::ZERO && cursor_options.grab_mode != CursorGrabMode::None {
        let (yaw, pitch, roll) = camera_transform.rotation.to_euler(EulerRot::YXZ);

        let new_yaw = yaw - mouse_delta.x * config.camera.mouse_sensitivity;
        let new_pitch = (pitch - mouse_delta.y * config.camera.mouse_sensitivity).clamp(-1.4, 1.4);

        camera_transform.rotation = Quat::from_euler(EulerRot::YXZ, new_yaw, new_pitch, roll);
    }

    let speed = config.camera.free_move_speed * delta;
    let forward = camera_transform.forward();
    let right = camera_transform.right();
    let up = camera_transform.up();

    if keyboard.pressed(KeyCode::KeyW) {
        camera_transform.translation += forward * speed;
    }
    if keyboard.pressed(KeyCode::KeyS) {
        camera_transform.translation -= forward * speed;
    }
    if keyboard.pressed(KeyCode::KeyA) {
        camera_transform.translation -= right * speed;
    }
    if keyboard.pressed(KeyCode::KeyD) {
        camera_transform.translation += right * speed;
    }
    if keyboard.pressed(KeyCode::KeyN) {
        camera_transform.translation += up * speed;
    }
    if keyboard.pressed(KeyCode::KeyJ) {
        camera_transform.translation -= up * speed;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_capture_hides_and_locks_until_released() {
        let mut cursor = CursorOptions::default();

        set_cursor_captured(&mut cursor, true);
        assert!(!cursor.visible);
        assert_eq!(cursor.grab_mode, CursorGrabMode::Locked);

        set_cursor_captured(&mut cursor, false);
        assert!(cursor.visible);
        assert_eq!(cursor.grab_mode, CursorGrabMode::None);
    }

    #[test]
    fn reentering_mouse_control_requires_shift_and_left_click_outside_ui() {
        assert_eq!(should_capture_cursor(false, false, false, true, false), None);
        assert_eq!(should_capture_cursor(false, false, true, false, false), None);
        assert_eq!(should_capture_cursor(false, false, false, false, false), None);
        assert_eq!(should_capture_cursor(false, false, true, true, true), None);
        assert_eq!(
            should_capture_cursor(false, false, true, true, false),
            Some(true)
        );
        assert_eq!(
            should_capture_cursor(true, true, false, false, false),
            Some(false)
        );
        assert_eq!(should_capture_cursor(true, false, true, true, false), None);
    }

    #[test]
    fn startup_cursor_capture_is_disabled_during_eval_scenarios() {
        assert!(!should_capture_cursor_on_startup(true));
        assert!(should_capture_cursor_on_startup(false));
    }
}
