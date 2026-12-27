//! First-person inspection of a cooked building at its actual scale.

mod art;
mod rules;
use thrum::prelude::*;

pub fn game() -> Game {
    Game::new("Visit")
        .add(rules_module!(crate::rules))
        .scene((rules::building, display))
}

fn display(scene: &mut Scene) {
    scene.sky(Sky::clear().sun(26.0, 155.0));
    scene.lens(Lens::clean().exposure(0.65));
    scene.ground(Ground::flat().on(rules::SOLID).material(Color::hex(0x958a79)));
    scene.camera(
        Camera3d::eyes_of_my_character()
            .look(rules::Walk::LOOK)
            .height(1.59)
            .fov(67.0),
    );
    scene.pause_menu(PauseMenu::new());
}
