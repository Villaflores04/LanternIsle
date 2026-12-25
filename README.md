# Lantern Isle

A 3D Zelda-style adventure that runs in the browser. Play as Pip, explore the islands, clear the dungeons and bring back the light of the Lantern.

The whole game is one file, `index.html`, built with [three.js](https://threejs.org/) r128 (loaded from cdnjs). There is no build step. Pip's model is `models/pip.glb`; it needs the game to be served over http (a double-clicked file shows the built-in Pip). Add `?oldpip` to the address to see the old one. Captain Vorn’s model is `models/vorn.glb`; `?oldvorn` shows the old one.

## Play

- Open `index.html` in a browser, or
- turn on GitHub Pages for this repo (Settings → Pages → Deploy from branch → `main` / root) and play at `https://villaflores04.github.io/lanternisle/`.

Works on phones (landscape recommended) and desktop.

## Controls

| Action | Touch | Keyboard |
| --- | --- | --- |
| Move | Left joystick | WASD / arrow keys |
| Sword / talk | Sword button | Space / J / Enter |
| Item (bow, water gun, hook, shield) | Item button. Tap to use; hold and drag to aim, release to fire | L / G |
| Jump | Jump button | Shift / K |
| Roll | Roll button | R |
| Map, bag, settings | Top-left and top-right buttons | |

Progress saves automatically in the browser.

Settings has an **RTX** switch (off by default): toy/vinyl surface shading, glossy water with shoreline foam, ambient occlusion, bloom and ACES tone mapping. No depth of field. It is shader work, not hardware ray tracing.

The switch cycles **Off, On, Ultra**. Ultra is for high-end devices: sea reflections, 4096 soft shadows every frame, finer ambient occlusion, 1.5x supersampling, sun rays and a glow around lamps and windows.

The steel and Tide swords are models (`models/sword-*.glb`). `?oldsword` shows the built-in ones.
