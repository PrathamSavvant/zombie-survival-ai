"""Play manually or observe a trained survivor in the Zombie Survival RL Lab."""

import argparse
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame

from classical import ARTIFACTS
from environment import ZombieSurvivalEnv
from policies import AGENTS, available_agents, load_policy


CELL = 70
MARGIN = 28
WIDTH = 7 * CELL + 2 * MARGIN
HEIGHT = WIDTH + 220
KEYS = {pygame.K_UP: 0, pygame.K_DOWN: 1, pygame.K_LEFT: 2, pygame.K_RIGHT: 3,
        pygame.K_w: 0, pygame.K_s: 1, pygame.K_a: 2, pygame.K_d: 3}


def tile_rect(tile):
    row, col = tile
    return pygame.Rect(MARGIN + col * CELL, 65 + row * CELL, CELL - 3, CELL - 3)


def draw(screen, env, info, reward, font, small, agent="human", paused=False,
         mission="balanced", boxes=(), sprite=None):
    screen.fill("#171e26")
    title = font.render("ZOMBIE SURVIVAL", True, "#eef4e9")
    screen.blit(title, (MARGIN, 21))

    for row in range(env.SIZE):
        for col in range(env.SIZE):
            tile = (row, col)
            rect = tile_rect(tile)
            color = "#303b46"
            if tile in env.WALLS:
                color = "#66727c"
            elif tile == env.SAFE_ZONE:
                color = "#2c885f"
            pygame.draw.rect(screen, color, rect, border_radius=5)
            if tile == env.SAFE_ZONE:
                label = small.render("SAFE", True, "#ffffff")
                screen.blit(label, label.get_rect(center=rect.center))

    for index, tile in enumerate(env.SUPPLIES):
        if env.supply_mask & (1 << index):
            rect = tile_rect(tile).inflate(-30, -30)
            pygame.draw.rect(screen, "#e2b54c", rect, border_radius=4)
            pygame.draw.line(screen, "#704e21", rect.midtop, rect.midbottom, 3)
            pygame.draw.line(screen, "#704e21", rect.midleft, rect.midright, 3)

    pygame.draw.circle(screen, "#7bc86b", tile_rect(env.survivor).center, 22)
    if sprite is None:
        pygame.draw.circle(screen, "#d56363", tile_rect(env.zombie).center, 23)
    else:
        screen.blit(sprite, sprite.get_rect(center=tile_rect(env.zombie).center))
    for tile, label in ((env.survivor, "S"), (env.zombie, "Z")):
        if label == "Z" and sprite is not None:
            continue
        text = font.render(label, True, "#17232b")
        screen.blit(text, text.get_rect(center=tile_rect(tile).center))

    for row, col, label in boxes:
        rect = tile_rect((row, col))
        pygame.draw.rect(screen, "#f5f0ff", rect, width=2, border_radius=5)
        text = small.render("player" if label == "survivor" else label, True, "#f5f0ff", "#171e26")
        screen.blit(text, (rect.x + 2, rect.y + 2))

    lines = [
        f"Score {env.score:+d}   |   Reward {reward:+d}   |   Turn {env.turn}/{env.MAX_STEPS}",
        info["event"],
        "S Survivor   Z Zombie   Gold Supplies   Green Safe zone",
        f"Agent: {agent.upper()}   Mission: {mission}   {'PAUSED' if paused else ''}",
        "Arrows / WASD  |  Tab agent  |  R restart",
        "Space pause/resume  |  N single step  |  Esc quit",
    ]
    for index, line in enumerate(lines):
        color = "#f7cc70" if index == 1 else "#d5dee4"
        screen.blit(small.render(line, True, color), (MARGIN, 570 + 27 * index))
    pygame.display.flip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=AGENTS, default="human")
    parser.add_argument("--command", help="Interpret a natural-language mission for the DP planner")
    parser.add_argument("--vision", action="store_true", help="Show CNN-detected objects")
    parser.add_argument("--gan-sprite", action="store_true", help="Display a generated zombie sprite")
    parser.add_argument("--speed", type=int, default=250, help="Milliseconds between AI actions")
    args = parser.parse_args()
    missions = "balanced"
    if args.command:
        from language import interpret
        missions, confidence = interpret(args.command)
        print(f"Command interpreted as {missions} ({confidence:.0%} confidence)")
        args.agent = "dp"
    agents = available_agents()
    if args.agent not in agents:
        parser.error(f"Agent {args.agent} is not trained. Run classical.py or deep.py first.")
    agent = args.agent
    policy = load_policy(agent, missions)
    rng = np.random.default_rng(42)
    detector = None
    if args.vision:
        from vision import detection_boxes, keras
        detector = keras.models.load_model(ARTIFACTS / "vision.keras", compile=False)
    pygame.init()
    try:
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Zombie Survival | RL Lab")
        font = pygame.font.SysFont("consolas", 26, bold=True)
        small = pygame.font.SysFont("consolas", 17)
        clock = pygame.time.Clock()
        env = ZombieSurvivalEnv()
        state, info = env.reset()
        reward = 0
        paused = False
        last_action = pygame.time.get_ticks()
        boxes = detection_boxes(detector, state) if detector is not None else []
        sprite = None
        if args.gan_sprite:
            from vision import keras
            generator = keras.models.load_model(ARTIFACTS / "zombie_generator.keras", compile=False)
            mask = generator(rng.normal(size=(1, 32)).astype(np.float32), training=False).numpy()[0, :, :, 0]
            pixels = (mask[..., None] * np.array([180, 235, 135])).astype(np.uint8)
            sprite = pygame.transform.scale(pygame.surfarray.make_surface(pixels.swapaxes(0, 1)), (44, 44))
        running = True
        while running:
            action = None
            changed = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        state, info = env.reset()
                        reward = 0
                        changed = True
                    elif event.key == pygame.K_TAB:
                        agent = agents[(agents.index(agent) + 1) % len(agents)]
                        missions = "balanced"
                        policy = load_policy(agent)
                        state, info = env.reset()
                        reward = 0
                        changed = True
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_n and policy is not None and not env.finished:
                        action = policy(state, rng)
                    elif event.key in KEYS and policy is None and not env.finished:
                        action = KEYS[event.key]
            if policy is not None and not paused and not env.finished and pygame.time.get_ticks() - last_action >= max(30, args.speed):
                action = policy(state, rng)
            if action is not None and not env.finished:
                state, reward, _, _, info = env.step(action)
                last_action = pygame.time.get_ticks()
                changed = True
            if changed and detector is not None:
                boxes = detection_boxes(detector, state)
            draw(screen, env, info, reward, font, small, agent, paused, missions, boxes, sprite)
            clock.tick(30)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
