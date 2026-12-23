import random

SIZE = 8
SHELVES = {(1, 1), (2, 1), (5, 1), (6, 1), (1, 5), (2, 5), (5, 5), (6, 5)}
FORKLIFT_ROW = 3
ACTIONS = ["up", "down", "left", "right", "wait"]
MOVES = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0), "wait": (0, 0)}
SLIP = 0.1  # chance a move fails, so the world has some uncertainty

def random_state(rng=random):
    fx = rng.randrange(SIZE)
    free = [(x, y) for x in range(SIZE) for y in range(SIZE)
            if (x, y) not in SHELVES and (x, y) != (fx, FORKLIFT_ROW)]
    rx, ry = rng.choice(free)
    return (rx, ry, fx, rng.choice([-1, 1]))  # robot x, robot y, forklift x, direction

def step(state, action, rng=random):
    rx, ry, fx, d = state

    # Forklift moves first; it turns around if blocked
    nfx = fx + d
    if not 0 <= nfx < SIZE or (nfx, FORKLIFT_ROW) == (rx, ry):
        d, nfx = -d, fx

    # Robot moves
    dx, dy = MOVES[action]
    nx, ny = rx + dx, ry + dy
    blocked = (not (0 <= nx < SIZE and 0 <= ny < SIZE)
               or (nx, ny) in SHELVES
               or (nx, ny) == (nfx, FORKLIFT_ROW))
    if blocked or rng.random() < SLIP:
        nx, ny = rx, ry

    return (nx, ny, nfx, d)

if __name__ == "__main__":
    s = random_state()
    for _ in range(10):
        a = random.choice(ACTIONS)
        ns = step(s, a)
        print(s, a, "->", ns)
        s = ns
