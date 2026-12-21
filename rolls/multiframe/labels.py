"""Historical scan-fusion export format. Never consume these IDs as production GT."""
FREE, OBS, FG, GROUND, BG, OCC, IGNORE = 0, 1, 2, 3, 4, 5, 255
SCAN_CONFIG = {
    "grid": {"lower": [0, -25.6, -3], "shape": [128, 128, 15], "size": 0.4},
    "mapping": {"0": "free", "1": "obstacle", "2": "foreground", "3": "ground",
                "4": "bg_only", "5": "occupied", "255": "ignore"},
    "max_dt_ms": 100,
}
