"""Loaders that map external datasets onto a common sample format.

Planned common format (one timestep):
    rgb        (H, W, 3) uint8       optional
    imu        (S, 6)    float32     optional, S = number of IMUs (acc + gyro)
    tactile    (T, C)    float32     optional, T = taxels, C = channels (1 = pressure, 3 = magnetic xyz / force)
    joints     (J,)      float32     hand joint state (robot) or retargeted human pose
    label      dict                  e.g. grasp success / stability / phase
"""
