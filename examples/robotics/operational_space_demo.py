"""Compare Cartesian feedback and feedforward on the same vertical circle."""

from pathlib import Path

import numpy as np

from mastermlx import OperationalSpaceController, URDFRobotModel

if __package__:
    from .recursive_dynamics_demo import ARM
else:
    from recursive_dynamics_demo import ARM


def simulate():
    tool = np.eye(4)
    tool[0, 3] = .8
    robot = URDFRobotModel.from_urdf(ARM, tool=tool)
    dt, duration, radius = .005, 4., .2
    time = np.arange(round(duration / dt) + 1) * dt
    s = time / duration
    # Smooth start and finish, with one full turn through the middle.
    phase = 2 * np.pi * (3*s**2 - 2*s**3)
    speed = 2 * np.pi * (6*s - 6*s**2) / duration
    accel = 2 * np.pi * (6 - 12*s) / duration**2
    radial = np.column_stack([np.cos(phase), np.sin(phase), np.zeros_like(s)])
    tangent = np.column_stack([-np.sin(phase), np.cos(phase), np.zeros_like(s)])
    target = [1.15, 0, 0] + radius * radial
    velocity = radius * speed[:, None] * tangent
    acceleration = radius * (accel[:, None] * tangent - speed[:, None]**2 * radial)
    x = target[0, 0]
    elbow = np.arccos((x*x - 1 - .8**2) / 1.6)
    start = np.array([-np.arctan2(.8*np.sin(elbow), 1 + .8*np.cos(elbow)), elbow])
    traces = {}
    for feedforward in [False, True]:
        ctrl = OperationalSpaceController(robot, kp=144, kd=24, gravity=(0, -9.81, 0))
        q, qd = start.copy(), np.zeros(2)
        actual = [robot.fk(q)[:3, 3]]
        for i in range(len(time) - 1):
            extra = dict(velocity=velocity[i], acceleration=acceleration[i]) if feedforward else {}
            tau = ctrl.update(target[i], np.r_[q, qd], dt, **extra)
            qdd = robot.forward_dynamics(q, qd, tau, gravity=ctrl.gravity)
            qd += dt * qdd
            q += dt * qd
            actual.append(robot.fk(q)[:3, 3])
        path = np.asarray(actual)
        error = 1000 * np.linalg.norm(path - target, axis=1)
        label = "Feedback + feedforward" if feedforward else "Feedback only"
        traces[label] = path, error
        print(f"{label}: RMS {np.sqrt(np.mean(error**2)):.3f} mm, peak {error.max():.3f} mm")
    return time, target, traces


def plot(time, target, traces):
    import matplotlib.pyplot as plt

    ink, orange, teal = "#19344b", "#bb502b", "#00776d"
    fig = plt.figure(figsize=(11, 5.6), facecolor="#f7f9fb")
    fig.text(.06, .89, "Tracking a circle under gravity", color=ink, weight="bold", fontsize=21)
    fig.text(.06, .81, "Vertical 2R arm   /   Radius 0.20 m   /   One turn in 4 s   /   5 ms step",
             color="#4d6577", fontsize=11)
    left = fig.add_axes([.07, .16, .35, .54])
    right = fig.add_axes([.53, .16, .42, .54])
    for ax, title in [(left, "Tip path (m)"), (right, "Position error (mm)")]:
        ax.set_facecolor("none")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelcolor="#516578")
        ax.grid(color="#dee5e9", linewidth=.7)
        ax.set_title(title, loc="left", pad=10, color=ink, weight="bold")
    left.set_aspect("equal")
    left.set_xlabel("X (m)")
    left.set_ylabel("Y (m)")
    right.set_xlabel("Time (s)")
    right.set_xlim(0, time[-1])
    for (label, (path, error)), color in zip(traces.items(), [orange, teal]):
        left.plot(*path[:, :2].T, color=color, lw=2)
        right.plot(time, error, color=color, lw=2.5, label=label)
        # Mark positions at the same instant to expose phase lag.
        left.scatter(*path[len(time)//2, :2], color=color, s=65, zorder=5)
    left.scatter(*target[::40, :2].T, s=8, c=ink, zorder=4)
    right.legend(frameon=False, loc="center", fontsize=10)
    fig.text(.07, .035, "Small dots mark the reference circle. Large dots show both tip positions at 2 s.", color=ink)
    path = Path(__file__).resolve().parents[1] / "outputs/robotics/operational_space.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    plot(*simulate())
