"""Reconfigure a planar arm while maintaining a fixed tip position."""

from pathlib import Path

import numpy as np

from mastermlx.robotics import DHLink, RobotModel


def simulate():
    robot = RobotModel.from_dh(
        [DHLink(a=1, alpha=0, d=0, theta=0) for _ in range(3)],
        joint_limits=[[-2, 2]] * 3,
    )
    dt = 0.005
    time = np.arange(801) * dt
    q = np.empty((time.size, 3))
    q[0] = [1.9, -1.2, .8]
    target = robot.fk(q[0])[:3, 3]
    for i in range(len(time) - 1):
        # Correct small integration errors using measured tip position.
        velocity = 10 * (target - robot.fk(q[i])[:3, 3])
        rates = robot.differential_ik(
            q[i], velocity, translational=True, posture_gain=1.,
            velocity_limits=1., time_step=dt,
        )
        q[i + 1] = q[i] + dt * rates
    frames = np.array([robot.positions(row) for row in q])
    error_mm = 1000 * np.linalg.norm(frames[:, -1] - target, axis=1)
    margin = np.min(2 - np.abs(q), axis=1)
    return time, frames, error_mm, margin


def plot(time, frames, error_mm, margin):
    import matplotlib.pyplot as plt

    ink, teal, coral, gray = "#16344a", "#007968", "#c0512f", "#4d677b"
    fig = plt.figure(figsize=(11, 6.2), facecolor="#f7f9fa")
    fig.text(.055, .903, "One tip position, two arm postures", weight="bold", fontsize=22, color=ink)
    fig.text(.055, .845, "Planar 3R arm   /   1 m links   /   Joint bounds ±2 rad   /   5 ms time step",
             fontsize=11, color=gray)
    arm = fig.add_axes([.045, .115, .425, .655])
    for i in range(40, len(time), 60):
        arm.plot(*frames[i, :, :2].T, color="#ccd9df", lw=1.1)
    for i, color, label in [(0, coral, "Start"), (-1, teal, "End")]:
        arm.plot(*frames[i, :, :2].T, "o-", lw=3.7, color=color, markeredgecolor="white",
                 markeredgewidth=1.5, ms=10, label=label)
    arm.scatter(*frames[0, -1, :2], s=170, facecolors="none", edgecolors=ink, zorder=5)
    arm.text(.13, -.015, "Base", color=ink, va="center", weight="bold")
    arm.text(frames[0,-1,0]-.14, frames[0,-1,1], "Tip target", ha="right", color=ink, weight="bold")
    arm.legend(loc="center left", bbox_to_anchor=(.85, .45), frameon=False, labelcolor=ink)
    arm.set_aspect("equal")
    arm.set_xlim(-.85, 1.8)
    arm.set_ylim(-.18, 2.9)
    arm.axis("off")
    for y, data, title, color in [
        (.555, margin, "Distance to nearest joint limit  (rad)", teal),
        (.205, error_mm, "Tip position error  (mm)", ink),
    ]:
        ax = fig.add_axes([.515, y, .43, .2], facecolor="none")
        ax.set_title(title, loc="left", color=ink, fontsize=11, weight="bold", pad=10)
        ax.plot(time, data, color=color, lw=2.5)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dae2e5")
        ax.tick_params(length=0, colors=gray, pad=6)
        ax.set(xlim=(0, time[-1]), ylim=(0, max(data)*1.1), xticks=np.arange(5))
    ax.set_xlabel("Time (s)", color=gray)
    fig.text(.055, .05, f"Joint margin   {margin[0]:.2f} → {margin[-1]:.2f} rad", weight="bold", color=teal, fontsize=12)
    fig.text(.515, .05, f"Peak tip error   {max(error_mm):.3f} mm", weight="bold", color=ink, fontsize=12)
    path = Path(__file__).resolve().parents[1] / "outputs/robotics/nullspace.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    t, frames, error, margin = simulate()
    print(f"Minimum joint margin: {margin[0]:.4f} -> {margin[-1]:.4f} rad")
    print(f"Peak tip error: {max(error):.4f} mm")
    plot(t, frames, error, margin)
