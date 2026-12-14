"""Sweep a two-link arm toward extension and measure achievable radial speed."""

from pathlib import Path

import numpy as np

from mastermlx.robotics import DHLink, RobotModel


def sweep():
    robot = RobotModel.from_dh([DHLink(a=1, alpha=0, d=0, theta=0) for _ in range(2)])
    degrees = np.linspace(0, 90, 361)
    elbow = np.deg2rad(degrees)
    # Symmetric joint angles put the tip on the positive x axis.
    q = np.column_stack((-elbow / 2, elbow))
    task = np.tile([0.1, 0, 0], (len(q), 1))
    raw = robot.differential_ik_batch(q, task, translational=True, damping=0)
    limited = robot.differential_ik_batch(
        q, task, translational=True, damping=0, velocity_limits=0.5, return_report=True,
    )
    return robot, degrees, q, raw, limited


def plot_sweep(robot, degrees, q, raw, limited):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    ink, teal, orange, gray = "#153148", "#007c78", "#c55426", "#587083"
    fig = plt.figure(figsize=(11, 6.4), facecolor="#f8fafb")
    fig.text(.065, .91, "How fast can the arm extend?", fontsize=21, weight="bold", color=ink)
    fig.text(.065, .85, "Two 1 m links   /   Requested tip speed 0.10 m/s along +x   /   Joint limit 0.50 rad/s",
             fontsize=11, color=gray)
    arm = fig.add_axes([.055, .32, .39, .46])
    speed = fig.add_axes([.55, .55, .395, .21])
    tip = fig.add_axes([.55, .19, .395, .21])
    for angle, color in [(90, "#9ab2c0"), (40, "#54778b"), (10, orange), (0, ink)]:
        row = q[np.searchsorted(degrees, angle)]
        xy = robot.positions(row)[:, :2]
        arm.plot(*xy.T, "o-", lw=2.8, ms=7, color=color, markeredgecolor="white", markeredgewidth=1)
        if angle:
            arm.text(*xy[1], f"   {angle}°", va="top", color=color, weight="bold")
    arm.annotate("0°   full extension", (2, 0), xytext=(1.3, .23), color=ink,
                 arrowprops={"arrowstyle": "-", "color": ink})
    arm.text(0, .11, "Base", ha="center", color=ink)
    arm.set(xlim=(-.2, 2.35), ylim=(-1, .45), aspect="equal")
    arm.axis("off")
    arm.text(.04, .0, "Arm configurations", transform=arm.transAxes, weight="bold", color=ink)
    for ax in (speed, tip):
        ax.set_facecolor("none")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=gray, labelsize=9, pad=6)
        ax.grid(axis="y", color="#dae3e7")
        ax.set_xlim(0, 90)
        ax.set_xticks(np.arange(0, 91, 15))
        ax.axvspan(0, np.degrees(2 * np.arcsin(.2)), color="#f9e5da", alpha=.8)
    speed.set_title("Peak absolute joint rate  (rad/s)", loc="left", color=ink, weight="bold", fontsize=11)
    speed.semilogy(degrees[1:], np.max(abs(raw[1:]), axis=1), color=orange, lw=2, label="Unrestricted")
    speed.semilogy(degrees[1:], np.max(abs(limited.joint_velocity[1:]), axis=1), color=teal, lw=2.5, label="Limited")
    speed.set_yticks([.2, .5, 2, 10, 40])
    speed.yaxis.set_major_formatter(ScalarFormatter())
    speed.minorticks_off()
    speed.legend(frameon=False, fontsize=9, loc="upper right")
    tip.set_title("Achieved tip speed along +x  (m/s)", loc="left", color=ink, weight="bold", fontsize=11)
    tip.plot(degrees, limited.achieved_velocity[:, 0], lw=2.5, color=teal)
    tip.set(ylim=(-.005, .115), yticks=[0, .05, .1], xlabel="Elbow angle (degrees)")
    fig.text(.065, .075, "At 0°, neither joint can move the tip outward.\nBelow 23.1°, the rate limit reduces tip speed.",
             fontsize=10, color=ink, linespacing=1.5)
    output = Path(__file__).resolve().parents[1] / "outputs/robotics/differential_ik.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    plot_sweep(*sweep())
