"""Compare position, admittance and hybrid force/position surface contact."""

from pathlib import Path

import numpy as np

from mastermlx import (
    CartesianAdmittance,
    HybridForcePositionController,
    OperationalSpaceController,
    RobotWorkcell,
    URDFRobotModel,
)
from mastermlx.sim import PlaneContact

if __package__:
    from .recursive_dynamics_demo import ARM
else:
    from recursive_dynamics_demo import ARM


def simulate(dt=.0025):
    tool = np.eye(4)
    tool[0, 3] = .8
    robot = URDFRobotModel.from_urdf(ARM, tool=tool)
    cell = RobotWorkcell(robot)
    plane = PlaneContact([0, 0, 0], [0, 1, 0], stiffness=2000, damping=25)
    ctrl = OperationalSpaceController(robot, kp=900, kd=60, gravity=(0, -9.81, 0))
    # One second of smooth approach, two seconds of hold, then release.
    times = np.arange(round(5 / dt)) * dt
    phase = np.clip(np.minimum(times, 4 - times), 0, 1)
    height = .04 - .065 * (3 * phase**2 - 2 * phase**3)
    x = 1.25
    elbow = np.arccos((x**2 + height**2 - 1 - .8**2) / 1.6)
    shoulder = np.arctan2(height, x) - np.arctan2(.8 * np.sin(elbow), 1 + .8 * np.cos(elbow))
    reference = np.column_stack([shoulder, elbow])
    runs = {}
    modes = [
        ("Fixed reference", ctrl, None),
        ("Admittance", ctrl, CartesianAdmittance(mass=1.5, damping=45, stiffness=250, max_offset=[0, .04, 0])),
        (
            "Hybrid force",
            HybridForcePositionController(
                robot, plane.normal, desired_force=5., kp=120, kd=25,
                gravity=(0, -9.81, 0), force_gain=.1,
            ),
            None,
        ),
    ]
    for label, controller, admittance in modes:
        result = cell.simulate_tracking(
            reference, controller=controller, contact=plane, admittance=admittance,
            dt=dt, state=np.r_[reference[0], 0., 0.],
        )
        hold = (times >= 2) & (times < 3)
        print(f"{label}: hold {result.normal_force[hold].mean():.3f} N, "
              f"peak {result.normal_force.max():.3f} N, max depth {1000 * result.penetration.max():.3f} mm")
        runs[label] = result
    return times, height, runs


def plot(times, height, runs):
    import matplotlib.pyplot as plt

    ink, teal, orange, gray = "#18364d", "#00766e", "#bd5126", "#52687b"
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, facecolor="#f7f9fb")
    fig.subplots_adjust(left=.09, right=.945, top=.73, bottom=.12, hspace=.4)
    fig.text(.06, .905, "How much force reaches the surface?", color=ink, weight="bold", fontsize=21)
    fig.text(.06, .838, "Two-link arm   /   Same nominal motion and gains   /   Surface stiffness 2,000 N/m",
             color=gray, fontsize=11)
    for ax, title in zip(axes, ["Normal force (N)", "Tool height relative to the surface (mm)"]):
        ax.set_facecolor("none")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelcolor=gray)
        ax.set_xlim(0, 5)
        ax.grid(axis="y", color="#d9e4eb")
        ax.axvspan(1, 3, color="#e6edf3", zorder=0)
        ax.set_title(title, loc="left", weight="bold", color=ink, fontsize=11, pad=9)
    axes[0].set_ylim(-.4, 13)
    axes[0].text(2, 6.6, "Hold", ha="center", color=gray)
    axes[1].plot(times, 1000 * height, color=gray, ls="--", label="Nominal target")
    for (name, run), color in zip(runs.items(), [orange, teal, "#5669a5"]):
        axes[0].plot(times, run.normal_force, color=color, lw=2.5, label=name)
        axes[1].plot(times, 1000 * np.asarray(run.poses)[:-1, 1, 3], color=color, lw=2)
        load = run.normal_force[(times >= 2) & (times < 3)].mean()
        axes[0].text(2.5, load + .6, f"{load:.2f} N", color=color, weight="bold")
    axes[0].legend(loc="center right", frameon=False, fontsize=10)
    axes[1].legend(loc="lower right", frameon=False, fontsize=10)
    axes[1].set_xlabel("Time (s)", color=gray)
    path = Path(__file__).resolve().parents[1] / "outputs/robotics/contact.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    plot(*simulate())
