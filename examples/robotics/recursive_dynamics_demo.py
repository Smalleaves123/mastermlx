"""Compare two durations for the same vertical-plane arm motion."""

from pathlib import Path

import numpy as np

from mastermlx.robotics import URDFRobotModel


ARM = """
<robot name="two_link_arm">
  <link name="base"/>
  <link name="upper">
    <inertial>
      <origin xyz="0.5 0 0"/><mass value="1"/>
      <inertia ixx="0.001" iyy="0.084" izz="0.084" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <link name="forearm">
    <inertial>
      <origin xyz="0.4 0 0"/><mass value="0.8"/>
      <inertia ixx="0.001" iyy="0.043" izz="0.043" ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="upper"/><axis xyz="0 0 1"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper"/><child link="forearm"/>
    <origin xyz="1 0 0"/><axis xyz="0 0 1"/>
  </joint>
</robot>
"""


def evaluate():
    robot = URDFRobotModel.from_urdf(ARM)
    gravity = (0, -9.81, 0)
    # Quintic time scaling gives zero endpoint velocity and acceleration.
    s = np.linspace(0, 1, 201)[:, None]
    delta = np.array([1.5, -.9])
    q = [-.8, 1.] + s**3 * (10 - 15*s + 6*s**2) * delta
    weight = robot.gravity_forces_batch(q, gravity=gravity)
    curves = {}
    for duration in (2., 1.):
        qd = 30 * s**2 * (1-s)**2 * delta / duration
        qdd = 60 * s * (1-s) * (1-2*s) * delta / duration**2
        torque = robot.inverse_dynamics_batch(q, qd, qdd, gravity=gravity)
        recovered = robot.forward_dynamics_batch(q, qd, torque, gravity=gravity)
        np.testing.assert_allclose(recovered, qdd, atol=1e-10)
        curves[duration] = torque
        print(f"{duration:g} s | peak absolute torque (N m): {np.max(abs(torque), axis=0)}")
    np.testing.assert_allclose(curves[1.] - weight, 4 * (curves[2.] - weight), atol=1e-10)
    return s[:, 0], curves, weight


def plot(progress, curves, weight):
    import matplotlib.pyplot as plt

    ink, blue, orange, gray = "#132e47", "#097f87", "#c3502c", "#64798a"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), facecolor="#f7f9fa")
    fig.subplots_adjust(left=.07, right=.96, top=.69, bottom=.24, wspace=.24)
    fig.text(.06, .89, "Same arm motion, half the time", weight="bold", color=ink, fontsize=21)
    fig.text(.06, .82, "Vertical two-link arm   /   Joint torque in N·m   /   Gravity acts downward",
             color=gray, fontsize=11)
    for i, ax in enumerate(axes):
        ax.set_facecolor("none")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d9e2e8")
        ax.tick_params(length=0, pad=6, labelcolor=gray)
        ax.set_title(["Shoulder", "Elbow"][i], loc="left", color=ink, weight="bold", pad=10)
        for duration, color in [(1., orange), (2., blue)]:
            ax.plot(progress * 100, curves[duration][:, i], lw=2.6, color=color, label=f"{duration:g} s")
        ax.plot(progress * 100, weight[:, i], lw=1.6, ls="--", color=gray, label="Gravity only")
        ax.set_xlim(0, 100)
        ax.set_xlabel("Elapsed time (% of duration)", color=gray, labelpad=7)
    axes[0].legend(frameon=False, ncol=3, loc="lower left", fontsize=9, bbox_to_anchor=(-.02, -.03))
    fig.text(.06, .045, "Halving the duration multiplies the torque above or below the gravity curve by four.",
             color=ink, fontsize=11)
    path = Path(__file__).resolve().parents[1] / "outputs/robotics/recursive_dynamics.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    plot(*evaluate())
