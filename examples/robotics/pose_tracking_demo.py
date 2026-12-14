"""Track a rigid target with a six-axis serial URDF arm under gravity."""

from pathlib import Path

import numpy as np

from mastermlx import LinkInertia, OperationalSpaceController, RobotWorkcell, URDFRobotModel


def six_axis_arm():
    axes = ["0 0 1", "0 1 0", "0 1 0", "1 0 0", "0 1 0", "1 0 0"]
    origins = ["0 0 .18", "0 0 .16", ".36 0 0", ".28 0 0", ".10 0 0", ".09 0 0"]
    parts = ['<robot name="six_axis"><link name="link0"/>']
    for i, (axis, origin) in enumerate(zip(axes, origins)):
        parts.append(f"""
          <link name="link{i+1}"/>
          <joint type="revolute" name="joint{i+1}">
            <parent link="link{i}"/><child link="link{i+1}"/>
            <axis xyz="{axis}"/><origin xyz="{origin}"/>
          </joint>""")
    parts.append("</robot>")
    tool = np.eye(4)
    tool[0, 3] = .12
    inertias = [
        LinkInertia(mass=m, center_of_mass=(d, 0, 0), inertia=(.002, iy, iy))
        for m, d, iy in [(2., 0, .01), (1.6, .18, .02), (1.2, .14, .012),
                         (.65, .05, .002), (.5, .045, .002), (.3, .06, .002)]
    ]
    return URDFRobotModel.from_urdf("".join(parts), tool=tool, link_inertias=inertias)


def simulate():
    robot = six_axis_arm()
    start = np.array([-.35, -.85, 1.25, .3, -.95, -.25])
    goal = np.array([.35, -1.05, 1.35, -.2, -.65, .85])
    controller = OperationalSpaceController(
        robot, task="pose", kp=100, kd=20, orientation_scale=.3, damping=.001,
    )
    dt = .005
    result = RobotWorkcell(robot).simulate_tracking(
        np.tile(goal, (400, 1)), controller=controller, state=np.r_[start, np.zeros(6)], dt=dt,
    )
    poses = np.asarray(result.poses)
    target = robot.fk(goal)
    distance = 1000 * np.linalg.norm(poses[:, :3, 3] - target[:3, 3], axis=1)
    angle = np.degrees(np.r_[np.arccos(np.clip(
        (np.trace(target[:3, :3] @ poses[0, :3, :3].T) - 1) / 2, -1, 1
    )), result.orientation_error_rad])
    print(f"Position error: {distance[0]:.3f} -> {distance[-1]:.6f} mm")
    print(f"Orientation error: {angle[0]:.3f} -> {angle[-1]:.6f} degrees")
    return robot, result, distance, angle


def plot(robot, result, distance, angle):
    import matplotlib.pyplot as plt

    ink, teal, orange, gray = "#15334e", "#007e78", "#bd5126", "#50687e"
    fig = plt.figure(figsize=(11, 6), facecolor="#f7f9fb")
    fig.text(.05, .9, "Six-axis arm   /   Reaching a target pose", color=ink, fontsize=20, weight="bold")
    fig.text(.05, .835, "Fixed base     •     Gravity enabled     •     5 ms integration step     •     2 s simulation",
             color=gray, fontsize=11)
    arm = fig.add_axes([-.005, .065, .52, .755], projection="3d", facecolor="none")
    arm.set_proj_type("ortho")
    arm.view_init(elev=36, azim=-56)
    arm.set(xlim=(-.08, .8), ylim=(-.44, .44), zlim=(0, .8))
    arm.set_box_aspect((1, 1, .91), zoom=1.15)
    arm.set_axis_off()
    for d in np.arange(-.4, .41, .1):
        arm.plot([0, .8], [d, d], [0, 0], color="#dce4eb", lw=.7)
        arm.plot([d+.4]*2, [-.4, .4], [0, 0], color="#dce4eb", lw=.7)
    poses = np.asarray(result.poses)
    for idx, color in [(0, orange), (-1, teal)]:
        points = robot.frame_positions(result.states[idx, :6])
        arm.plot(*points.T, "o-", lw=5, color=color, markeredgecolor="white", ms=8)
        tip = poses[idx, :3, 3]
        for direction in poses[idx, :3, :3].T:
            arm.quiver(*tip, *direction, length=.085, color=color, arrow_length_ratio=.25)
    arm.plot(*poses[:, :3, 3].T, "--", color=ink, lw=1.7)
    fig.text(.078, .082, "Start", weight="bold", color=orange)
    fig.text(.167, .082, "End", weight="bold", color=teal)
    fig.text(.245, .082, "Dashed line: tool path", color=ink)
    t = np.arange(len(distance)) * result.dt
    for y, data, title, color in [
        (.54, distance, "Position error (mm)", teal), (.2, angle, "Orientation error (degrees)", ink),
    ]:
        ax = fig.add_axes([.56, y, .39, .175], facecolor="none")
        ax.set_title(title, color=ink, loc="left", weight="bold", fontsize=11, pad=10)
        ax.plot(t, data, color=color, lw=2.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=gray)
        ax.grid(axis="y", color="#dae2e9")
        ax.set(xlim=(0, t[-1]), ylim=(0, max(data)*1.06), xticks=np.arange(0, 2.1, .5))
    ax.set_xlabel("Time (s)", color=gray)
    path = Path(__file__).resolve().parents[1] / "outputs/robotics/pose_tracking.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    plot(*simulate())
