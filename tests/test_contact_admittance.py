import numpy as np
import pytest

from mastermlx import CartesianAdmittance, LinkInertia, OperationalSpaceController, RobotWorkcell, URDFRobotModel
from mastermlx.sim import PlaneContact


def test_unilateral_contact_and_sliding_friction():
    surface = PlaneContact([0, 0, .3], [0, 0, 3], stiffness=1000, damping=10, friction=.5, slip_speed=.02)
    # An approaching point above the plane has no load. Rapid separation cannot create tension.
    for z, vz in [(.31, -2.), (.29, 2.)]:
        sample = surface.evaluate([0, 0, z], [.1, 0, vz])
        np.testing.assert_array_equal(sample.force, np.zeros(3))
    sample = surface.evaluate([0, 0, .29], [.3, .4, -.2])
    assert sample.penetration == pytest.approx(.01)
    assert sample.normal_force == pytest.approx(12.)
    np.testing.assert_allclose(sample.force, [-3.6, -4.8, 12])
    slow = surface.evaluate([0, 0, .29], [.01, 0, 0])
    np.testing.assert_allclose(slow.force, [-2.5, 0, 10])


def test_tilted_plane_force_and_dissipation():
    plane = PlaneContact([1, 0, 0], [0, 1, 1], stiffness=200, damping=5, friction=.4)
    velocity = np.array([.3, -.1, -.2])
    sample = plane.evaluate([.2, -.1, 0], velocity)
    assert sample.force @ plane.normal == pytest.approx(sample.normal_force)
    friction = sample.force - sample.normal_force * plane.normal
    assert friction @ velocity < 0
    assert np.linalg.norm(friction) == pytest.approx(.4 * sample.normal_force)


def test_admittance_backward_euler_equilibrium_release_and_reset():
    adm = CartesianAdmittance(mass=[1, 2, 3], damping=20, stiffness=[100, 200, 300])
    force = np.array([1, -4, 3])
    first = adm.update(force, .01)
    expected = .01 * force / (adm.mass + .01 * adm.damping + .01**2 * adm.stiffness)
    np.testing.assert_allclose(first.velocity, expected)
    np.testing.assert_allclose(first.offset, .01 * expected)
    first.offset[:] = 100
    np.testing.assert_allclose(adm.offset, .01 * expected)
    for _ in range(800):
        adm.update(force, .01)
    np.testing.assert_allclose(adm.offset, force / adm.stiffness, atol=1e-10)
    for _ in range(800):
        adm.update(np.zeros(3), .01)
    np.testing.assert_allclose(adm.offset, 0, atol=1e-10)
    adm.update(force, .01)
    adm.reset()
    np.testing.assert_array_equal(adm.velocity, np.zeros(3))
    np.testing.assert_array_equal(adm.offset, np.zeros(3))


def test_clamping_removes_velocity_and_allows_immediate_release():
    adm = CartesianAdmittance(max_offset=[.01, 0., .01])
    sample = adm.update([-100, 100, 100], .1)
    np.testing.assert_allclose(sample.offset, [-.01, 0, .01])
    np.testing.assert_allclose(sample.velocity, 0)
    assert sample.limited.all()
    released = adm.update([0, 0, 0], .1)
    assert released.offset[0] > -.01 and released.offset[2] < .01


def slide():
    robot = URDFRobotModel.from_urdf("""
    <robot name="slide"><link name="base"/><link name="tool"/>
      <joint type="prismatic" name="x">
        <parent link="base"/><child link="tool"/><axis xyz="1 0 0"/>
      </joint>
    </robot>""", link_inertias=[LinkInertia(mass=2.)])
    return RobotWorkcell(robot)


def test_contact_force_is_external_to_actuator_clipping():
    cell = slide()
    surface = PlaneContact([0, 0, 0], [1, 0, 0], stiffness=1000.)
    ctrl = OperationalSpaceController(cell.robot, kp=100, kd=0, output_limits=(-1, 1))
    result = cell.simulate_tracking([[-.1]], state=[-.01, 0], controller=ctrl, contact=surface, dt=.01)
    np.testing.assert_allclose(result.controls, [[-1.]])
    np.testing.assert_allclose(result.contact_force, [[10, 0, 0]])
    np.testing.assert_allclose(result.contact_torque, [[10]])
    # 9 N net on a 2 kg carriage.
    assert result.states[1, 1] == pytest.approx(.045)


def test_admittance_statically_loaded_slide_and_nominal_error():
    cell = slide()
    surface = PlaneContact([0, 0, 0], [1, 0, 0], stiffness=1000, damping=10)
    adm = CartesianAdmittance(mass=1, damping=60, stiffness=500)
    adm.update([80, 0, 0], .05)
    ctrl = OperationalSpaceController(cell.robot, kp=400, kd=40, damping=0.)
    result = cell.simulate_tracking(np.full((500, 1), -.03), controller=ctrl, contact=surface,
                                    admittance=adm, dt=.005)
    # Three compliances in series: contact, virtual spring, position servo.
    load = .03 / (1/1000 + 1/500 + 1/(2*400))
    assert result.normal_force[-1] == pytest.approx(load, rel=1e-5)
    assert result.admittance_offset[-1, 0] == pytest.approx(load / 500, rel=1e-5)
    assert result.compliant_position_error[-1, 0] == pytest.approx(load / 800, rel=1e-5)
    np.testing.assert_allclose(result.admittance_offset[0], 0)
    np.testing.assert_allclose(result.position_error, result.compliant_position_error + result.admittance_offset)


def test_contact_incompatible_modes_are_rejected():
    cell = slide()
    with pytest.raises(ValueError, match="torque"):
        cell.simulate_tracking([[0]], controller="pd", contact=PlaneContact([0]*3, [1, 0, 0], stiffness=10))
    with pytest.raises(ValueError, match="contact"):
        cell.simulate_tracking([[0]], controller="operational_space", admittance=CartesianAdmittance())


@pytest.mark.parametrize("params", [{"mass": 0}, {"stiffness": -1}, {"damping": np.nan}, {"max_offset": -1}])
def test_invalid_virtual_dynamics(params):
    with pytest.raises(ValueError):
        CartesianAdmittance(**params)


@pytest.mark.parametrize("normal, options", [
    ([0, 0, 0], {}), ([1, 0, 0], {"damping": -1}), ([1, 0, 0], {"friction": np.nan}),
    ([0, 1, 0], {"slip_speed": 0}),
])
def test_invalid_contact_parameters(normal, options):
    with pytest.raises(ValueError):
        PlaneContact([0, 0, 0], normal, stiffness=1., **options)
