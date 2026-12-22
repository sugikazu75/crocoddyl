import unittest

import numpy as np
import pinocchio

import crocoddyl

EPS = 1e-6


def build_model(cost=None, constraint=None, damping=1e-9, articulated=False):
    model = pinocchio.buildSampleModelHumanoidRandom()
    thrusters = []
    offsets = ([0.15, 0, 0], [0, 0.15, 0], [-0.15, 0, 0], [0, -0.15, 0])
    for i, offset in enumerate(offsets):
        placement = pinocchio.SE3(np.eye(3), np.array(offset))
        frame = 1
        if articulated:
            # Two rotors per moving link exercise both Jacobian transforms
            # and the accumulation of external forces on a common joint.
            joint = model.getJointId("rarm6_joint" if i < 2 else "larm6_joint")
            frame = model.addFrame(
                pinocchio.Frame(
                    f"rotor{i}", joint, placement, pinocchio.FrameType.OP_FRAME
                )
            )
        thrusters.append(crocoddyl.DistributedThruster(frame, placement, 0.02))
    robot = crocoddyl.StateMultibody(model)
    state = crocoddyl.StateMultibodyWithThrusts(robot, 4)
    actuation = crocoddyl.ActuationModelFloatingBaseThrusterRates(state, thrusters)
    frame_id = model.getFrameId("rleg6_joint")
    contacts = crocoddyl.ContactModelMultiple(robot, actuation.nu)
    contacts.addContact(
        "c",
        crocoddyl.ContactModel6D(
            robot,
            frame_id,
            pinocchio.SE3.Identity(),
            pinocchio.LOCAL,
            actuation.nu,
            np.zeros(2),
        ),
    )
    costs = crocoddyl.CostModelSum(robot, actuation.nu)
    if cost is not None:
        costs.addCost("res", cost(robot, frame_id, actuation.nu), 1e-2)
    constraints = crocoddyl.ConstraintModelManager(robot, actuation.nu)
    if constraint is not None:
        constraints.addConstraint("res", constraint(robot, frame_id, actuation.nu))
    dam = crocoddyl.DifferentialActionModelContactFwdDynamicsWithThrusts(
        state, actuation, contacts, costs, constraints, damping, True
    )
    return state, dam


def force_residual(robot, frame_id, nu):
    res = crocoddyl.ResidualModelContactForce(
        robot, frame_id, pinocchio.Force.Zero(), 6, nu
    )
    return crocoddyl.CostModelResidual(robot, res)


def cone_residual(robot, frame_id, nu):
    cone = crocoddyl.FrictionCone(np.eye(3), 0.7, 4, False)
    res = crocoddyl.ResidualModelContactFrictionCone(robot, frame_id, cone, nu)
    # Bounds that every row exceeds, so the barrier is active whatever the random
    # state: with the cone bounds, the force is inside the cone for some states and
    # the cost and its gradient vanish.
    n = cone.lb.size
    act = crocoddyl.ActivationModelQuadraticBarrier(
        crocoddyl.ActivationBounds(np.full(n, -np.inf), np.full(n, -1e3))
    )
    return crocoddyl.CostModelResidual(robot, act, res)


def force_equality(robot, frame_id, nu):
    res = crocoddyl.ResidualModelContactForce(
        robot, frame_id, pinocchio.Force.Zero(), 6, nu
    )
    return crocoddyl.ConstraintModelResidual(robot, res)


def cone_inequality(robot, frame_id, nu):
    cone = crocoddyl.FrictionCone(np.eye(3), 0.7, 4, False)
    res = crocoddyl.ResidualModelContactFrictionCone(robot, frame_id, cone, nu)
    return crocoddyl.ConstraintModelResidual(robot, res, cone.lb, cone.ub)


class ThrustGradientTestCase(unittest.TestCase):
    COST = None
    CONSTRAINT = None

    def setUp(self):
        if self.COST is None and self.CONSTRAINT is None:
            self.skipTest("abstract test case")
        rng = np.random.default_rng(0)
        self.state, self.dam = build_model(self.COST, self.CONSTRAINT)
        self.data = self.dam.createData()
        self.x = self.state.rand()
        self.u = rng.random(self.dam.nu)
        self.ndx = self.state.ndx
        self.nf = self.state.ndx - 2 * self.state.nv

    def eval(self, x):
        self.dam.calc(self.data, x, self.u)
        return (
            self.data.cost,
            self.data.xout.copy(),
            self.data.g.copy(),
            self.data.h.copy(),
        )

    def num_diff(self):
        lx, fx = np.zeros(self.ndx), np.zeros((self.state.nv, self.ndx))
        gx = np.zeros((self.dam.ng, self.ndx))
        hx = np.zeros((self.dam.nh, self.ndx))
        for i in range(self.ndx):
            dx = np.zeros(self.ndx)
            dx[i] = EPS
            cp, ap, gp, hp = self.eval(self.state.integrate(self.x, dx))
            cm, am, gm, hm = self.eval(self.state.integrate(self.x, -dx))
            lx[i] = (cp - cm) / (2 * EPS)
            fx[:, i] = (ap - am) / (2 * EPS)
            gx[:, i] = (gp - gm) / (2 * EPS)
            hx[:, i] = (hp - hm) / (2 * EPS)
        return lx, fx, gx, hx

    def test_thrust_columns(self):
        self.dam.calc(self.data, self.x, self.u)
        self.dam.calcDiff(self.data, self.x, self.u)
        Lx, Fx = self.data.Lx.copy(), self.data.Fx.copy()
        Gx, Hx = self.data.Gx.copy(), self.data.Hx.copy()
        lx, fx, gx, hx = self.num_diff()
        thrust = np.hstack([lx[-self.nf :], gx[:, -self.nf :].ravel()])
        thrust = np.hstack([thrust, hx[:, -self.nf :].ravel()])
        self.assertGreater(np.linalg.norm(thrust), 1e-8, "Degenerate test.")
        self.assertTrue(np.allclose(Fx, fx, atol=1e-4), "Wrong Fx.")
        self.assertTrue(np.allclose(Lx, lx, atol=1e-4), "Wrong Lx.")
        self.assertTrue(np.allclose(Gx, gx, atol=1e-4), "Wrong Gx.")
        self.assertTrue(np.allclose(Hx, hx, atol=1e-4), "Wrong Hx.")


class ContactForceThrustGradientTest(ThrustGradientTestCase):
    COST = staticmethod(force_residual)


class FrictionConeThrustGradientTest(ThrustGradientTestCase):
    COST = staticmethod(cone_residual)


class ContactForceConstraintThrustGradientTest(ThrustGradientTestCase):
    CONSTRAINT = staticmethod(force_equality)


class FrictionConeConstraintThrustGradientTest(ThrustGradientTestCase):
    CONSTRAINT = staticmethod(cone_inequality)


class ThrustBarrierHessianTest(unittest.TestCase):
    def test_thrust_block(self):
        state, dam = build_model()
        nf = state.ndx - 2 * state.nv
        dam.set_thrust_barrier(
            np.array([2.0, 3.0, 4.0, 5.0]), np.full(nf, 0.5), np.full(nf, 0.6)
        )
        data = dam.createData()
        x = state.rand()
        u = np.random.default_rng(0).random(dam.nu)
        # Below, inside, above and below the bounds
        x[-nf:] = [0.0, 0.55, 1.0, 0.2]
        dam.calc(data, x, u)
        dam.calcDiff(data, x, u)
        Lxx = data.Lxx[-nf:, -nf:].copy()
        lxx = np.zeros((nf, nf))
        for i in range(nf):
            dx = np.zeros(state.ndx)
            dx[state.ndx - nf + i] = EPS
            grads = []
            for xi in (state.integrate(x, dx), state.integrate(x, -dx)):
                dam.calc(data, xi, u)
                dam.calcDiff(data, xi, u)
                grads.append(data.Lx[-nf:].copy())
            lxx[:, i] = (grads[0] - grads[1]) / (2 * EPS)
        self.assertGreater(np.linalg.norm(lxx), 1e-8, "Degenerate test.")
        self.assertTrue(np.allclose(Lxx, lxx, atol=1e-4), "Wrong thrust Lxx.")


class IntegratedInequalityBoundsTest(unittest.TestCase):
    def test_bounds_reach_the_solver(self):
        def force_above_bound(robot, frame_id, nu):
            res = crocoddyl.ResidualModelContactForce(
                robot, frame_id, pinocchio.Force.Zero(), 6, nu
            )
            return crocoddyl.ConstraintModelResidual(
                robot, res, np.full(6, 1e3), np.full(6, 2e3), False
            )

        state, dam = build_model(constraint=force_above_bound)
        model = crocoddyl.IntegratedActionModelEulerWithThrusts(dam, 1e-3)
        problem = crocoddyl.ShootingProblem(state.rand(), [model], model)
        solver = crocoddyl.SolverFDDP(problem)
        solver.setCandidate()
        problem.calc(solver.xs, solver.us)
        # With unbounded rows, every value of the residual would be feasible
        self.assertGreater(solver.computeInequalityFeasibility(), 1.0)


def static_normal_force(state, dam, q, thrust):
    # The 6D contact Jacobian of the floating base is invertible, so the base rows of
    # the static balance Jc^T f = g - W_f thrust determine the contact force.
    model = state.pinocchio
    data = model.createData()
    g = pinocchio.computeGeneralizedGravity(model, data, q)
    frame_id = model.getFrameId("rleg6_joint")
    J = pinocchio.computeFrameJacobian(model, data, q, frame_id, pinocchio.LOCAL)
    x = state.zero()
    x[: state.nq] = q
    u = np.zeros(dam.nu)
    actuation_data = dam.actuation.createData()
    dam.actuation.calc(actuation_data, x, u)
    dam.actuation.calcDiff(actuation_data, x, u)
    W_f = actuation_data.dtau_dx[:6, -dam.nf :]
    f = np.linalg.solve(J[:, :6].T, g[:6] - W_f @ thrust)
    return f[2]


class EquilibriumThrustTest(unittest.TestCase):
    def test_min_normal_force(self):
        state, dam = build_model()
        data = dam.createData()
        # A random configuration may have no bounded static equilibrium
        q = state.zero()[: state.nq]
        default = dam.computeEquilibriumThrust(data, q)
        self.assertTrue(
            np.allclose(default, dam.computeEquilibriumThrust(data, q, 0.0))
        )
        # The random model fixes how much normal force a static equilibrium can
        # reach, so a constant bound can be infeasible. Ask for slightly more than the
        # default solution provides instead.
        bound = static_normal_force(state, dam, q, default) + 1.0
        loaded = dam.computeEquilibriumThrust(data, q, bound)
        self.assertFalse(np.allclose(default, loaded), "Bound had no effect.")
        self.assertAlmostEqual(
            static_normal_force(state, dam, q, loaded), bound, places=6
        )


class ThrustDynamicsTest(unittest.TestCase):
    def setUp(self):
        self.state, self.legacy = build_model(damping=0.0, articulated=True)
        self.robot = self.state.state
        self.frame = self.robot.pinocchio.getFrameId("rleg6_joint")
        self.nu = self.legacy.nu
        self.dt = 0.007
        self.x = self.state.rand()
        self.u = np.random.default_rng(42).normal(size=self.nu)

    def action(self, rolling=None, timeopt=False):
        stack = crocoddyl.ImplicitConstraintModelMultiple(self.robot, self.nu)
        costs = crocoddyl.CostModelSum(self.state, self.nu)
        constraints = crocoddyl.ConstraintModelManager(self.state, self.nu)
        if rolling is None:
            contact = crocoddyl.ContactModel(
                self.robot,
                self.frame,
                pinocchio.SE3.Identity(),
                pinocchio.LOCAL,
                self.nu,
                np.zeros(2),
                [True] * 6,
            )
            residual = crocoddyl.ResidualModelContactForce(
                self.robot, self.frame, pinocchio.Force.Zero(), 6, self.nu
            )
        else:
            sole = crocoddyl.ContactModelRolling(
                self.robot, self.frame, 0.05, pinocchio.SE3.Identity(), self.nu
            )
            sole.lateral_free = rolling
            contact = crocoddyl.ImplicitConstraintModelRolling(sole)
            residual = crocoddyl.ResidualModelContactLineWrenchCone(
                self.robot, self.frame, crocoddyl.LineWrenchCone(0.7, 0.2), self.nu
            )
        stack.addConstraint("foot", contact)
        constraints.addConstraint(
            "wrench", crocoddyl.ConstraintModelResidual(self.robot, residual)
        )
        costs.addCost("wrench", crocoddyl.CostModelResidual(self.robot, residual), 1e-3)
        for name, state in [("robot", self.robot), ("augmented", self.state)]:
            residual = crocoddyl.ResidualModelState(state, state.zero(), self.nu)
            costs.addCost(name, crocoddyl.CostModelResidual(state, residual), 0.1)
        dynamics = crocoddyl.DynamicsModelConstrainedForward(
            self.state, self.legacy.actuation, stack, int(timeopt)
        )
        time = crocoddyl.IntegratorTime(self.dt, timeopt)
        action = crocoddyl.IntegratedActionModelEuler(
            dynamics, costs, constraints, None, time
        )
        data = action.createData()
        if timeopt:
            params = crocoddyl.ParameterManager(self.state)
            params.addParam("time", crocoddyl.IntegratorTimeoptParams(self.state, time))
            action.set_params(data, params)
            action.update_p(data, np.array([np.log(self.dt)]))
        return action, data

    def test_matches_differential_action(self):
        action, data = self.action()
        old = crocoddyl.IntegratedActionModelEulerWithThrusts(self.legacy, self.dt)
        ref = old.createData()
        for model, d in [(action, data), (old, ref)]:
            model.calc(d, self.x, self.u)
            model.calcDiff(d, self.x, self.u)
        for attr in ["xnext", "Fx", "Fu"]:
            np.testing.assert_allclose(
                getattr(data, attr), getattr(ref, attr), rtol=1e-7, atol=1e-8
            )
        np.testing.assert_allclose(data.xnext[-4:], self.x[-4:] + self.dt * self.u[:4])
        action.calc(data, self.x)
        action.calcDiff(data, self.x)
        np.testing.assert_allclose(data.xnext, self.x)

    def test_force_and_state_derivatives(self):
        for released in [None, False, True]:
            with self.subTest(lateral_free=released):
                action, data = self.action(released)
                action.calc(data, self.x, self.u)
                action.calcDiff(data, self.x, self.u)
                y = data.xnext.copy()
                jac = np.block(
                    [
                        [data.Fx, data.Fu],
                        [data.Hx, data.Hu],
                        [data.Lx[None, :], data.Lu[None, :]],
                    ]
                )
                self.assertGreater(np.linalg.norm(data.Hx[:, -4:]), 1e-8)

                def evaluate(delta):
                    x = self.state.integrate(self.x, delta[: self.state.ndx])
                    action.calc(data, x, self.u + delta[self.state.ndx :])
                    return np.r_[self.state.diff(y, data.xnext), data.h, data.cost]

                for i, delta in enumerate(np.eye(jac.shape[1]) * EPS):
                    diff = (evaluate(delta) - evaluate(-delta)) / (2 * EPS)
                    np.testing.assert_allclose(
                        jac[:, i], diff, rtol=2e-4, atol=2e-5, err_msg=f"column {i}"
                    )

    @unittest.skipUnless(hasattr(crocoddyl, "SolverHpipmSQP"), "HPIPM disabled")
    def test_hpipm_thrust_rate_limits(self):
        thrusters = list(self.legacy.actuation.thrusters)
        limit = 8.0
        for rotor in thrusters:
            rotor.delta_thrust_max = limit
        actuator = crocoddyl.ActuationModelFloatingBaseThrusterRates(
            self.state, thrusters
        )
        stack = crocoddyl.ImplicitConstraintModelMultiple(self.robot, self.nu)
        dynamics = crocoddyl.DynamicsModelConstrainedForward(
            self.state, actuator, stack
        )
        costs = crocoddyl.CostModelSum(self.state, self.nu)
        for name, residual, weight in [
            (
                "x",
                crocoddyl.ResidualModelState(self.state, self.state.zero(), self.nu),
                1.0,
            ),
            ("u", crocoddyl.ResidualModelControl(self.state, self.nu), 0.01),
        ]:
            costs.addCost(
                name, crocoddyl.CostModelResidual(self.state, residual), weight
            )
        action = crocoddyl.IntegratedActionModelEuler(
            dynamics, costs, None, None, crocoddyl.IntegratorTime(self.dt, False)
        )
        x0 = self.state.zero()
        x0[-4:] = 5.0
        problem = crocoddyl.ShootingProblem(x0, [action] * 3, action)
        problem.nthreads = 1
        solver = crocoddyl.SolverHpipmSQP(problem)
        us = [np.zeros(self.nu) for _ in range(3)]
        xs = problem.rollout(us)
        initial = problem.calc(xs, us)
        self.assertTrue(solver.solve(xs, us, 10, True))
        self.assertLess(solver.cost, initial)
        rates = np.asarray(solver.us)[:, :4]
        self.assertAlmostEqual(np.max(np.abs(rates)), limit, places=5)
        np.testing.assert_allclose(
            np.diff(np.asarray(solver.xs)[:, -4:], axis=0), self.dt * rates, atol=1e-8
        )

    def test_log_time_derivative(self):
        model, data = self.action(timeopt=True)
        model.calc(data, self.x, self.u)
        model.calcDiff(data, self.x, self.u)
        y = data.xnext.copy()
        fp = data.Fp.copy().reshape(-1)
        np.testing.assert_allclose(fp[-4:], self.dt * self.u[:4])

        def evaluate(dp):
            model.update_p(data, np.array([np.log(self.dt) + dp]))
            model.calc(data, self.x, self.u)
            return self.state.diff(y, data.xnext)

        np.testing.assert_allclose(
            fp, (evaluate(EPS) - evaluate(-EPS)) / (2 * EPS), atol=1e-7
        )


if __name__ == "__main__":
    unittest.main()
