# Articulated aerial robots after PR 1525

The fork keeps the differential action models for existing applications.
For new problems, build the dynamics, costs and constraints separately.
The following function takes a Pinocchio floating-base model and a list of
`DistributedThruster` objects. Each thruster identifies its mounting frame.
Create the frames before constructing the state.

```python
import crocoddyl as c


def make_action(model, thrusters, dt):
    robot = c.StateMultibody(model)
    state = c.StateMultibodyWithThrusts(robot, len(thrusters))
    act = c.ActuationModelFloatingBaseThrusterRates(state, thrusters)
    contacts = c.ImplicitConstraintModelMultiple(robot, act.nu)
    dynamics = c.DynamicsModelConstrainedForward(state, act, contacts)
    costs = c.CostModelSum(state, act.nu)
    residual = c.ResidualModelControl(state, act.nu)
    costs.addCost("effort", c.CostModelResidual(state, residual), 0.01)
    constraints = c.ConstraintModelManager(state, act.nu)
    return c.IntegratedActionModelEuler(
        dynamics, costs, constraints, None, c.IntegratorTime(dt, False)
    )
```

The state is `[q, v, thrust]` and the input is `[thrust_rate, joint_torque]`.
The acceleration uses the current thrust. Euler adds `dt * thrust_rate` to
the stored thrust. Set each thruster's `delta_thrust_max` before creating
the actuator. Limits on thrust itself need separate state constraints.
The augmented state currently supports Euler integration only.

Add contacts to the robot's implicit constraint stack before constructing
dynamics. Robot-only residuals and full-state residuals can share the
augmented cost sum and constraint manager. Contact force sensitivities
include thrust columns even when the contact is defined on the robot.
For a rolling sole, set `sole.lateral_free` before wrapping the
`ContactModelRolling` in `ImplicitConstraintModelRolling(sole)`. Rebuild
the stack and action data when changing that mode. A released lateral
direction leaves four independent constraint rows.

Use `SolverHpipmSQP` for fixed-parameter shooting problems with control
bounds. For bounded phase parameters, use FDDP with `AStateQP` and a dense
ODYN build. ODYN's dense solver handles the phase parameter subproblem.
The ODYN trajectory SQP solver uses its sparse backend. Rebuild all C++
consumers with the same ODYN include paths after changing backends.

See [the Python tests](../unittest/bindings/test_thrust_gradients.py)
for a four-rotor model with moving frames, contact derivatives, time-step
sensitivity and a bounded HPIPM solve. The C++ test
`test_fddp_rejected_parameter_restoration` in
[the solver tests](../unittest/test_parameterized_solvers.cpp) exercises
the parameter QP in both scalar types.
