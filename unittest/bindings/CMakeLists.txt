set(${PROJECT_NAME}_PYTHON_BINDINGS_TESTS
    states
    actions
    shooting
    problem_abstract
    parameterized_problems
    parameterized_solvers
    callbacks
    solvers
    costs
    cost_sum
    constraint_manager
    dynamics
    multibody_dynamics
    params
    params_data
    parameter_manager
    time_parameterization
    lqr
    implicit_constraints
    multibody_actuation
    inertial_parameterization
    parameter_energy_residuals
    numdiff
    observers
    squashing
    thrust_gradients
    copy)

if(BUILD_WITH_CODEGEN_SUPPORT)
  list(APPEND ${PROJECT_NAME}_PYTHON_BINDINGS_TESTS codegen_float32)
endif()

python_build(. "test_utils.py")

# Prefer the fetched loader paired with the URDFs over older ROS overlays.
set(BINDINGS_TEST_MODULES "bindings/python")
if(DEFINED example-robot-data_BINARY_DIR AND TARGET example-robot-data)
  file(RELATIVE_PATH ROBOT_DATA_PYTHON "${PROJECT_BINARY_DIR}"
       "${example-robot-data_BINARY_DIR}/python")
  list(APPEND BINDINGS_TEST_MODULES "${ROBOT_DATA_PYTHON}")
endif()
compute_pythonpath(BINDINGS_TEST_ENV ${BINDINGS_TEST_MODULES})
foreach(TEST ${${PROJECT_NAME}_PYTHON_BINDINGS_TESTS})
  python_build(. "test_${TEST}.py")
  add_python_unit_test("test_pybinds_${TEST}"
                       "unittest/bindings/test_${TEST}.py" ${BINDINGS_TEST_MODULES})
  add_custom_target(
    "test_pybinds_${TEST}"
    ${CMAKE_COMMAND} -E env
    "${BINDINGS_TEST_ENV}"
    ${PYTHON_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/test_${TEST}.py")
endforeach()
