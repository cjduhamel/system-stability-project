import numpy as np

from src.controllers.pid import PIDController, Controller
from src.integrators import Integrator, RK4Integrator, EulerIntegrator, VelocityVerletIntegrator
from src.models.plant import SingleAxisPlant
from src.simulators.simulator import Simulator
from src.models.disturbance import DisturbanceModel, GaussianDisturbance
from src.utils.Plotter import Plotter

#test the open-loop plant with a constant torque and no disturbances
def test_open_loop():
    # Define initial conditions and the constant control torque
    init_roll_angle = 0.1  # Initial roll angle in radians
    init_roll_rate = 0.0   # Initial roll rate in radians per second
    moment_of_inertia = 0.01  # Moment of inertia
    control_torque = 0.01  # Constant torque in N m

    # Define simulation parameters
    dt = 0.01  # Time step
    t_final = 8.0  # Final time for the simulation

    # Create an instance of the SingleAxisPlant
    integrator = RK4Integrator()
    plant = SingleAxisPlant(integrator, init_roll_angle, init_roll_rate, moment_of_inertia, dt=dt)

    # Run the open-loop simulation without feedback or disturbances
    time_history = np.arange(int(t_final / dt) + 1) * dt
    state_history = [plant.get_state().copy()]
    for current_time in time_history[:-1]:
        state_history.append(plant.step(current_time, control_torque).copy())
    state_history = np.array(state_history)

    #Calculate the analytical trajectories, including the initial conditions
    analytical_roll_angle = init_roll_angle + init_roll_rate * time_history + control_torque / (2 * moment_of_inertia) * time_history**2
    analytical_roll_rate = init_roll_rate + control_torque / moment_of_inertia * time_history

    #plot the numerical and analytical trajectories
    plotter = Plotter("./report/figures")
    fig, ax = plotter.create_axes()

    ax.plot(time_history, state_history[:, 0], label='Roll Angle (rad)')
    ax.plot(time_history, state_history[:, 1], label='Roll Rate (rad/s)')
    ax.plot(time_history, analytical_roll_angle, linestyle='--', label='Analytical Roll Angle (rad)')
    ax.plot(time_history, analytical_roll_rate, linestyle='--', label='Analytical Roll Rate (rad/s)')

    plotter.make_fig(fig, ax, title='Open Loop Plant Simulation', xlabel='Time (s)', ylabel='State Variables', filename='open_loop_simulation.png', show=True)


#test the PD controller against the analytical steady state
def test_pd_controller():
    # Define initial conditions
    init_roll_angle = 0.1  # Initial roll angle in radians
    init_roll_rate = 0.0   # Initial roll rate in radians per second
    moment_of_inertia = 0.01  # Moment of inertia

    #Define the PD controller gains
    Kp = 0.6 # Proportional gain
    Ki = 0.0 # No integral term for PD control
    Kd = 0.15 # Derivative gain

    # Create an instance of the RK4Integrator
    integrator = RK4Integrator()

    # Create an instance of the SingleAxisPlant
    plant = SingleAxisPlant(integrator, init_roll_angle, init_roll_rate, moment_of_inertia)

    # Define a constant disturbance torque for the analytical comparison
    disturbance_torque = 0.01  # Constant torque in N m

    # Define PD controller gains
    controller = PIDController(Kp, Ki, Kd, setpoint=0.0)

    # Define simulation parameters
    dt = 0.01  # Time step
    t_final = 8.0  # Final time for the simulation

    # Create an instance of the Simulator
    initial_conditions = np.array([init_roll_angle, init_roll_rate])
    simulator = Simulator(initial_conditions, plant, controller, dt=dt)

    # Run the simulation
    time_history, state_history = simulator.run(t_final, disturbance_torques=disturbance_torque)

    #Get the control and disturbance input histories
    control_times, control_history = simulator.get_control_history()
    disturbance_times, disturbance_history = simulator.get_disturbance_history()

    #create a plotter instance
    plotter = Plotter("./report/figures")

    fig, ax = plotter.create_axes()

    ax.plot(time_history, state_history[:, 0], label='Roll Angle (rad)')
    ax.plot(time_history, state_history[:, 1], label='Roll Rate (rad/s)')

    #The PD steady state has an angle offset of d_0 / Kp and zero roll rate
    steady_state_roll_angle = controller.setpoint + disturbance_torque / Kp
    steady_state = [(steady_state_roll_angle, 'Analytical Steady State Roll Angle (rad)'),
                    (0.0, 'Analytical Steady State Roll Rate (rad/s)')]
    plotter.make_fig(fig, ax, title='PD Controller Simulation', xlabel='Time (s)', ylabel='State Variables', h_lines=steady_state, filename='pd_single_axis_plant_simulation.png', show=True)


    #plot the phase portrait (roll angle vs roll rate)
    fig2, ax2 = plotter.create_axes()
    ax2.plot(state_history[:, 0], state_history[:, 1], label='Phase Portrait')
    plotter.make_fig(fig2, ax2, title='PD Phase Portrait', xlabel='Roll Angle (rad)', ylabel='Roll Rate (rad/s)', filename='pd_phase_portrait.png', show=True)


    #plot the control torque over time
    fig3, ax3 = plotter.create_axes()
    ax3.step(control_times, control_history, where='post', label='Control Torque')
    plotter.make_fig(fig3, ax3, title='PD Control Input', xlabel='Time (s)', ylabel='Torque (N m)', filename='pd_control_input.png', show=True)


    #plot the disturbance torque over time
    fig4, ax4 = plotter.create_axes()
    ax4.step(disturbance_times, disturbance_history, where='post', label='Disturbance Torque')
    plotter.make_fig(fig4, ax4, title='PD Disturbance Input', xlabel='Time (s)', ylabel='Torque (N m)', filename='pd_disturbance_input.png', show=True)



#test a single axis plant, with a single run
def test_single_axis_plant():
    # Define initial conditions
    init_roll_angle = 0.1  # Initial roll angle in radians
    init_roll_rate = 0.0   # Initial roll rate in radians per second
    moment_of_inertia = 0.01  # Moment of inertia

    #Define the PID controller gains
    Kp = 0.6 # Proportional gain
    Ki = 0.5 # Integral gain
    Kd = 0.15 # Derivative gain

    # Create an instance of the RK4Integrator
    integrator = RK4Integrator()

    # Create an instance of the SingleAxisPlant
    plant = SingleAxisPlant(integrator, init_roll_angle, init_roll_rate, moment_of_inertia)

    # Create an instance of the DisturbanceModel
    np.random.seed(42)  # Use a fixed seed for reproducible Gaussian disturbances
    disturbance_model = GaussianDisturbance(mean=0.0, std_dev=0.01)  # Example disturbance model

    # Define PID controller gains
    controller = PIDController(Kp, Ki, Kd, setpoint=0.0)

    # Define simulation parameters
    dt = 0.01  # Time step
    t_final = 8.0  # Final time for the simulation

    # Create an instance of the Simulator
    initial_conditions = np.array([init_roll_angle, init_roll_rate])
    simulator = Simulator(initial_conditions, plant, controller, disturbance_model=disturbance_model, dt=dt)

    # Run the simulation
    time_history, state_history = simulator.run(t_final)

    #Get the control and disturbance input histories
    control_times, control_history = simulator.get_control_history()
    disturbance_times, disturbance_history = simulator.get_disturbance_history()

    #create a plotter instance
    plotter = Plotter("./report/figures")

    fig, ax = plotter.create_axes()

    ax.plot(time_history, state_history[:, 0], label='Roll Angle (rad)')
    ax.plot(time_history, state_history[:, 1], label='Roll Rate (rad/s)')

    #The PID equilibrium has zero angle error and roll rate; noise causes fluctuations around it
    steady_state = [(controller.setpoint, 'Steady State Roll Angle (rad) and Roll Rate (rad/s)')]
    plotter.make_fig(fig, ax, title='Single Axis Plant Simulation', xlabel='Time (s)', ylabel='State Variables', h_lines=steady_state, filename='single_axis_plant_simulation.png', show=True)


    #plot the phase portrait (roll angle vs roll rate)
    fig2, ax2 = plotter.create_axes()
    ax2.plot(state_history[:, 0], state_history[:, 1], label='Phase Portrait')
    plotter.make_fig(fig2, ax2, title='Phase Portrait', xlabel='Roll Angle (rad)', ylabel='Roll Rate (rad/s)', filename='phase_portrait.png', show=True)


    #plot the control torque over time
    fig3, ax3 = plotter.create_axes()
    ax3.step(control_times, control_history, where='post', label='Control Torque')
    plotter.make_fig(fig3, ax3, title='Control Input', xlabel='Time (s)', ylabel='Torque (N m)', filename='control_input.png', show=True)


    #plot the disturbance torque over time
    fig4, ax4 = plotter.create_axes()
    ax4.step(disturbance_times, disturbance_history, where='post', label='Disturbance Torque')
    plotter.make_fig(fig4, ax4, title='Disturbance Input', xlabel='Time (s)', ylabel='Torque (N m)', filename='disturbance_input.png', show=True)



if __name__ == "__main__":
    test_open_loop()
    test_pd_controller()
    test_single_axis_plant()
