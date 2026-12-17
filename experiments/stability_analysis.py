import numpy as np
from matplotlib.scale import SymmetricalLogScale


from src.controllers.pid import PIDController, Controller
from src.integrators import Integrator, RK4Integrator, EulerIntegrator, VelocityVerletIntegrator
from src.models.plant import SingleAxisPlant
from src.simulators.simulator import Simulator
from src.models.disturbance import DisturbanceModel, GaussianDisturbance
from src.utils.Plotter import Plotter

def test_stability_condition():
    # Define initial conditions for the four runs
    init_roll_angle = np.full(4, 0.1)  # Initial roll angle in radians
    init_roll_rate = np.zeros(4)       # Initial roll rate in radians per second
    moment_of_inertia = 0.01  # Moment of inertia

    #Define the PID controller gains for two stable and two unstable cases
    Kp = np.full(4, 0.6)  # Proportional gain
    Ki = np.array([0.5, 4.0, 10.0, 11.0])  # Integral gain
    Kd = np.full(4, 0.15)  # Derivative gain

    #The continuous stability condition is Kd * Kp > J * Ki, with positive gains
    stable = (Kp > 0) & (Ki > 0) & (Kd > 0) & (Kd * Kp > moment_of_inertia * Ki)

    # Define simulation parameters
    dt = 0.001  # Small time step to resolve the continuous dynamics
    t_final = 8.0  # Final time for the simulation

    # Create the plant and controller for the ensemble
    integrator = RK4Integrator()
    plant = SingleAxisPlant(integrator, init_roll_angle, init_roll_rate, moment_of_inertia)
    controller = PIDController(Kp, Ki, Kd, setpoint=0.0)

    # Run the simulation without disturbances
    initial_conditions = np.stack((init_roll_angle, init_roll_rate), axis=-1)
    simulator = Simulator(initial_conditions, plant, controller, dt=dt)
    time_history, state_history = simulator.run(t_final)
    control_times, control_history = simulator.get_control_history()

    #create a plotter instance and the three ensemble figures
    plotter = Plotter("./report/figures")
    fig, ax = plotter.create_axes()
    #Zoom around the origin to show the inward and outward spirals
    fig2, ax2 = plotter.create_axes(x_range=(-0.15, 0.15), y_range=(-1.2, 1.2))
    fig3, ax3 = plotter.create_axes()

    #Use the same color for each gain combination across the three plots
    for i in range(len(Ki)):
        status = 'Stable' if stable[i] else 'Unstable'
        label = f'{status}: Kp={Kp[i]:g}, Ki={Ki[i]:g}, Kd={Kd[i]:g}'
        color = f'C{i}'

        #plot the roll angle trajectories
        ax.plot(time_history, state_history[:, i, 0], color=color, label=label)

        #plot the phase portraits (roll angle vs roll rate)
        ax2.plot(state_history[:, i, 0], state_history[:, i, 1], color=color, label=label)

        #plot the control torques over time
        ax3.step(control_times, control_history[:, i], where='post', color=color, label=label)

    plotter.make_fig(fig, ax, title='Stability Analysis: Ensemble Trajectories', xlabel='Time (s)', ylabel='Roll Angle (rad)', filename='stability_ensemble_trajectories.png', show=True)

    plotter.make_fig(fig2, ax2, title='Stability Analysis: Ensemble Phase Portraits', xlabel='Roll Angle (rad)', ylabel='Roll Rate (rad/s)', filename='stability_ensemble_phase_portraits.png', show=True)

    plotter.make_fig(fig3, ax3, title='Stability Analysis: Ensemble Control Inputs', xlabel='Time (s)', ylabel='Torque (N m)', filename='stability_ensemble_control_inputs.png', show=True)


def plot_step_size_stability(eigenvalue, step_sizes, t_final, filename_prefix):
    #Use the continuous closed-loop system from the modal derivation
    #Its characteristic polynomial is s^3 + 3s^2 + 12s + 10
    moment_of_inertia = 0.01
    Kp = 12 * moment_of_inertia
    Ki = 10 * moment_of_inertia
    Kd = 3 * moment_of_inertia

    #The state is [theta, omega, z], where z is the integral of the error
    closed_loop_matrix = np.array([[0.0, 1.0, 0.0],
                                   [-Kp / moment_of_inertia, -Kd / moment_of_inertia, Ki / moment_of_inertia],
                                   [-1.0, 0.0, 0.0]])

    #Start along the selected eigenvector with a(0)=1, as in the derivation
    #For the complex mode, the real part gives a real trajectory of the conjugate pair
    initial_state = np.array([1.0, eigenvalue, -1.0 / eigenvalue], dtype=complex)

    #create a plotter instance and the three ensemble figures
    plotter = Plotter("./report/figures")
    fig, ax = plotter.create_axes()
    fig2, ax2 = plotter.create_axes()
    fig3, ax3 = plotter.create_axes()
    for figure in (fig, fig2, fig3):
        figure.set_size_inches(9, 6)

    #Integrate the full closed-loop state equation, with zero command and no disturbances
    #RK4 evaluates continuous feedback and the integral state at every intermediate stage
    dynamics = lambda t, state: closed_loop_matrix @ state
    methods = [('Euler', EulerIntegrator(), '-', 'o'),
               ('RK4', RK4Integrator(), '--', 's')]

    for i, h in enumerate(step_sizes):
        time_history = np.arange(int(round(t_final / h)) + 1) * h
        color = f'C{i}'

        for name, integrator, linestyle, marker in methods:
            #Reset all three states for each method and step size
            state = initial_state.copy()
            state_history = [state.copy()]
            for current_time in time_history[:-1]:
                state = integrator.step(dynamics, state, current_time, h)
                state_history.append(state.copy())
            state_history = np.array(state_history)

            #Read the real state and compute the same PID control law used in the derivation
            #The real mode lies on a straight line in phase space; the complex mode spirals
            roll_angle = state_history[:, 0].real
            roll_rate = state_history[:, 1].real
            integral_error = state_history[:, 2].real
            control_history = -Kp * roll_angle - Kd * roll_rate + Ki * integral_error

            #Classify the selected mode; full-system stability requires every mode to pass
            z = h * eigenvalue
            step_factor = 1 + z if name == 'Euler' else 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
            status = 'Mode stable' if abs(step_factor) < 1 else 'Mode unstable'
            label = f'{name}, h={h:g} ({status})'
            markevery = max(1, len(time_history) // 12)

            #Use color for the step size, and line style and markers for the method
            style = dict(color=color, linestyle=linestyle, marker=marker,
                         markersize=4, markevery=markevery, fillstyle='none', label=label)

            #plot the roll angle trajectories
            ax.plot(time_history, roll_angle, **style)

            #plot the phase portraits (roll angle vs roll rate)
            ax2.plot(roll_angle, roll_rate, **style)

            #plot the continuous-feedback control torques at the integration times
            ax3.plot(time_history, control_history, **style)

    eigenvalue_label = f'{eigenvalue:g}'.replace('j', 'i')

    #Symmetric log scales keep the decaying trajectories visible alongside growing ones
    plotter.make_fig(fig, ax, title=f'Step Size Stability: Trajectories (lambda={eigenvalue_label})', xlabel='Time (s)', ylabel='Roll Angle (rad)', yscale=SymmetricalLogScale(ax.yaxis, linthresh=0.1), filename=f'{filename_prefix}_ensemble_trajectories.png', show=True)

    plotter.make_fig(fig2, ax2, title=f'Step Size Stability: Phase Portraits (lambda={eigenvalue_label})', xlabel='Roll Angle (rad)', ylabel='Roll Rate (rad/s)', xscale=SymmetricalLogScale(ax2.xaxis, linthresh=0.1), yscale=SymmetricalLogScale(ax2.yaxis, linthresh=0.1), filename=f'{filename_prefix}_ensemble_phase_portraits.png', show=True)

    plotter.make_fig(fig3, ax3, title=f'Step Size Stability: Control Inputs (lambda={eigenvalue_label})', xlabel='Time (s)', ylabel='Torque (N m)', yscale=SymmetricalLogScale(ax3.yaxis, linthresh=0.001), filename=f'{filename_prefix}_ensemble_control_inputs.png', show=True)


def test_real_eigenvalue():
    #Both stable, only RK4 stable, and both unstable for lambda=-1
    step_sizes = [0.5, 2.4, 3.0]
    plot_step_size_stability(-1.0, step_sizes, t_final=12.0, filename_prefix='real_eigenvalue')


def test_complex_eigenvalue():
    #Both stable, only RK4 stable, and both unstable for lambda=-1+3i
    step_sizes = [0.1, 0.4, 1.0]
    plot_step_size_stability(-1.0 + 3.0j, step_sizes, t_final=4.0, filename_prefix='complex_eigenvalue')


if __name__ == "__main__":
    test_real_eigenvalue()
    test_complex_eigenvalue()
