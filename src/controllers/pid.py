import numpy as np

from abc import ABC, abstractmethod

class Controller(ABC):

    @abstractmethod
    def compute_control(self, state, t):
        """
        Compute the control input based on the current state and time.

        :param state: Current state of the system.
        :param t: Current time.

        :return: Control input.
        """
        pass


class PIDController(Controller):
    def __init__(self, Kp, Ki, Kd, setpoint=0.0, dt=0.01):
        """
        Initialize the PID controller with given gains.

        :param Kp: Proportional gain. Can be a scalar or a numpy array for batch processing.
        :param Ki: Integral gain. Can be a scalar or a numpy array for batch processing.
        :param Kd: Derivative gain. Can be a scalar or a numpy array for batch processing.
        """
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.setpoint = setpoint
        self.dt = dt


        self.integral_error = 0.0
        self.previous_error = 0.0

    def compute_control(self, state, t):
        """
        Compute the control input u based on the current state and time using the PID control law.
        
        :param state: Current state of the system. Expected to be a numpy array where the first element is the roll angle (theta) and the second element is the roll rate (omega).
        :param t: Current time.
        """

        theta = state[..., 0]  # Roll angle
        omega = state[..., 1]  # Roll rate

        # Compute the error between the desired setpoint and the current roll angle
        # This is also the derivative of the accumulated error
        error = self.setpoint - theta

        # Update the integral of the error
        self.integral_error += error * self.dt

        # Instead of derivative of error, we can use the negative roll rate (omega) as the derivative term for constant commanded setpoint, since d(theta)/dt = omega
        derivative_error = -omega

        # Compute the proportional term
        proportional_term = self.Kp * error

        #compute the integral term
        integral_term = self.Ki * self.integral_error

        # Compute the derivative term
        derivative_term = self.Kd * derivative_error

        # Compute the control input u
        u = proportional_term + integral_term + derivative_term

        return u

        


