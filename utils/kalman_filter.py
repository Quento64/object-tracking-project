import numpy as np

class KalmanFilter():
  def __init__(self, dt, u_x, u_y, std_acc, x_std_meas, y_std_meas):
    self.u = np.array([[u_x], [u_y]])
    self.xk = np.zeros((4, 1))
    self.A = np.array([
      [1, 0, dt, 0],
      [0, 1, 0, dt],
      [0, 0, 1, 0],
      [0, 0, 0, 1]
    ])

    self.B = np.array([
      [0.5 * dt**2, 0],
      [0, 0.5 * dt**2],
      [dt, 0],
      [0, dt]
    ])

    self.H = np.array([
      [1, 0, 0, 0],
      [0, 1, 0, 0]
    ])

    self.Q = np.array([
      [dt**4 / 4, 0, dt**3 / 2, 0],
      [0, dt**4 / 4, 0, dt**3 / 2],
      [dt**3 / 2, 0, dt**2, 0],
      [0, dt**3 / 2, 0, dt**2]
    ])
    self.Q *= std_acc**2

    self.R = np.array([
      [x_std_meas, 0],
      [0, y_std_meas]
    ])

    self.P = np.identity(self.A.shape[0])

    self.xk_pred = self.xk.copy()
    self.P_pred = self.P.copy()

  def predict(self):
    self.xk_pred = self.A @ self.xk + self.B @ self.u
    self.P_pred = self.A @ self.P @ self.A.T + self.Q

  def update(self, zk):
    Sk = self.H @ self.P_pred @ self.H.T + self.R
    Kk = self.P_pred @ self.H.T @ np.linalg.inv(Sk)

    self.xk = self.xk_pred + Kk @ (zk - self.H @ self.xk_pred)
    self.P = (np.identity(self.P.shape[0]) - Kk @ self.H) @ self.P_pred
