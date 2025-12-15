import numpy as np
from numpy.linalg import inv

class KalmanFilter:
    def __init__(self, dt, u_x, u_y, std_acc, x_std_meas, y_std_meas):
        self.u = np.array([u_x, u_y]) # (2,)
        self.x_k_hat = np.zeros((4,)) # (4,)

        self.A = np.identity(4) #(4,4)
        self.A[0, 2] = dt
        self.A[1, 3] = dt

        self.B = np.zeros(shape=(4,2)) #(4,2)
        half_dt_square = 0.5 * (dt ** 2)
        self.B[0, 0] = half_dt_square
        self.B[1, 1] = half_dt_square
        self.B[2, 0] = dt
        self.B[3, 1] = dt

        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]]) #(2,4)
        
        self.Q = self.B @ self.B.T * (std_acc**2) #(4, 4)

        self.R = np.diag([x_std_meas**2, y_std_meas**2]) # (2, 2)

        self.P = np.identity(4) # (4, 4)

    def predict(self):
        self.x_k_dash = self.A @ self.x_k_hat + self.B @ self.u # (4, )
        self.P_k_dash = self.A @ self.P @ self.A.T + self.Q # (4, 4)
        return self.x_k_dash[0:2]
    
    def update(self, z_k): #z_k is [x,y] coordinates of detected circles
        z_k = np.array(z_k).reshape(2,)

        self.S_k = self.H @ self.P_k_dash @ self.H.T + self.R # (2, 2)
        self.K_k = self.P_k_dash @ self.H.T @ inv(self.S_k) # (4, 2) = (4, 4) @ (4, 2) @ (2, 2)
        self.x_k_hat = self.x_k_dash + self.K_k @ (z_k - self.H @ self.x_k_dash) # (4,) + (4,2) @ ( (2,) - (2, 4) @ (4,  ) )

        self.P = (np.identity(4) - self.K_k @ self.H) @ self.P_k_dash
