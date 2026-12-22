import numpy as np
import time
import matplotlib.pyplot as plt

start_time = time.time()

x = np.linspace(0,50.05,400)
h = x[1] - x[0]
n = len(x)
phi1 = np.ones((len(x), 1))
phi2 = np.ones((len(x), 1))
phi1[0] = 0
phi1[-1] = 0
phi2[0] = 0
phi2[-1] = 0
phi1_inner = phi1[1:-1]
phi2_inner = phi2[1:-1]
phi = np.vstack((phi1_inner, phi2_inner))
# print(phi)
variables = {"D1":2.680004513127601, "D2":1.578767222771633, "Sigma_R1":0.05457703768309187, "Sigma_R2":0.01449608760000000, "transfer12":0.04079207068309187,"transfer21":0.0, "Q1":0.575, "Q2":0.425,"v1":0.030834480000, "v2":0.0252}
M1 = np.diag((2*(variables["D1"]/h**2)+variables["Sigma_R1"])*np.ones(n-2)) + np.diag(-variables["D1"]/h**2*np.ones(n-3), k=1) + np.diag(-variables["D1"]/h**2*np.ones(n-3), k=-1)
quad1 = np.eye(n-2) * -variables["transfer21"]
quad2 = np.eye(n-2) * -variables["transfer12"]
M2 = np.diag((2*(variables["D2"]/h**2)+ variables["Sigma_R2"])*np.ones(n-2)) + np.diag(-variables["D2"]/h**2*np.ones(n-3), k=1) + np.diag(-variables["D2"]/h**2*np.ones(n-3), k=-1)
matrix = np.block([[M1, quad1], [quad2, M2]])
x1= np.diag(variables["Q1"]*variables["v1"]*np.ones(n-2))
x2 =np.diag(variables["Q1"]*variables["v2"]*np.ones(n-2))
x3 =np.diag(variables["Q2"]*variables["v1"]*np.ones(n-2))
x4 =np.diag(variables["Q2"]*variables["v2"]*np.ones(n-2))
F = np.block([[x1, x2], [x3, x4]])
# print(M1)
# print(quad1)
# print(quad2)
# print(M2)
#print(matrix)
print(F)
k_values = []
phi_hold = []
phi_normalise = []
phi_hold.append(phi)
k_values.append(1)
for i in range(100):
    phi_new = np.linalg.solve(matrix, (F @ phi_hold[-1])/k_values[-1])
    phi_norm = phi_new/np.max(phi_new)
    phi_hold.append(phi_new)
    k = k_values[-1]*((np.sum(F @ phi_hold[-1]))/(np.sum(F @ phi_hold[-2])))
    k_values.append(k)
    phi_normalise.append(phi_norm)
    if abs(k_values[-1] - k_values[-2]) < 0.00000001:
        print(k_values[-1])
        #print(f"phi = {phi_hold[-1]}")
        break
    
phi1[1:-1] = phi_hold[-1][0:n-2]
phi2[1:-1] = phi_hold[-1][n-2:]
print(phi1)
print(phi2)
end_time = time.time()
print(f"Execution time: {end_time - start_time} seconds")

plt.figure(figsize=(8, 4))
plt.plot(x, phi1, label='phi1')
plt.plot(x, phi2, label='phi2')
plt.xlabel('x')
plt.ylabel('phi')
plt.title('All phi solutions')
plt.grid(True)
plt.legend()
plt.show()

