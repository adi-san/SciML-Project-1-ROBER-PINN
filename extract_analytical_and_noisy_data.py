import kinetics_functions_ODE
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt 
import numpy as np
import pandas as pd
# define values of constants

k1=0.04
k2=3*10**7
k3=10**4

C_A0=1
C_B0=0.0
C_C0=0.0

end_time=100
num_points=1000
# range of times
tspan=(0.0,end_time)
tpts=np.linspace(0,end_time,num_points)
# Specify constants and ICs to use in scipy ivp solver
params=(k1,k2,k3)
ICs=[C_A0,C_B0,C_C0]


result_solve_ivp = solve_ivp(kinetics_functions_ODE.robertson_ODE, tspan, ICs, args=params, method='BDF',t_eval=tpts)

tpts=result_solve_ivp.t
C=result_solve_ivp.y
C_A=C[0]
C_B=C[1]
C_C=C[2]

print('Number of Discrete Points: '+str(len(C_A)))

plt.plot(tpts, C_A, color='r', label='A') 
plt.plot(tpts, C_C, color='b', label='C')
plt.xscale('log')


plt.xlabel("time") 
plt.ylabel("conc")
plt.title("ROBER Measurable Species vs Reaction Progression") 

plt.legend()
plt.show() 

plt.plot(tpts, C_B, color='g', label='B')
plt.xscale('log')

plt.xlabel("time") 
plt.ylabel("conc") 
plt.title("ROBER Intermediate Species vs Reaction Progression")

plt.legend() 
plt.show()

df=pd.DataFrame(data={'time':tpts,
                      'C_A':C_A,
                      'C_B':C_B,
                      'C_C':C_C})



path='C:\\Users\\adity\\OneDrive\\Desktop\\CE397 Project 1 Stiff PINN\\'
filename='analytical_solution.csv'
df.to_csv(path+filename, index=False)


sigma_vec=[0.01,0.02,0.05]

for sigma in sigma_vec:
    noise_for_C_A = np.random.normal(0, sigma, size=C_A.shape)
    noise_for_C_C = np.random.normal(0, sigma, size=C_C.shape)


    C_A_noisy = C_A + noise_for_C_A
    C_C_noisy = C_C + noise_for_C_C

    plt.plot(tpts, C_A_noisy, color='r', label='A') 
    plt.plot(tpts, C_C_noisy, color='b', label='C')


    plt.xlabel("time") 
    plt.ylabel("conc")
    plt.title("ROBER Noisy Measurable Species vs Reaction Progression: Sigma="+str(sigma)) 

    plt.legend()
    plt.show()

    df=pd.DataFrame(data={'time':tpts,
                      'C_A':C_A_noisy,
                      'C_C':C_C_noisy})
    path='C:\\Users\\adity\\OneDrive\\Desktop\\CE397 Project 1 Stiff PINN\\'
    filename='noisy_msmts_sigma_'+str(sigma)+'.csv'
    df.to_csv(path+filename, index=False)